#include <string.h>
#include "llm.h"
#include "platform.h"

void *arena_alloc(Arena *a, size_t bytes) {
    size_t off = (a->used + BLOB_ALIGN - 1) & ~(size_t)(BLOB_ALIGN - 1);
    if (off + bytes > a->size) {
        plat_printf("arena: out of memory (need %lu more bytes, %lu of %lu used)\n",
                    (unsigned long)bytes, (unsigned long)off, (unsigned long)a->size);
        plat_exit(2);
    }
    a->used = off + bytes;
    return a->base + off;
}

// v1 and v2 entries share their first 8 fields; v2 entries are 12 u64.
static const BlobTensor *entry(const Model *m, int i) {
    size_t sz = m->packed ? sizeof(BlobTensor2) : sizeof(BlobTensor);
    return (const BlobTensor *)((const uint8_t *)m->table + (size_t)i * sz);
}

static const BlobTensor *find(const Model *m, int kind, int layer) {
    for (int i = 0; i < m->hdr->n_tensors; i++) {
        const BlobTensor *t = entry(m, i);
        if ((int)t->kind == kind && (int)t->layer == layer) return t;
    }
    return NULL;
}

static int bind_vec(const Model *m, int kind, int layer, int n, const float **out) {
    const BlobTensor *t = find(m, kind, layer);
    if (!t || t->cols != (uint64_t)n || t->q_bytes != (uint64_t)n * 4) {
        plat_printf("blob: bad fp32 tensor kind=%d layer=%d\n", kind, layer);
        return 1;
    }
    *out = (const float *)(m->blob + t->q_off);
    return 0;
}

static int bind_q(const Model *m, int kind, int layer, int rows, int cols, QView *out) {
    const BlobTensor *t = find(m, kind, layer);
    uint64_t n = (uint64_t)rows * cols;
    if (!t || t->rows != (uint64_t)rows || t->cols != (uint64_t)cols ||
        t->q_bytes != n || t->s_bytes != n / m->gs * 4) {
        plat_printf("blob: bad Q8_0 tensor kind=%d layer=%d\n", kind, layer);
        return 1;
    }
    out->q = (const int8_t *)(m->blob + t->q_off);
    out->s = (const float *)(m->blob + t->s_off);
    return 0;
}

// A matmul weight: v1 (QView) or v2 (packed records).
static int bind_mat(const Model *m, int kind, int layer, int rows, int cols, MatW *out, QView *v1) {
    out->d = rows; out->n = cols;
    if (!m->packed) {
        int err = bind_q(m, kind, layer, rows, cols, &out->w);
        if (v1) *v1 = out->w;
        return err;
    }
    const BlobTensor2 *t = (const BlobTensor2 *)find(m, kind, layer);
    uint64_t rbb = BLOB_PK_RB_BYTES(cols / m->gs);
    place_chunking(&out->geo, rows, cols);
    if (!t || t->rows != (uint64_t)rows || t->cols != (uint64_t)cols || m->gs != 32 ||
        t->pk_rb_bytes != rbb || t->pk_bytes != out->geo.bytes || t->pk_off % BLOB_ALIGN) {
        plat_printf("blob: bad packed tensor kind=%d layer=%d\n", kind, layer);
        return 1;
    }
    out->pk = m->blob + t->pk_off;
    out->rb_bytes = rbb;
    return 0;
}

int model_bind(Model *m, const void *blob, Arena *a) {
    memset(m, 0, sizeof(*m));
    m->blob = (const uint8_t *)blob;
    m->hdr = (const BlobHeader *)blob;
    if (m->hdr->magic != BLOB_MAGIC ||
        (m->hdr->version != BLOB_VERSION && m->hdr->version != BLOB_VERSION_PACKED)) {
        plat_printf("blob: bad magic/version %x/%u\n", m->hdr->magic, m->hdr->version);
        return 1;
    }
    m->packed = m->hdr->version == BLOB_VERSION_PACKED;
    m->table = m->blob + sizeof(BlobHeader);
    m->c = m->hdr->config;
    m->gs = m->hdr->group_size;
    const Config *c = &m->c;
    const BlobTP *tp = BLOB_TP(blob);
    if (tp->magic == BLOB_TP_MAGIC) {      // a TP shard (plans/M5.md T1)
        m->tp_n = tp->n_chips; m->tp_rank = tp->rank;
        m->head_size = tp->head_size;
        m->vocab_global = tp->vocab_size; m->vocab_off = tp->vocab_off;
    } else {
        m->tp_n = 1; m->tp_rank = 0;
        m->head_size = c->dim / c->n_heads;
        m->vocab_global = c->vocab_size; m->vocab_off = 0;
    }
    m->q_dim = c->n_heads * m->head_size;
    m->kv_dim = c->n_kv_heads * m->head_size;
    m->kv_mul = c->n_heads / c->n_kv_heads;
    // Every matmul input dimension must be whole groups (see tools/pack_blob.py).
    if (c->dim % m->gs || c->hidden_dim % m->gs || m->q_dim % m->gs) {
        plat_printf("blob: dim/hidden_dim not a multiple of group size %d\n", m->gs);
        return 1;
    }
    m->layers = arena_alloc(a, sizeof(LayerWeights) * c->n_layers);
    m->n_mats = MAT_ID(c->n_layers, 1);
    m->mats = arena_alloc(a, sizeof(MatW) * m->n_mats);
    memset(m->mats, 0, sizeof(MatW) * m->n_mats);
    memset(m->layers, 0, sizeof(LayerWeights) * c->n_layers);
    int err = 0;
    for (int l = 0; l < c->n_layers; l++) {
        LayerWeights *L = &m->layers[l];
        MatW *M = &m->mats[MAT_ID(l, 0)];
        err |= bind_vec(m, T_RMS_ATT, l, c->dim, &L->rms_att);
        err |= bind_vec(m, T_RMS_FFN, l, c->dim, &L->rms_ffn);
        err |= bind_mat(m, T_WQ, l, m->q_dim, c->dim, &M[M_WQ], &L->wq);
        err |= bind_mat(m, T_WK, l, m->kv_dim, c->dim, &M[M_WK], &L->wk);
        err |= bind_mat(m, T_WV, l, m->kv_dim, c->dim, &M[M_WV], &L->wv);
        err |= bind_mat(m, T_WO, l, c->dim, m->q_dim, &M[M_WO], &L->wo);
        err |= bind_mat(m, T_W1, l, c->hidden_dim, c->dim, &M[M_W1], &L->w1);
        err |= bind_mat(m, T_W3, l, c->hidden_dim, c->dim, &M[M_W3], &L->w3);
        err |= bind_mat(m, T_W2, l, c->dim, c->hidden_dim, &M[M_W2], &L->w2);
    }
    err |= bind_vec(m, T_RMS_FINAL, 0, c->dim, &m->rms_final);
    err |= bind_q(m, T_TOK_EMB, 0, m->vocab_global, c->dim, &m->tok_emb);
    MatW *cls = &m->mats[MAT_ID(c->n_layers, 0)];
    if (m->packed) err |= bind_mat(m, T_WCLS, 0, c->vocab_size, c->dim, cls, NULL);
    else if (m->hdr->shared_classifier) { cls->w = m->tok_emb; cls->d = c->vocab_size; cls->n = c->dim; }
    else err |= bind_mat(m, T_WCLS, 0, c->vocab_size, c->dim, cls, NULL);
    m->wcls = cls->w;
    return err;
}

size_t state_bytes(const Model *m, int B, int S) {
    const Config *c = &m->c;
    size_t f = sizeof(float), pad = BLOB_ALIGN;
    size_t n = 0;
    n += 3 * ((size_t)B * c->dim * f + pad);                         // x, xb, xb2
    n += 2 * ((size_t)B * c->hidden_dim * f + pad);                  // hb, hb2
    n += (size_t)B * c->dim + pad + (size_t)B * (c->dim / m->gs) * f + pad;          // xq
    n += (size_t)B * c->hidden_dim + pad + (size_t)B * (c->hidden_dim / m->gs) * f + pad; // hq
    n += (size_t)B * m->q_dim * f + pad + 2 * ((size_t)B * m->kv_dim * f + pad); // q, k, v
    n += (size_t)B * c->n_heads * S * f + pad;                      // att
    n += (size_t)B * c->vocab_size * f + pad;                       // logits
    n += 2 * ((size_t)c->n_layers * B * S * m->kv_dim * f + pad);   // kv caches
    return n;
}

int state_init(State *s, const Model *m, Arena *a, int B, int S) {
    const Config *c = &m->c;
    memset(s, 0, sizeof(*s));
    s->B = B;
    s->seq_stride = S;
    s->x   = arena_alloc(a, (size_t)B * c->dim * sizeof(float));
    s->xb  = arena_alloc(a, (size_t)B * c->dim * sizeof(float));
    s->xb2 = arena_alloc(a, (size_t)B * c->dim * sizeof(float));
    s->hb  = arena_alloc(a, (size_t)B * c->hidden_dim * sizeof(float));
    s->hb2 = arena_alloc(a, (size_t)B * c->hidden_dim * sizeof(float));
    s->xq.q = arena_alloc(a, (size_t)B * c->dim);
    s->xq.s = arena_alloc(a, (size_t)B * (c->dim / m->gs) * sizeof(float));
    s->hq.q = arena_alloc(a, (size_t)B * c->hidden_dim);
    s->hq.s = arena_alloc(a, (size_t)B * (c->hidden_dim / m->gs) * sizeof(float));
    s->q = arena_alloc(a, (size_t)B * m->q_dim * sizeof(float));
    s->k = arena_alloc(a, (size_t)B * m->kv_dim * sizeof(float));
    s->v = arena_alloc(a, (size_t)B * m->kv_dim * sizeof(float));
    s->att = arena_alloc(a, (size_t)B * c->n_heads * S * sizeof(float));
    s->logits = arena_alloc(a, (size_t)B * c->vocab_size * sizeof(float));
    s->key_cache = arena_alloc(a, (size_t)c->n_layers * B * S * m->kv_dim * sizeof(float));
    s->value_cache = arena_alloc(a, (size_t)c->n_layers * B * S * m->kv_dim * sizeof(float));
    return 0;
}

// ---- kernel weight preparation (plans/M3.md K2 / repacked RVV GEMV) ----
// v1 blobs only: a v2 blob is already packed (plans/M4.md S1).
static size_t pack_bytes_one(const Model *m, const MatW *w) {
    return w->w.q ? kernels_pack_bytes(w->d, w->n, m->gs) : 0;
}
size_t model_pack_bytes(const Model *m) {
    size_t bytes = 0;
    for (int i = 0; i < m->n_mats; i++) {
        size_t b = pack_bytes_one(m, &m->mats[i]);
        if (b) bytes += (b + 63) & ~(size_t)63;
    }
    return bytes ? bytes + 64 : 0;
}
void model_pack(const Model *m, Arena *a) {
    for (int i = 0; i < m->n_mats; i++) {
        const MatW *w = &m->mats[i];
        size_t b = pack_bytes_one(m, w);
        if (b) kernels_pack(w->w, w->d, w->n, m->gs, arena_alloc(a, b));
    }
}
