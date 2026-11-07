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

static const BlobTensor *find(const Model *m, int kind, int layer) {
    for (int i = 0; i < m->hdr->n_tensors; i++) {
        const BlobTensor *t = &m->table[i];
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

int model_bind(Model *m, const void *blob, Arena *a) {
    memset(m, 0, sizeof(*m));
    m->blob = (const uint8_t *)blob;
    m->hdr = (const BlobHeader *)blob;
    if (m->hdr->magic != BLOB_MAGIC || m->hdr->version != BLOB_VERSION) {
        plat_printf("blob: bad magic/version %x/%u\n", m->hdr->magic, m->hdr->version);
        return 1;
    }
    m->table = (const BlobTensor *)(m->blob + sizeof(BlobHeader));
    m->c = m->hdr->config;
    m->gs = m->hdr->group_size;
    const Config *c = &m->c;
    m->head_size = c->dim / c->n_heads;
    m->kv_dim = (c->dim * c->n_kv_heads) / c->n_heads;
    m->kv_mul = c->n_heads / c->n_kv_heads;
    // Every matmul input dimension must be whole groups (see tools/pack_blob.py).
    if (c->dim % m->gs || c->hidden_dim % m->gs) {
        plat_printf("blob: dim/hidden_dim not a multiple of group size %d\n", m->gs);
        return 1;
    }
    m->layers = arena_alloc(a, sizeof(LayerWeights) * c->n_layers);
    int err = 0;
    for (int l = 0; l < c->n_layers; l++) {
        LayerWeights *L = &m->layers[l];
        err |= bind_vec(m, T_RMS_ATT, l, c->dim, &L->rms_att);
        err |= bind_vec(m, T_RMS_FFN, l, c->dim, &L->rms_ffn);
        err |= bind_q(m, T_WQ, l, c->dim, c->dim, &L->wq);
        err |= bind_q(m, T_WK, l, m->kv_dim, c->dim, &L->wk);
        err |= bind_q(m, T_WV, l, m->kv_dim, c->dim, &L->wv);
        err |= bind_q(m, T_WO, l, c->dim, c->dim, &L->wo);
        err |= bind_q(m, T_W1, l, c->hidden_dim, c->dim, &L->w1);
        err |= bind_q(m, T_W3, l, c->hidden_dim, c->dim, &L->w3);
        err |= bind_q(m, T_W2, l, c->dim, c->hidden_dim, &L->w2);
    }
    err |= bind_vec(m, T_RMS_FINAL, 0, c->dim, &m->rms_final);
    err |= bind_q(m, T_TOK_EMB, 0, c->vocab_size, c->dim, &m->tok_emb);
    if (m->hdr->shared_classifier) m->wcls = m->tok_emb;
    else err |= bind_q(m, T_WCLS, 0, c->vocab_size, c->dim, &m->wcls);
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
    n += (size_t)B * c->dim * f + pad + 2 * ((size_t)B * m->kv_dim * f + pad); // q, k, v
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
    s->q = arena_alloc(a, (size_t)B * c->dim * sizeof(float));
    s->k = arena_alloc(a, (size_t)B * m->kv_dim * sizeof(float));
    s->v = arena_alloc(a, (size_t)B * m->kv_dim * sizeof(float));
    s->att = arena_alloc(a, (size_t)B * c->n_heads * S * sizeof(float));
    s->logits = arena_alloc(a, (size_t)B * c->vocab_size * sizeof(float));
    s->key_cache = arena_alloc(a, (size_t)c->n_layers * B * S * m->kv_dim * sizeof(float));
    s->value_cache = arena_alloc(a, (size_t)c->n_layers * B * S * m->kv_dim * sizeof(float));
    return 0;
}

// ---- kernel weight preparation (plans/M3.md K2 / repacked RVV GEMV) ----
typedef void (*pack_fn)(const QView *w, int d, int n, void *ctx);

static void each_matmul(const Model *m, pack_fn f, void *ctx) {
    const Config *c = &m->c;
    for (int l = 0; l < c->n_layers; l++) {
        const LayerWeights *L = &m->layers[l];
        f(&L->wq, c->dim, c->dim, ctx);
        f(&L->wk, m->kv_dim, c->dim, ctx);
        f(&L->wv, m->kv_dim, c->dim, ctx);
        f(&L->wo, c->dim, c->dim, ctx);
        f(&L->w1, c->hidden_dim, c->dim, ctx);
        f(&L->w3, c->hidden_dim, c->dim, ctx);
        f(&L->w2, c->dim, c->hidden_dim, ctx);
    }
    f(&m->wcls, c->vocab_size, c->dim, ctx);
}

typedef struct { const Model *m; size_t bytes; Arena *a; } PackCtx;

static void count_one(const QView *w, int d, int n, void *ctx) {
    PackCtx *p = ctx; (void)w;
    size_t b = kernels_pack_bytes(d, n, p->m->gs);
    if (b) p->bytes += (b + 63) & ~(size_t)63;
}
static void pack_one(const QView *w, int d, int n, void *ctx) {
    PackCtx *p = ctx;
    size_t b = kernels_pack_bytes(d, n, p->m->gs);
    if (b) kernels_pack(*w, d, n, p->m->gs, arena_alloc(p->a, b));
}
size_t model_pack_bytes(const Model *m) {
    PackCtx p = { m, 0, 0 };
    each_matmul(m, count_one, &p);
    return p.bytes ? p.bytes + 64 : 0;
}
void model_pack(const Model *m, Arena *a) {
    PackCtx p = { m, 0, a };
    each_matmul(m, pack_one, &p);
}
