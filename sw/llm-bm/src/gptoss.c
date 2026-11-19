// GPT-OSS layer forward pass (plans/M6.md S2). See include/gptoss.h.
//
// Op order follows HF modeling_gpt_oss.py (GptOssDecoderLayer):
//   xb = rmsnorm(x) ; q,k,v = W xb + b ; RoPE (NeoX, YaRN tables) ;
//   attention with sinks (+ sliding window) ; x += Wo att + bo ;
//   xb = rmsnorm(x) ; router logits = Wr xb + br ; top-k, softmax over k ;
//   moe = sum over chosen experts, ascending id: w_e * (Wdn swiglu(Wgu xb + bgu) + bdn) ;
//   x += moe.
// Matmuls are Q8_0 (activations quantized per 32-group, as llama2.c runq.c).
// Routing (s->route): model = the router's top-k; fixed = experts 0..k-1 with
// gates 1/k; uniform = k distinct experts from a seeded xorshift per token. The
// router GEMV always runs. Experts are computed once per step for the union over
// the B sequences, ascending id (each sequence adds only its own experts).
#include <math.h>
#include <string.h>
#include "gptoss.h"
#include "phase.h"
#include "platform.h"
#include "stage.h"
#include "stage_gos.h"
#include "tp.h"
#include "bc.h"

static const BlobTensor2 *gfind(const GosModel *m, int kind, int layer) {
    const BlobTensor2 *t = (const BlobTensor2 *)(m->img + sizeof(GosHeader));
    for (int i = 0; i < m->h->n_tensors; i++)
        if ((int)t[i].kind == kind && (int)t[i].layer == layer) return &t[i];
    return 0;
}

static int gvec(const GosModel *m, int kind, int layer, long n, const float **out) {
    const BlobTensor2 *t = gfind(m, kind, layer);
    if (!t || t->q_bytes != (uint64_t)n * 4) {
        plat_printf("gos: bad fp32 tensor kind=%d layer=%d (want %ld floats)\n", kind, layer, n);
        return 1;
    }
    *out = (const float *)(m->img + t->q_off);
    return 0;
}

static int gmat(GosModel *m, int id, int kind, int layer, int d, int n) {
    const BlobTensor2 *t = gfind(m, kind, layer);
    GosMat *g = &m->mats[id];
    g->d = d; g->n = n;
    place_chunking(&g->geo, d, n);
    if (!t || t->rows != (uint64_t)d || t->cols != (uint64_t)n || t->pk_bytes != g->geo.bytes || t->pk_off % 256) {
        plat_printf("gos: bad packed tensor kind=%d layer=%d %dx%d\n", kind, layer, d, n);
        return 1;
    }
    g->pk = m->img + t->pk_off;
    if (id + 1 > m->n_mats) m->n_mats = id + 1;
    return 0;
}

int gos_bind(GosModel *m, const void *img) {
    memset(m, 0, sizeof *m);
    m->img = (const uint8_t *)img;
    m->h = (const GosHeader *)img;
    const GosHeader *h = m->h;
    if (h->magic != GOS_MAGIC || h->version != GOS_VERSION || h->gs != 32) {
        plat_printf("gos: bad image magic/version/gs %x/%u/%d\n", h->magic, h->version, h->gs);
        return 1;
    }
    if (h->n_seq > GOS_MAX_B * 2 || h->n_win > GOS_MAX_WIN || h->n_experts > GOS_MAX_E || h->top_k > 8) {
        plat_printf("gos: image dims out of range\n");
        return 1;
    }
    int err = 0;
    const int H = h->hidden;
    if (h->kind == GOS_CLS) {
        err |= gmat(m, 0, GT_WCLS, 0, h->vocab, H);
        err |= gvec(m, GT_CLS_X, 0, (long)h->n_seq * h->n_tok * H, &m->cls_x);
        return err;
    }
    m->q_dim = h->n_heads * h->head_dim;
    m->kv_dim = h->n_kv_heads * h->head_dim;
    m->kv_mul = h->n_heads / h->n_kv_heads;
    err |= gvec(m, GT_RMS_ATT, 0, H, &m->rms_att);
    err |= gvec(m, GT_BQ, 0, m->q_dim, &m->bq);
    err |= gvec(m, GT_BK, 0, m->kv_dim, &m->bk);
    err |= gvec(m, GT_BV, 0, m->kv_dim, &m->bv);
    err |= gvec(m, GT_BO, 0, H, &m->bo);
    err |= gvec(m, GT_SINKS, 0, h->n_heads, &m->sinks);
    err |= gvec(m, GT_RMS_FFN, 0, H, &m->rms_ffn);
    err |= gvec(m, GT_BR, 0, h->n_experts, &m->br);
    err |= gvec(m, GT_INV_FREQ, 0, h->head_dim / 2, &m->inv_freq);
    err |= gvec(m, GT_EXPERT_ORDER, 0, h->n_experts, (const float **)&m->expert_order);
    err |= gmat(m, GM_WQ, GT_WQ, 0, m->q_dim, H);
    err |= gmat(m, GM_WK, GT_WK, 0, m->kv_dim, H);
    err |= gmat(m, GM_WV, GT_WV, 0, m->kv_dim, H);
    err |= gmat(m, GM_WO, GT_WO, 0, H, m->q_dim);
    err |= gmat(m, GM_WR, GT_WR, 0, h->n_experts, H);
    for (int e = 0; e < h->n_experts && !err; e++) {
        if (!gfind(m, GT_GU, e)) {          // reduced image (pack_gptoss.py --experts): absent expert
            place_chunking(&m->mats[GM_GU(e)].geo, 0, H);
            place_chunking(&m->mats[GM_DN(e)].geo, 0, h->inter);
            m->n_mats = GM_DN(e) + 1;
            continue;
        }
        err |= gmat(m, GM_GU(e), GT_GU, e, 2 * h->inter, H);
        err |= gmat(m, GM_DN(e), GT_DN, e, H, h->inter);
        err |= gvec(m, GT_BGU, e, 2 * h->inter, &m->bgu[e]);
        err |= gvec(m, GT_BDN, e, H, &m->bdn[e]);
    }
    for (int w = 0; w < h->n_win && !err; w++) {
        err |= gvec(m, GT_X_IN, w, (long)h->n_seq * h->n_tok * H, &m->x_in[w]);
        err |= gvec(m, GT_K_DUMP, w, (long)h->n_seq * h->win_pos[w] * m->kv_dim, &m->k_dump[w]);
        err |= gvec(m, GT_V_DUMP, w, (long)h->n_seq * h->win_pos[w] * m->kv_dim, &m->v_dump[w]);
    }
    return err;
}

size_t gos_state_bytes(const GosModel *m, int B, int S) {
    const GosHeader *h = m->h;
    const size_t H = h->hidden, I = h->inter;
    size_t f = B * (4 * H + m->q_dim + 2 * m->kv_dim + 2 * I + I + H + h->n_experts)
             + (size_t)B * h->n_heads * S + 2 * (size_t)B * S * m->kv_dim;
    size_t q = B * (H + m->q_dim + I) * 2;          // int8 + scales (generous)
    return f * 4 + q + 64 * 64;
}


static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static void route(const GosModel *m, GosState *s, int B) {
    const int E = m->h->n_experts, K = m->h->top_k;
    for (int b = 0; b < B; b++) {
        if (s->route == ROUTE_MODEL) {
            k_topk_softmax(s->rlog + (long)b * E, E, K, s->ids[b], s->gates[b]);
        } else if (s->route == ROUTE_FIXED) {
            for (int j = 0; j < K; j++) { s->ids[b][j] = j; s->gates[b][j] = 1.0f / K; }
        } else {
            // uniform: K distinct experts, gates 1/K (as fixed)
            for (int j = 0; j < K;) {
                int e = (int)(xorshift(&s->rng) % (uint64_t)E), dup = 0;
                for (int i = 0; i < j; i++) dup |= s->ids[b][i] == e;
                if (!dup) s->ids[b][j++] = e;
            }
            for (int j = 0; j < K; j++) s->gates[b][j] = 1.0f / K;
        }
    }
}

// GOS_TRACE_POS (debug): from this position on, print every phase entry, so a
// hung chip's last line names the operation it is stuck in.
#ifdef GOS_TRACE_POS
static int trace_pos;
#define TR(name) do { if (trace_pos >= GOS_TRACE_POS) plat_printf("TR %d %s\n", trace_pos, name); } while (0)
#else
#define TR(name) ((void)0)
#endif

void gos_layer(const GosModel *m, GosState *s, int pos) {
#ifdef GOS_TRACE_POS
    trace_pos = pos;
#endif
    BC(0, pos); BC(3, 0);
#ifdef GOS_PROBE
    {
        uint64_t sp;
        __asm__ volatile("mv %0, sp" : "=r"(sp));
        gos_probe_ptr[0] = (uint64_t)s->xb; gos_probe_ptr[1] = (uint64_t)s->aq.q; gos_probe_ptr[2] = (uint64_t)s->aq.s;
        gos_probe_ptr[3] = (uint64_t)s->kc; gos_probe_ptr[4] = (uint64_t)s->vc; gos_probe_ptr[5] = (uint64_t)s->x;
        gos_probe_ptr[6] = sp; gos_probe_ptr[7] = (uint64_t)s->att;
    }
#endif
    const GosHeader *h = m->h;
    const int B = s->B, S = s->S, H = h->hidden, QD = m->q_dim, KVD = m->kv_dim, I = h->inter;
    const int E = h->n_experts, K = h->top_k, hs = h->head_dim;

    if (s->only != ONLY_EXPERT) {
        TR("PH_RMSNORM");
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s->xb, s->x, m->rms_att, H, H, B);
        PHASE_END(PH_RMSNORM);
        TR("PH_QUANT");
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, H, H, B, 32);
        PHASE_END(PH_QUANT);
        TR("PH_QKV");
        PHASE_BEGIN(PH_QKV);
        gos_matmul(m, GM_WQ, s->q, QD, s->xq, B);
        gos_matmul(m, GM_WK, s->k, KVD, s->xq, B);
        gos_matmul(m, GM_WV, s->v, KVD, s->xq, B);
        PHASE_END(PH_QKV);
        TR("PH_ELTWISE");
        PHASE_BEGIN(PH_ELTWISE);
        k_bias_add(s->q, QD, m->bq, QD, B);
        k_bias_add(s->k, KVD, m->bk, KVD, B);
        k_bias_add(s->v, KVD, m->bv, KVD, B);
        PHASE_END(PH_ELTWISE);

        TR("PH_ROPE");

        PHASE_BEGIN(PH_ROPE);
        // HF: freqs = float(pos) * inv_freq; cos/sin(freqs) * attention_scaling
        for (int i = 0; i < hs / 2; i++) {
            float f = (float)pos * m->inv_freq[i];
            s->rope_cos[i] = cosf(f) * h->rope_attn_scale;
            s->rope_sin[i] = sinf(f) * h->rope_attn_scale;
        }
        k_rope_neox(s->q, QD, h->n_heads, s->k, KVD, h->n_kv_heads, hs, s->rope_cos, s->rope_sin, B);
        PHASE_END(PH_ROPE);

        TR("PH_ATTN");

        PHASE_BEGIN(PH_ATTN);
        k_kv_store(s->kc, s->vc, s->k, s->v, pos, S, KVD, B);
        k_attention_sink(s->xb, QD, s->q, QD, s->kc, s->vc, S, s->att, pos, h->n_heads, m->kv_mul, hs, KVD,
                         0, h->n_heads, B, m->sinks, h->sliding_window);
        PHASE_END(PH_ATTN);
#if defined(GOS_AQ_FENCE) || defined(GOS_AQ_DELAY)
        // Hang hunt (results/m6/probe-f2): every wedge is in the quant right after
        // attention. Breadcrumb stage 5 = waiting here, 6 = past it.
        BC(3, 5);
#ifdef GOS_AQ_FENCE
        __asm__ volatile("fence rw, rw" ::: "memory");   // Shuttle: waits for Saturn to drain
#else
        { uint64_t t0, t; __asm__ volatile("rdcycle %0" : "=r"(t0)); do __asm__ volatile("rdcycle %0" : "=r"(t)); while (t - t0 < (GOS_AQ_DELAY)); }
#endif
        BC(3, 6);
#endif

        TR("PH_QUANT");

        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->aq, s->xb, QD, QD, B, 32);
        PHASE_END(PH_QUANT);
        TR("PH_WO");
        PHASE_BEGIN(PH_WO);
        gos_matmul(m, GM_WO, s->xb2, H, s->aq, B);
        PHASE_END(PH_WO);
        TR("PH_ELTWISE");
        PHASE_BEGIN(PH_ELTWISE);
        k_bias_add(s->xb2, H, m->bo, H, B);         // bo is zero on ranks > 0 (pack_gptoss --tp)
        if (h->tp_n <= 1) k_residual_add(s->x, s->xb2, H, H, B);
        PHASE_END(PH_ELTWISE);
        if (h->tp_n > 1) {                          // D6: all-reduce of the wo partials
            TR("PH_COMM");
            PHASE_BEGIN(PH_COMM);
            TR("ar_att"); tp_allreduce_add(TC_AR_ATT, s->x, s->xb2, (size_t)B * H);
            PHASE_END(PH_COMM);
        }
        if (s->only == ONLY_ATTN) {
            unsigned char none[GOS_MAX_E] = { 0 };
            stage_post_experts(none, E);        // ends the step in the staging queue
            return;
        }
    }

    TR("PH_RMSNORM");

    PHASE_BEGIN(PH_RMSNORM);
    k_rmsnorm(s->xb, s->x, m->rms_ffn, H, H, B);
    PHASE_END(PH_RMSNORM);
    TR("PH_QUANT");
    PHASE_BEGIN(PH_QUANT);
    k_quantize_q8(s->xq, s->xb, H, H, B, 32);
    PHASE_END(PH_QUANT);

    // router (always runs)
    TR("PH_EMBED");
    PHASE_BEGIN(PH_EMBED);              // "router" in the gptoss binary
    gos_matmul(m, GM_WR, s->rlog, E, s->xq, B);
    k_bias_add(s->rlog, E, m->br, E, B);
    route(m, s, B);
    PHASE_END(PH_EMBED);

    // union of chosen experts, ascending
    unsigned char used[GOS_MAX_E];
    memset(used, 0, sizeof used);
    for (int b = 0; b < B; b++) for (int j = 0; j < K; j++) used[s->ids[b][j]] = 1;
    if (s->only == ONLY_EXPERT) {           // gate 3: one expert, the lowest chosen
        int first = -1;
        for (int e = 0; e < E; e++) if (used[e]) { if (first < 0) first = e; else used[e] = 0; }
    }
    for (int e = 0; e < E; e++)
        if (used[e] && !m->mats[GM_GU(e)].pk) { plat_printf("gos: expert %d not in this image\n", e); plat_exit(4); }
    stage_post_experts(used, E);

    memset(s->moe, 0, sizeof(float) * (size_t)B * H);
    for (int e = 0; e < E; e++) {
        if (!used[e]) continue;
        TR("PH_W13");
        PHASE_BEGIN(PH_W13);
        gos_matmul(m, GM_GU(e), s->hb, 2 * I, s->xq, B);
        PHASE_END(PH_W13);
        TR("PH_ELTWISE");
        PHASE_BEGIN(PH_ELTWISE);
        k_bias_add(s->hb, 2 * I, m->bgu[e], 2 * I, B);
        k_swiglu_clamp(s->hact, I, s->hb, 2 * I, I, h->swiglu_alpha, h->swiglu_limit, B);
        PHASE_END(PH_ELTWISE);
        TR("PH_QUANT");
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->hq, s->hact, I, I, B, 32);
        PHASE_END(PH_QUANT);
        TR("PH_W2");
        PHASE_BEGIN(PH_W2);
        gos_matmul(m, GM_DN(e), s->y, H, s->hq, B);
        PHASE_END(PH_W2);
        TR("PH_ELTWISE");
        PHASE_BEGIN(PH_ELTWISE);
        k_bias_add(s->y, H, m->bdn[e], H, B);
        for (int b = 0; b < B; b++)
            for (int j = 0; j < K; j++)
                if (s->ids[b][j] == e) k_axpy(s->moe + (long)b * H, s->y + (long)b * H, s->gates[b][j], H);
        PHASE_END(PH_ELTWISE);
    }
    if (h->tp_n > 1) {                              // D6: all-reduce of the MoE partials
        TR("PH_COMM");
        PHASE_BEGIN(PH_COMM);
        TR("ar_ffn"); tp_allreduce_add(TC_AR_FFN, s->x, s->moe, (size_t)B * H);
        PHASE_END(PH_COMM);
    } else {
        TR("PH_ELTWISE");
        PHASE_BEGIN(PH_ELTWISE);
        k_residual_add(s->x, s->moe, H, H, B);
        PHASE_END(PH_ELTWISE);
    }
}

void gos_cls(const GosModel *m, GosState *s, const float *x, float *logits) {
    const int H = m->h->hidden, B = s->B;
    PHASE_BEGIN(PH_QUANT);
    k_quantize_q8(s->xq, x, H, H, B, 32);
    PHASE_END(PH_QUANT);
    PHASE_BEGIN(PH_CLS);
    gos_matmul(m, 0, logits, m->h->vocab, s->xq, B);
    PHASE_END(PH_CLS);
}
