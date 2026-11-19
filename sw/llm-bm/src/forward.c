// Transformer forward pass for B sequences in lockstep. Op order matches
// upstream runq.c forward(); see kernels.h for the bit-exactness contract.
#include <string.h>
#include "llm.h"
#include "par.h"
#include "phase.h"
#include "stage.h"
#include "tp.h"

// FWD_DEBUG (debug builds only): at pos < FWD_DEBUG, print an FNV-1a checksum and
// the first value's bits after every kernel, to find where a run diverges from Spike.
//   DBG <pos> <layer> <name> <fnv> <first word>
#ifdef FWD_DEBUG
#include <stdio.h>
#include <stdint.h>
static void dbg(int pos, int l, const char *name, const void *p, long n) {
    if (pos >= FWD_DEBUG) return;
    const uint8_t *b = p; uint32_t h = 2166136261u, w0; memcpy(&w0, p, 4);
    for (long i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    printf("DBG %d %d %s %08x %08x\n", pos, l, name, h, w0);
}
#define DBG(name, p, n) dbg(pos, l, name, p, (long)(n))
#else
#define DBG(name, p, n) ((void)0)
#endif

void forward(const Model *m, State *s, const int *tokens, int pos) {
    const Config *p = &m->c;
    const int B = s->B, S = s->seq_stride, gs = m->gs;
    const int dim = p->dim, hidden_dim = p->hidden_dim, kv_dim = m->kv_dim;
    const int head_size = m->head_size;
    const int q_dim = m->q_dim;    // dim, or this chip's heads under TP (plans/M5.md T1)

    // copy the token embedding into x
    PHASE_BEGIN(PH_EMBED);
    for (int b = 0; b < B; b++) k_embed(s->x + (long)b * dim, m->tok_emb, tokens[b], dim, gs);
    PHASE_END(PH_EMBED);
    { int l = -1; DBG("embed", s->x, 4L * B * dim); }

    for (int l = 0; l < p->n_layers; l++) {
        const LayerWeights *w = &m->layers[l];

        // attention rmsnorm
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s->xb, s->x, w->rms_att, dim, dim, B);
        DBG("rms_att", s->xb, 4L * B * dim);
        PHASE_END(PH_RMSNORM);

        // qkv matmuls for this position
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, dim, dim, B, gs);
        DBG("q8_att", s->xq.q, (long)B * dim); DBG("q8s_att", s->xq.s, 4L * B * dim / gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_QKV);
        stage_matmul(m, MAT_ID(l, M_WQ), s->q, q_dim, s->xq, B);
        DBG("wq", s->q, 4L * B * q_dim);
        stage_matmul(m, MAT_ID(l, M_WK), s->k, kv_dim, s->xq, B);
        DBG("wk", s->k, 4L * B * kv_dim);
        stage_matmul(m, MAT_ID(l, M_WV), s->v, kv_dim, s->xq, B);
        DBG("wv", s->v, 4L * B * kv_dim);
        PHASE_END(PH_QKV);

        // RoPE relative positional encoding
        PHASE_BEGIN(PH_ROPE);
        k_rope(s->q, q_dim, s->k, kv_dim, q_dim, kv_dim, head_size, pos, B);
        DBG("rope_q", s->q, 4L * B * q_dim); DBG("rope_k", s->k, 4L * B * kv_dim);
        PHASE_END(PH_ROPE);

        // save key,value at this time step (pos) to our kv cache
        PHASE_BEGIN(PH_ATTN);
        float *kc = s->key_cache + (long)l * B * S * kv_dim;
        float *vc = s->value_cache + (long)l * B * S * kv_dim;
        k_kv_store(kc, vc, s->k, s->v, pos, S, kv_dim, B);

        // multihead attention over all heads
        par_attention(s->xb, q_dim, s->q, q_dim, kc, vc, S, s->att, pos,
                    p->n_heads, m->kv_mul, head_size, kv_dim, 0, p->n_heads, B);
        DBG("attn", s->xb, 4L * B * q_dim);
        PHASE_END(PH_ATTN);

        // final matmul to get the output of the attention
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, q_dim, q_dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_WO);
        stage_matmul(m, MAT_ID(l, M_WO), s->xb2, dim, s->xq, B);
        DBG("wo", s->xb2, 4L * B * dim);
        PHASE_END(PH_WO);

        // residual connection back into x (under TP: all-reduce of the wo partials)
        if (m->tp_n > 1) {
            PHASE_BEGIN(PH_COMM);
            tp_allreduce_add(TC_AR_ATT, s->x, s->xb2, (size_t)B * dim);
            PHASE_END(PH_COMM);
        } else {
            PHASE_BEGIN(PH_ELTWISE);
            k_residual_add(s->x, s->xb2, dim, dim, B);
            PHASE_END(PH_ELTWISE);
        }
        DBG("res1", s->x, 4L * B * dim);

        // ffn rmsnorm
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s->xb, s->x, w->rms_ffn, dim, dim, B);
        DBG("rms_ffn", s->xb, 4L * B * dim);
        PHASE_END(PH_RMSNORM);

        // self.w2(F.silu(self.w1(x)) * self.w3(x))
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, dim, dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_W13);
        stage_matmul(m, MAT_ID(l, M_W1), s->hb, hidden_dim, s->xq, B);
        DBG("w1", s->hb, 4L * B * hidden_dim);
        stage_matmul(m, MAT_ID(l, M_W3), s->hb2, hidden_dim, s->xq, B);
        DBG("w3", s->hb2, 4L * B * hidden_dim);
        PHASE_END(PH_W13);

        // SwiGLU non-linearity
        PHASE_BEGIN(PH_ELTWISE);
        k_swiglu(s->hb, s->hb2, hidden_dim, hidden_dim, B);
        DBG("swiglu", s->hb, 4L * B * hidden_dim);
        PHASE_END(PH_ELTWISE);

        // final matmul to get the output of the ffn
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->hq, s->hb, hidden_dim, hidden_dim, B, gs);
        DBG("q8_hid", s->hq.q, (long)B * hidden_dim);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_W2);
        stage_matmul(m, MAT_ID(l, M_W2), s->xb, dim, s->hq, B);
        DBG("w2", s->xb, 4L * B * dim);
        PHASE_END(PH_W2);

        // residual connection (under TP: all-reduce of the w2 partials)
        if (m->tp_n > 1) {
            PHASE_BEGIN(PH_COMM);
            tp_allreduce_add(TC_AR_FFN, s->x, s->xb, (size_t)B * dim);
            PHASE_END(PH_COMM);
        } else {
            PHASE_BEGIN(PH_ELTWISE);
            k_residual_add(s->x, s->xb, dim, dim, B);
            PHASE_END(PH_ELTWISE);
        }
        DBG("res2", s->x, 4L * B * dim);
    }

    // final rmsnorm (in place, as upstream)
    PHASE_BEGIN(PH_RMSNORM);
    k_rmsnorm(s->x, s->x, m->rms_final, dim, dim, B);
    { int l = 99; DBG("rms_final", s->x, 4L * B * dim); }
    PHASE_END(PH_RMSNORM);

    // classifier into logits
    PHASE_BEGIN(PH_QUANT);
    k_quantize_q8(s->xq, s->x, dim, dim, B, gs);
    PHASE_END(PH_QUANT);
    PHASE_BEGIN(PH_CLS);
    stage_matmul(m, MAT_ID(p->n_layers, 0), s->logits, p->vocab_size, s->xq, B);
    { int l = 99; DBG("logits", s->logits, 4L * B * p->vocab_size); }
    PHASE_END(PH_CLS);
}
