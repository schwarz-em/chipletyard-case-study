// Transformer forward pass for B sequences in lockstep. Op order matches
// upstream runq.c forward(); see kernels.h for the bit-exactness contract.
#include <string.h>
#include "llm.h"
#include "par.h"
#include "phase.h"

void forward(const Model *m, State *s, const int *tokens, int pos) {
    const Config *p = &m->c;
    const int B = s->B, S = s->seq_stride, gs = m->gs;
    const int dim = p->dim, hidden_dim = p->hidden_dim, kv_dim = m->kv_dim;
    const int head_size = m->head_size;

    // copy the token embedding into x
    PHASE_BEGIN(PH_EMBED);
    for (int b = 0; b < B; b++) k_embed(s->x + (long)b * dim, m->tok_emb, tokens[b], dim, gs);
    PHASE_END(PH_EMBED);

    for (int l = 0; l < p->n_layers; l++) {
        const LayerWeights *w = &m->layers[l];

        // attention rmsnorm
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s->xb, s->x, w->rms_att, dim, dim, B);
        PHASE_END(PH_RMSNORM);

        // qkv matmuls for this position
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, dim, dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_QKV);
        par_matmul(s->q, dim, s->xq, w->wq, dim, 0, dim, B, gs);
        par_matmul(s->k, kv_dim, s->xq, w->wk, dim, 0, kv_dim, B, gs);
        par_matmul(s->v, kv_dim, s->xq, w->wv, dim, 0, kv_dim, B, gs);
        PHASE_END(PH_QKV);

        // RoPE relative positional encoding
        PHASE_BEGIN(PH_ROPE);
        k_rope(s->q, dim, s->k, kv_dim, dim, kv_dim, head_size, pos, B);
        PHASE_END(PH_ROPE);

        // save key,value at this time step (pos) to our kv cache
        PHASE_BEGIN(PH_ATTN);
        float *kc = s->key_cache + (long)l * B * S * kv_dim;
        float *vc = s->value_cache + (long)l * B * S * kv_dim;
        for (int b = 0; b < B; b++) {
            memcpy(kc + ((long)b * S + pos) * kv_dim, s->k + (long)b * kv_dim, kv_dim * sizeof(float));
            memcpy(vc + ((long)b * S + pos) * kv_dim, s->v + (long)b * kv_dim, kv_dim * sizeof(float));
        }

        // multihead attention over all heads
        par_attention(s->xb, dim, s->q, dim, kc, vc, S, s->att, pos,
                    p->n_heads, m->kv_mul, head_size, kv_dim, 0, p->n_heads, B);
        PHASE_END(PH_ATTN);

        // final matmul to get the output of the attention
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, dim, dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_WO);
        par_matmul(s->xb2, dim, s->xq, w->wo, dim, 0, dim, B, gs);
        PHASE_END(PH_WO);

        // residual connection back into x
        PHASE_BEGIN(PH_ELTWISE);
        k_residual_add(s->x, s->xb2, dim, dim, B);
        PHASE_END(PH_ELTWISE);

        // ffn rmsnorm
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s->xb, s->x, w->rms_ffn, dim, dim, B);
        PHASE_END(PH_RMSNORM);

        // self.w2(F.silu(self.w1(x)) * self.w3(x))
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->xq, s->xb, dim, dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_W13);
        par_matmul(s->hb, hidden_dim, s->xq, w->w1, dim, 0, hidden_dim, B, gs);
        par_matmul(s->hb2, hidden_dim, s->xq, w->w3, dim, 0, hidden_dim, B, gs);
        PHASE_END(PH_W13);

        // SwiGLU non-linearity
        PHASE_BEGIN(PH_ELTWISE);
        k_swiglu(s->hb, s->hb2, hidden_dim, hidden_dim, B);
        PHASE_END(PH_ELTWISE);

        // final matmul to get the output of the ffn
        PHASE_BEGIN(PH_QUANT);
        k_quantize_q8(s->hq, s->hb, hidden_dim, hidden_dim, B, gs);
        PHASE_END(PH_QUANT);
        PHASE_BEGIN(PH_W2);
        par_matmul(s->xb, dim, s->hq, w->w2, hidden_dim, 0, dim, B, gs);
        PHASE_END(PH_W2);

        // residual connection
        PHASE_BEGIN(PH_ELTWISE);
        k_residual_add(s->x, s->xb, dim, dim, B);
        PHASE_END(PH_ELTWISE);
    }

    // final rmsnorm (in place, as upstream)
    PHASE_BEGIN(PH_RMSNORM);
    k_rmsnorm(s->x, s->x, m->rms_final, dim, dim, B);
    PHASE_END(PH_RMSNORM);

    // classifier into logits
    PHASE_BEGIN(PH_QUANT);
    k_quantize_q8(s->xq, s->x, dim, dim, B, gs);
    PHASE_END(PH_QUANT);
    PHASE_BEGIN(PH_CLS);
    par_matmul(s->logits, p->vocab_size, s->xq, m->wcls, dim, 0, p->vocab_size, B, gs);
    PHASE_END(PH_CLS);
}
