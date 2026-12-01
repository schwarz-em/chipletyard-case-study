// Scalar reference kernels: upstream llama2.c runq.c's math, with batch,
// row-range and head-range loops added around it. The floating-point
// expressions inside are copied from runq.c and must stay identical (same
// operations, same order, same types) to keep the bit-exact gate.
#include <math.h>
#include <string.h>
#include "kernels.h"
#include "blob.h"

// In vector builds (KERNELS=rvv|vme) the reference kernels are weak, so the
// fast kernels override them one at a time; the rest fall back to these.
#ifdef KREF_WEAK
#define KREF __attribute__((weak))
#else
#define KREF
#endif

KREF size_t kernels_pack_bytes(int d, int n, int gs) { (void)d; (void)n; (void)gs; return 0; }
KREF void kernels_pack(QView w, int d, int n, int gs, void *buf) { (void)w; (void)d; (void)n; (void)gs; (void)buf; }

KREF void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    // W (d,n) @ x (n,) -> out (d,), for rows [r0, r1) and each sequence.
    // The weight row is read once per row and applied to all B sequences.
    const int ng = n / gs;
    for (int i = r0; i < r1; i++) {
        const int8_t *wq = w.q + (long)i * n;
        const float *ws = w.s + (long)i * ng;
        for (int b = 0; b < B; b++) {
            const int8_t *xq = x.q + (long)b * n;
            const float *xs = x.s + (long)b * ng;
            float val = 0.0f;
            int32_t ival = 0;
            for (int j = 0; j <= n - gs; j += gs) {
                for (int k = 0; k < gs; k++) {
                    ival += ((int32_t) xq[j + k]) * ((int32_t) wq[j + k]);
                }
                val += ((float) ival) * ws[j / gs] * xs[j / gs];
                ival = 0;
            }
            out[(long)b * ldo + i] = val;
        }
    }
}

// Packed pass over blob-v2 row-block records (layout: src/kernels_pack.h), in
// the reference's floating-point order (bit-exact with k_matmul_q8 above).
KREF void k_matmul_q8_packed(float *out, int ldo, QBuf x, const void *rbs, int n, int rows, int B, int gs) {
    const int ng = n / gs;
    const size_t rbb = BLOB_PK_RB_BYTES(ng);
    for (int i = 0; i < rows; i++) {
        const uint8_t *rec = (const uint8_t *)rbs + (size_t)(i / 32) * rbb;
        const int8_t *q = (const int8_t *)rec;
        const float *s = (const float *)(rec + (size_t)ng * 32 * 32);
        const int r = i % 32;
        for (int b = 0; b < B; b++) {
            const int8_t *xq = x.q + (long)b * n;
            const float *xs = x.s + (long)b * ng;
            float val = 0.0f;
            for (int g = 0; g < ng; g++) {
                int32_t ival = 0;
                for (int k = 0; k < gs; k++) ival += (int32_t)xq[g * gs + k] * (int32_t)q[((size_t)g * 32 + k) * 32 + r];
                val += ((float)ival) * s[g * 32 + r] * xs[g];
            }
            out[(long)b * ldo + i] = val;
        }
    }
}

KREF void k_matmul_q8_packed_sl(float *out, int ldo, QBuf x, const void *rbs, int n, int g0, int ngs,
                                int rows, int B, int gs, int acc) {
    const int ng = n / gs;
    const size_t rbb = BLOB_PK_RB_BYTES(ngs);
    for (int i = 0; i < rows; i++) {
        const uint8_t *rec = (const uint8_t *)rbs + (size_t)(i / 32) * rbb;
        const int8_t *q = (const int8_t *)rec;
        const float *s = (const float *)(rec + (size_t)ngs * 32 * 32);
        const int r = i % 32;
        for (int b = 0; b < B; b++) {
            const int8_t *xq = x.q + (long)b * n + g0 * gs;
            const float *xs = x.s + (long)b * ng + g0;
            float val = acc ? out[(long)b * ldo + i] : 0.0f;
            for (int g = 0; g < ngs; g++) {
                int32_t ival = 0;
                for (int k = 0; k < gs; k++) ival += (int32_t)xq[g * gs + k] * (int32_t)q[((size_t)g * 32 + k) * 32 + r];
                val += ((float)ival) * s[g * 32 + r] * xs[g];
            }
            out[(long)b * ldo + i] = val;
        }
    }
}

KREF void k_quantize_q8(QBuf xq, const float *xin, int ldx, int n, int B, int gs) {
    const int num_groups = n / gs;
    float Q_MAX = 127.0f;
    for (int b = 0; b < B; b++) {
        const float *x = xin + (long)b * ldx;
        int8_t *q = xq.q + (long)b * n;
        float *s = xq.s + (long)b * num_groups;
        for (int group = 0; group < num_groups; group++) {
            // find the max absolute value in the current group
            float wmax = 0.0;
            for (int i = 0; i < gs; i++) {
                float val = fabs(x[group * gs + i]);
                if (val > wmax) {
                    wmax = val;
                }
            }
            // calculate and write the scaling factor
            float scale = wmax / Q_MAX;
            s[group] = scale;
            // calculate and write the quantized values
            for (int i = 0; i < gs; i++) {
                float quant_value = x[group * gs + i] / scale; // scale
                int8_t quantized = (int8_t) round(quant_value); // round and clamp
                q[group * gs + i] = quantized;
            }
        }
    }
}

KREF void k_embed(float *x, QView emb, int token, int dim, int gs) {
    // Same values as upstream's dequantize() of the whole table, one row only.
    const long base = (long)token * dim;
    for (int i = 0; i < dim; i++) {
        x[i] = emb.q[base + i] * emb.s[(base + i) / gs];
    }
}

KREF void k_rmsnorm(float *o_all, const float *x_all, const float *weight, int ld, int size, int B) {
    for (int b = 0; b < B; b++) {
        float *o = o_all + (long)b * ld;
        const float *x = x_all + (long)b * ld;
        // calculate sum of squares
        float ss = 0.0f;
        for (int j = 0; j < size; j++) {
            ss += x[j] * x[j];
        }
        ss /= size;
        ss += 1e-5f;
        ss = 1.0f / sqrtf(ss);
        // normalize and scale
        for (int j = 0; j < size; j++) {
            o[j] = weight[j] * (ss * x[j]);
        }
    }
}

KREF void k_rope(float *q_all, int ldq, float *k_all, int ldk, int dim, int kv_dim, int head_size, int pos, int B) {
    for (int b = 0; b < B; b++) {
        float *qv = q_all + (long)b * ldq;
        float *kv = k_all + (long)b * ldk;
        for (int i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? qv : kv; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }
    }
}

static void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

KREF void k_kv_store(float *kcache, float *vcache, const float *k, const float *v,
                     int pos, int seq_stride, int kv_dim, int B) {
    for (int b = 0; b < B; b++) {
        memcpy(kcache + ((long)b * seq_stride + pos) * kv_dim, k + (long)b * kv_dim, kv_dim * sizeof(float));
        memcpy(vcache + ((long)b * seq_stride + pos) * kv_dim, v + (long)b * kv_dim, kv_dim * sizeof(float));
    }
}

KREF void k_attention(float *xb_all, int ldx, const float *q_all, int ldq,
                 const float *kcache, const float *vcache, int seq_stride,
                 float *att_all, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                 int h0, int h1, int B) {
    for (int b = 0; b < B; b++) {
        const float *kc = kcache + (long)b * seq_stride * kv_dim;
        const float *vc = vcache + (long)b * seq_stride * kv_dim;
        for (int h = h0; h < h1; h++) {
            // get the query vector for this head
            const float* q = q_all + (long)b * ldq + h * head_size;
            // attention scores for this head
            float* att = att_all + ((long)b * n_heads + h) * seq_stride;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                const float* k = kc + (long)t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            float* xb = xb_all + (long)b * ldx + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                const float* v = vc + (long)t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
    }
}

KREF void k_swiglu(float *hb_all, const float *hb2_all, int ld, int hidden_dim, int B) {
    for (int b = 0; b < B; b++) {
        float *hb = hb_all + (long)b * ld;
        const float *hb2 = hb2_all + (long)b * ld;
        for (int i = 0; i < hidden_dim; i++) {
            float val = hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= hb2[i];
            hb[i] = val;
        }
    }
}

KREF void k_residual_add(float *x_all, const float *y_all, int ld, int dim, int B) {
    for (int b = 0; b < B; b++) {
        float *x = x_all + (long)b * ld;
        const float *y = y_all + (long)b * ld;
        for (int i = 0; i < dim; i++) {
            x[i] += y[i];
        }
    }
}

KREF int k_argmax(const float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

// ---- GPT-OSS (plans/M6.md S2): written to follow HF modeling_gpt_oss.py's
// operation order (fp32).
KREF void k_bias_add(float *x, int ld, const float *bias, int n, int B) {
    for (int b = 0; b < B; b++)
        for (int i = 0; i < n; i++) x[(long)b * ld + i] += bias[i];
}

KREF void k_rope_neox(float *q, int ldq, int nqh, float *k, int ldk, int nkh, int hs,
                      const float *cs, const float *sn, int B) {
    const int h2 = hs / 2;
    for (int b = 0; b < B; b++)
        for (int v = 0; v < 2; v++) {
            float *base = v == 0 ? q + (long)b * ldq : k + (long)b * ldk;
            const int nh = v == 0 ? nqh : nkh;
            for (int h = 0; h < nh; h++) {
                float *x = base + h * hs;
                for (int i = 0; i < h2; i++) {
                    float x1 = x[i], x2 = x[i + h2];
                    x[i] = x1 * cs[i] - x2 * sn[i];
                    x[i + h2] = x2 * cs[i] + x1 * sn[i];
                }
            }
        }
}

KREF void k_attention_sink(float *xb_all, int ldx, const float *q_all, int ldq,
                           const float *kcache, const float *vcache, int seq_stride,
                           float *att_all, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                           int h0, int h1, int B, const float *sinks, int window) {
    const int t0 = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    for (int b = 0; b < B; b++) {
        const float *kc = kcache + (long)b * seq_stride * kv_dim;
        const float *vc = vcache + (long)b * seq_stride * kv_dim;
        for (int h = h0; h < h1; h++) {
            const float *q = q_all + (long)b * ldq + h * head_size;
            float *att = att_all + ((long)b * n_heads + h) * seq_stride;
            for (int t = t0; t <= pos; t++) {
                const float *k = kc + (long)t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score / sqrtf(head_size);
            }
            float mx = sinks[h];
            for (int t = t0; t <= pos; t++) if (att[t] > mx) mx = att[t];
            float sum = 0.0f;
            for (int t = t0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
            sum += expf(sinks[h] - mx);
            float *xb = xb_all + (long)b * ldx + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = t0; t <= pos; t++) {
                const float *v = vc + (long)t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t] / sum;
                for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }
    }
}

KREF void k_topk_softmax(const float *logits, int E, int k, int *ids, float *w) {
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int i = 0; i < j; i++) if (ids[i] == e) taken = 1;
            if (!taken && (best < 0 || logits[e] > logits[best])) best = e;
        }
        ids[j] = best;
    }
    float mx = logits[ids[0]], sum = 0.0f;
    for (int j = 0; j < k; j++) { w[j] = expf(logits[ids[j]] - mx); sum += w[j]; }
    for (int j = 0; j < k; j++) w[j] /= sum;
}

KREF void k_swiglu_clamp(float *out, int ldo, const float *gu, int ldg, int n, float alpha, float limit, int B) {
    for (int b = 0; b < B; b++) {
        const float *g = gu + (long)b * ldg, *u = g + n;
        float *o = out + (long)b * ldo;
        for (int i = 0; i < n; i++) {
            float gate = g[i] > limit ? limit : g[i];
            float up = u[i] > limit ? limit : (u[i] < -limit ? -limit : u[i]);
            float glu = gate * (1.0f / (1.0f + expf(-(gate * alpha))));
            o[i] = (up + 1.0f) * glu;
        }
    }
}

KREF void k_axpy(float *acc, const float *y, float w, int n) {
    for (int i = 0; i < n; i++) acc[i] += y[i] * w;
}
