// Scalar reference kernels: upstream llama2.c runq.c's math, with batch,
// row-range and head-range loops added around it. The floating-point
// expressions inside are copied from runq.c and must stay identical (same
// operations, same order, same types) to keep the bit-exact gate.
#include <math.h>
#include <string.h>
#include "kernels.h"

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
    const size_t rbb = (size_t)ng * (32 * 32 + 32 * sizeof(float));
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
