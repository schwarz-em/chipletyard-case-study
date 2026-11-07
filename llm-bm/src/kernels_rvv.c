// Saturn RVV kernels (plans/M3.md). Built for KERNELS=rvv|vme with -march=rv64gcv;
// any kernel not defined here falls back to the weak reference in kernels_ref.c.
// Not bit-exact with upstream: checked by --check (M3 K1).
//
// Assumes VLEN >= 256 (Iris Shuttle: VLEN 256, DLEN 128): one e8m1 register holds
// the 32 rows of a packed block.
#include <math.h>
#include <riscv_vector.h>
#include <string.h>
#include "kernels.h"
#include "platform.h"

// ---------------------------------------------------------------------------
// Repacked Q8_0 matmul weights (K2: repack only where it pays; this is the GEMV's).
//
// Rows are taken in blocks of RB = 32 (one int8 vector register). For block rb
// and group g, the 32x32 int8 weights are stored k-major, [k][row], so each k is
// one unit-stride load across the block's rows, followed by the block's 32 row
// scales for that group:
//     q[rb][g][k][r]   int8,  RB*gs bytes per (rb, g)
//     s[rb][g][r]      fp32,  RB floats per (rb, g)
// Rows past d are zero-padded. The packed copy is found by the original
// QView's q pointer (a small registry filled by kernels_pack).
#include "kernels_pack.h"
#define MAX_PACKED 512

static Packed packed[MAX_PACKED];
static int n_packed;

size_t kernels_pack_bytes(int d, int n, int gs) {
    if (gs != 32) return 0;                 // the layout assumes gs == RB == 32
    size_t nb = (size_t)(d + RB - 1) / RB, ng = (size_t)n / gs;
    size_t qb = nb * ng * RB * gs, sb = nb * ng * RB * sizeof(float);
    return qb + ((sb + 63) & ~(size_t)63) + 64;
}

void kernels_pack(QView w, int d, int n, int gs, void *buf) {
    if (n_packed == MAX_PACKED) { plat_printf("kernels_pack: registry full\n"); plat_exit(3); }
    const int nb = (d + RB - 1) / RB, ng = n / gs;
    int8_t *q = (int8_t *)buf;
    float *s = (float *)(((uintptr_t)(q + (size_t)nb * ng * RB * gs) + 63) & ~(uintptr_t)63);
    for (int rb = 0; rb < nb; rb++)
        for (int g = 0; g < ng; g++) {
            int8_t *qd = q + ((size_t)rb * ng + g) * RB * gs;
            float *sd = s + ((size_t)rb * ng + g) * RB;
            for (int r = 0; r < RB; r++) {
                int row = rb * RB + r;
                sd[r] = row < d ? w.s[(size_t)row * ng + g] : 0.0f;
                for (int k = 0; k < gs; k++)
                    qd[k * RB + r] = row < d ? w.q[(size_t)row * n + g * gs + pack_k(k)] : 0;
            }
        }
    packed[n_packed++] = (Packed){ w.q, q, s, d, n, nb, ng };
}

const Packed *find_packed(const int8_t *q) {
    for (int i = 0; i < n_packed; i++) if (packed[i].orig_q == q) return &packed[i];
    return 0;
}

// Reference fallback (weak symbol in kernels_ref.c is overridden by this file,
// so keep a private copy of the scalar loop for unpacked weights / odd ranges).
void matmul_scalar(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    const int ng = n / gs;
    for (int i = r0; i < r1; i++)
        for (int b = 0; b < B; b++) {
            const int8_t *xq = x.q + (long)b * n, *wq = w.q + (long)i * n;
            const float *xs = x.s + (long)b * ng, *ws = w.s + (long)i * ng;
            float val = 0.0f;
            for (int g = 0; g < ng; g++) {
                int32_t iv = 0;
                for (int k = 0; k < gs; k++) iv += (int32_t)xq[g * gs + k] * (int32_t)wq[g * gs + k];
                val += (float)iv * ws[g] * xs[g];
            }
            out[(long)b * ldo + i] = val;
        }
}

// RVV GEMV over the packed layout: lanes = the block's rows. Per group: 16 pairs
// of k, each pair a widening multiply and widening multiply-accumulate into
// int16 (|q| <= 127, so two products fit), widened into the int32 accumulator;
// then the fused epilogue acc += float(ival) * (ws * xs).
void k_matmul_q8_rvv(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    const Packed *p = find_packed(w.q);
    if (!p || gs != RB || r0 % RB) { matmul_scalar(out, ldo, x, w, n, r0, r1, B, gs); return; }
    const int ng = p->ng;
    for (int rb = r0 / RB; rb * RB < r1; rb++) {
        int rows = r1 - rb * RB;
        if (rows > RB) rows = RB;
        size_t vl = __riscv_vsetvl_e8m1(rows);
        for (int b = 0; b < B; b++) {
            const int8_t *xq = x.q + (long)b * n;
            const float *xs = x.s + (long)b * ng;
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int g = 0; g < ng; g++) {
                const int8_t *wk = p->q + ((size_t)rb * ng + g) * RB * RB;
                const int8_t *xg = xq + g * RB;
                vint32m4_t ai = __riscv_vmv_v_x_i32m4(0, vl);
                for (int k = 0; k < RB; k += 2) {
                    vint8m1_t w0 = __riscv_vle8_v_i8m1(wk + k * RB, vl);
                    vint8m1_t w1 = __riscv_vle8_v_i8m1(wk + (k + 1) * RB, vl);
                    vint16m2_t pr = __riscv_vwmul_vx_i16m2(w0, xg[pack_k(k)], vl);
                    pr = __riscv_vwmacc_vx_i16m2(pr, xg[pack_k(k + 1)], w1, vl);
                    ai = __riscv_vwadd_wv_i32m4(ai, pr, vl);
                }
#ifdef GEMV_PROFILE                                 // kernel_rates only: skip the epilogue
                acc = __riscv_vreinterpret_v_i32m4_f32m4(ai); continue;
#endif
                vfloat32m4_t f = __riscv_vfcvt_f_x_v_f32m4(ai, vl);
                vfloat32m4_t s = __riscv_vle32_v_f32m4(p->s + ((size_t)rb * ng + g) * RB, vl);
                s = __riscv_vfmul_vf_f32m4(s, xs[g], vl);
                acc = __riscv_vfmacc_vv_f32m4(acc, f, s, vl);
            }
            __riscv_vse32_v_f32m4(out + (long)b * ldo + rb * RB, acc, vl);
        }
    }
}

// KERNELS=rvv: the RVV GEMV is the matmul. KERNELS=vme: kernels_vme.c defines
// k_matmul_q8 (VME for B >= 2, this GEMV for B == 1).
#ifndef KVME
void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    k_matmul_q8_rvv(out, ldo, x, w, n, r0, r1, B, gs);
}
#endif

// ---------------------------------------------------------------------------
// fp32 vector exp (K3): x = n*ln2 + r, |r| <= ln2/2, Cephes expf polynomial for
// e^r, times 2^n built in the exponent bits. Inputs are clamped to [-87, 88]
// (2^n stays normal); softmax and SiLU never need more range than that.
static inline vfloat32m8_t vexp_f32m8(vfloat32m8_t x, size_t vl) {
    x = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(x, -87.0f, vl), 88.0f, vl);
    vint32m8_t n = __riscv_vfcvt_x_f_v_i32m8(__riscv_vfmul_vf_f32m8(x, 1.44269504088896341f, vl), vl);
    vfloat32m8_t nf = __riscv_vfcvt_f_x_v_f32m8(n, vl);
    vfloat32m8_t r = __riscv_vfnmsac_vf_f32m8(x, 0.693359375f, nf, vl);      // x - n*C1
    r = __riscv_vfnmsac_vf_f32m8(r, -2.12194440e-4f, nf, vl);                // - n*C2
    vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(5.0000001201e-1f, vl), vl);
    vfloat32m8_t r2 = __riscv_vfmul_vv_f32m8(r, r, vl);
    vfloat32m8_t y = __riscv_vfmacc_vv_f32m8(__riscv_vfadd_vf_f32m8(r, 1.0f, vl), p, r2, vl);  // 1 + r + p*r^2
    vint32m8_t e = __riscv_vsll_vx_i32m8(__riscv_vadd_vx_i32m8(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m8(y, __riscv_vreinterpret_v_i32m8_f32m8(e), vl);
}

// Array form of vexp_f32m8, for unit tests and kernel_rates (gate 4).
void k_vexp(float *o, const float *x, int n) {
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        __riscv_vse32_v_f32m8(o + i, vexp_f32m8(__riscv_vle32_v_f32m8(x + i, vl), vl), vl);
        i += vl;
    }
}

void k_quantize_q8(QBuf xq, const float *xin, int ldx, int n, int B, int gs) {
    const int ng = n / gs;
    for (int b = 0; b < B; b++) {
        const float *x = xin + (long)b * ldx;
        int8_t *q = xq.q + (long)b * n;
        float *s = xq.s + (long)b * ng;
        for (int g = 0; g < ng; g++) {
            size_t vl = __riscv_vsetvl_e32m8(gs);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(x + g * gs, vl);
            vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
            float wmax = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(v, vl), z, vl));
            float scale = wmax / 127.0f;
            s[g] = scale;
            if (wmax == 0.0f) { memset(q + g * gs, 0, gs); continue; }
            // multiply by the reciprocal: one scalar divide per group, not a vector divide
            vfloat32m8_t qf = __riscv_vfmul_vf_f32m8(v, 127.0f / wmax, vl);
            vint16m4_t qi = __riscv_vfncvt_x_f_w_i16m4(qf, vl);              // round to nearest even
            __riscv_vse8_v_i8m2(q + g * gs, __riscv_vncvt_x_x_w_i8m2(qi, vl), vl);
        }
    }
}

void k_embed(float *x, QView emb, int token, int dim, int gs) {
    const long base = (long)token * dim;
    for (int i = 0; i < dim; i += gs) {
        size_t vl = __riscv_vsetvl_e8m2(gs);
        vint16m4_t w = __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(emb.q + base + i, vl), vl);
        vfloat32m8_t f = __riscv_vfwcvt_f_x_v_f32m8(w, vl);
        __riscv_vse32_v_f32m8(x + i, __riscv_vfmul_vf_f32m8(f, emb.s[(base + i) / gs], vl), vl);
    }
}

static float vsum_sq(const float *x, int n) {
    vfloat32m1_t acc = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    for (int j = 0; j < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - j);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(x + j, vl);
        acc = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(v, v, vl), acc, vl);
        j += vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(acc);
}

void k_rmsnorm(float *o_all, const float *x_all, const float *weight, int ld, int size, int B) {
    for (int b = 0; b < B; b++) {
        float *o = o_all + (long)b * ld;
        const float *x = x_all + (long)b * ld;
        float ss = vsum_sq(x, size) / size + 1e-5f;
        ss = 1.0f / sqrtf(ss);
        for (int j = 0; j < size;) {
            size_t vl = __riscv_vsetvl_e32m8(size - j);
            vfloat32m8_t v = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + j, vl), ss, vl);
            __riscv_vse32_v_f32m8(o + j, __riscv_vfmul_vv_f32m8(v, __riscv_vle32_v_f32m8(weight + j, vl), vl), vl);
            j += vl;
        }
    }
}

// RoPE: cos/sin depend only on (pos, i % head_size), so compute them once per
// position (upstream recomputes them per layer and sequence).
#define MAX_HS 256
static float rope_cos[MAX_HS / 2], rope_sin[MAX_HS / 2];
static int rope_pos = -1, rope_hs = -1;

void k_rope(float *q_all, int ldq, float *k_all, int ldk, int dim, int kv_dim, int head_size, int pos, int B) {
    if (pos != rope_pos || head_size != rope_hs) {
        for (int j = 0; j < head_size / 2; j++) {
            float freq = 1.0f / powf(10000.0f, (2 * j) / (float)head_size);
            float val = pos * freq;
            rope_cos[j] = cosf(val);
            rope_sin[j] = sinf(val);
        }
        rope_pos = pos; rope_hs = head_size;
    }
    const int hp = head_size / 2;
    for (int b = 0; b < B; b++) {
        for (int v = 0; v < 2; v++) {
            float *vec = v == 0 ? q_all + (long)b * ldq : k_all + (long)b * ldk;
            int len = v == 0 ? dim : kv_dim;
            for (int h0 = 0; h0 < len; h0 += head_size)
                for (int j = 0; j < hp;) {
                    size_t vl = __riscv_vsetvl_e32m4(hp - j);
                    float *p = vec + h0 + 2 * j;
                    vfloat32m4x2_t pr = __riscv_vlseg2e32_v_f32m4x2(p, vl);
                    vfloat32m4_t v0 = __riscv_vget_v_f32m4x2_f32m4(pr, 0), v1 = __riscv_vget_v_f32m4x2_f32m4(pr, 1);
                    vfloat32m4_t c = __riscv_vle32_v_f32m4(rope_cos + j, vl), s = __riscv_vle32_v_f32m4(rope_sin + j, vl);
                    vfloat32m4_t o0 = __riscv_vfnmsac_vv_f32m4(__riscv_vfmul_vv_f32m4(v0, c, vl), v1, s, vl);
                    vfloat32m4_t o1 = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(v0, s, vl), v1, c, vl);
                    __riscv_vsseg2e32_v_f32m4x2(p, __riscv_vcreate_v_f32m4x2(o0, o1), vl);
                    j += vl;
                }
        }
    }
}

void k_attention(float *xb_all, int ldx, const float *q_all, int ldq,
                 const float *kcache, const float *vcache, int seq_stride,
                 float *att_all, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                 int h0, int h1, int B) {
    const float inv_sqrt = 1.0f / sqrtf(head_size);
    for (int b = 0; b < B; b++) {
        const float *kc = kcache + (long)b * seq_stride * kv_dim;
        const float *vc = vcache + (long)b * seq_stride * kv_dim;
        for (int h = h0; h < h1; h++) {
            const float *q = q_all + (long)b * ldq + h * head_size;
            float *att = att_all + ((long)b * n_heads + h) * seq_stride;
            const int kvo = (h / kv_mul) * head_size;
            // scores: one vector dot product (lanes = head dims) per timestep
            size_t vh = __riscv_vsetvl_e32m8(head_size);
            vfloat32m8_t qv = __riscv_vle32_v_f32m8(q, vh);
            for (int t = 0; t <= pos; t++) {
                vfloat32m8_t kv = __riscv_vle32_v_f32m8(kc + (long)t * kv_dim + kvo, vh);
                vfloat32m1_t sc = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(qv, kv, vh),
                                                                  __riscv_vfmv_s_f_f32m1(0.0f, 1), vh);
                att[t] = __riscv_vfmv_f_s_f32m1_f32(sc) * inv_sqrt;
            }
            // softmax over [0, pos]
            const int T = pos + 1;
            vfloat32m1_t mx = __riscv_vfmv_s_f_f32m1(att[0], 1);
            for (int t = 0; t < T;) {
                size_t vl = __riscv_vsetvl_e32m8(T - t);
                mx = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vle32_v_f32m8(att + t, vl), mx, vl);
                t += vl;
            }
            const float m = __riscv_vfmv_f_s_f32m1_f32(mx);
            vfloat32m1_t sum = __riscv_vfmv_s_f_f32m1(0.0f, 1);
            for (int t = 0; t < T;) {
                size_t vl = __riscv_vsetvl_e32m8(T - t);
                vfloat32m8_t e = vexp_f32m8(__riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(att + t, vl), m, vl), vl);
                __riscv_vse32_v_f32m8(att + t, e, vl);
                sum = __riscv_vfredusum_vs_f32m8_f32m1(e, sum, vl);
                t += vl;
            }
            const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(sum);
            // weighted sum of values: lanes = head dims
            vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vh);
            for (int t = 0; t < T; t++)
                acc = __riscv_vfmacc_vf_f32m8(acc, att[t] * inv, __riscv_vle32_v_f32m8(vc + (long)t * kv_dim + kvo, vh), vh);
            __riscv_vse32_v_f32m8(xb_all + (long)b * ldx + h * head_size, acc, vh);
        }
    }
}

void k_swiglu(float *hb_all, const float *hb2_all, int ld, int hidden_dim, int B) {
    for (int b = 0; b < B; b++) {
        float *hb = hb_all + (long)b * ld;
        const float *hb2 = hb2_all + (long)b * ld;
        for (int i = 0; i < hidden_dim;) {
            size_t vl = __riscv_vsetvl_e32m8(hidden_dim - i);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(hb + i, vl);
            vfloat32m8_t e = vexp_f32m8(__riscv_vfneg_v_f32m8(v, vl), vl);
            // sigmoid = 1 / (1 + e): 7-bit reciprocal estimate + two Newton steps
            // (y <- y * (2 - d*y)), about 28 bits; avoids Saturn's slow vector divide.
            vfloat32m8_t d = __riscv_vfadd_vf_f32m8(e, 1.0f, vl);
            vfloat32m8_t sg = __riscv_vfrec7_v_f32m8(d, vl);
            for (int it = 0; it < 2; it++)
                sg = __riscv_vfmul_vv_f32m8(sg, __riscv_vfnmsac_vv_f32m8(__riscv_vfmv_v_f_f32m8(2.0f, vl), d, sg, vl), vl);
            v = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(v, sg, vl), __riscv_vle32_v_f32m8(hb2 + i, vl), vl);
            __riscv_vse32_v_f32m8(hb + i, v, vl);
            i += vl;
        }
    }
}

void k_residual_add(float *x_all, const float *y_all, int ld, int dim, int B) {
    for (int b = 0; b < B; b++) {
        float *x = x_all + (long)b * ld;
        const float *y = y_all + (long)b * ld;
        for (int i = 0; i < dim;) {
            size_t vl = __riscv_vsetvl_e32m8(dim - i);
            __riscv_vse32_v_f32m8(x + i, __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(x + i, vl),
                                                                __riscv_vle32_v_f32m8(y + i, vl), vl), vl);
            i += vl;
        }
    }
}

int k_argmax(const float *x, int n) {
    vfloat32m1_t mx = __riscv_vfmv_s_f_f32m1(x[0], 1);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        mx = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vle32_v_f32m8(x + i, vl), mx, vl);
        i += vl;
    }
    const float m = __riscv_vfmv_f_s_f32m1_f32(mx);
    for (int i = 0; i < n;) {   // first index equal to the max (upstream semantics)
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        long f = __riscv_vfirst_m_b4(__riscv_vmfeq_vf_f32m8_b4(__riscv_vle32_v_f32m8(x + i, vl), m, vl), vl);
        if (f >= 0) return i + (int)f;
        i += vl;
    }
    return 0;
}
