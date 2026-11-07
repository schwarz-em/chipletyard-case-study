// Saturn RVV kernels (plans/M3.md). Built for KERNELS=rvv|vme with -march=rv64gcv;
// any kernel not defined here falls back to the weak reference in kernels_ref.c.
// Not bit-exact with upstream: checked by --check (M3 K1).
//
// Assumes VLEN >= 256 (Iris Shuttle: VLEN 256, DLEN 128): one e8m1 register holds
// the 32 rows of a packed block.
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
#define RB 32
#define MAX_PACKED 512

typedef struct {
    const int8_t *orig_q;
    const int8_t *q;
    const float *s;
    int d, n, nb, ng;
} Packed;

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
                    qd[k * RB + r] = row < d ? w.q[(size_t)row * n + g * gs + k] : 0;
            }
        }
    packed[n_packed++] = (Packed){ w.q, q, s, d, n, nb, ng };
}

static const Packed *find_packed(const int8_t *q) {
    for (int i = 0; i < n_packed; i++) if (packed[i].orig_q == q) return &packed[i];
    return 0;
}

// Reference fallback (weak symbol in kernels_ref.c is overridden by this file,
// so keep a private copy of the scalar loop for unpacked weights / odd ranges).
static void matmul_scalar(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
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
void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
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
                    vint16m2_t pr = __riscv_vwmul_vx_i16m2(w0, xg[k], vl);
                    pr = __riscv_vwmacc_vx_i16m2(pr, xg[k + 1], w1, vl);
                    ai = __riscv_vwadd_wv_i32m4(ai, pr, vl);
                }
                vfloat32m4_t f = __riscv_vfcvt_f_x_v_f32m4(ai, vl);
                vfloat32m4_t s = __riscv_vle32_v_f32m4(p->s + ((size_t)rb * ng + g) * RB, vl);
                s = __riscv_vfmul_vf_f32m4(s, xs[g], vl);
                acc = __riscv_vfmacc_vv_f32m4(acc, f, s, vl);
            }
            __riscv_vse32_v_f32m4(out + (long)b * ldo + rb * RB, acc, vl);
        }
    }
}
