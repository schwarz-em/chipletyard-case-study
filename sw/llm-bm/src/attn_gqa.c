// GQA-shared paged decode attention (see include/attn_gqa.h, plans/LBA.md Phase 0).
//
// Per block, for the group's nh q heads:
//   scores: lanes = timesteps (e32m4, 32 per op); each K^T row load serves 4 heads.
//   online softmax: block max, rescale of the running state, exp, sum.
//   PV: lanes = head dims (e32m4, two halves of 32); each V row load serves 4 heads.
// Saturn here has DLEN 128 (4 fp32 FMA/cycle). The 128 FMAs per (head, timestep) put the
// floor at 32 cycles per head-timestep.
#include <math.h>
#include <riscv_vector.h>
#include "attn_gqa.h"

_Static_assert(AG_MAXH % 4 == 0, "heads are processed 4 at a time");
_Static_assert(AG_BLK == 64 && AG_HS == 64, "kernel is written for 64 x 64 blocks");

// fp32 vector exp, same polynomial and clamp as kernels_rvv.c (K3).
static inline vfloat32m8_t ag_vexp(vfloat32m8_t x, size_t vl) {
    x = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(x, -87.0f, vl), 88.0f, vl);
    vint32m8_t n = __riscv_vfcvt_x_f_v_i32m8(__riscv_vfmul_vf_f32m8(x, 1.44269504088896341f, vl), vl);
    vfloat32m8_t nf = __riscv_vfcvt_f_x_v_f32m8(n, vl);
    vfloat32m8_t r = __riscv_vfnmsac_vf_f32m8(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m8(r, -2.12194440e-4f, nf, vl);
    vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(5.0000001201e-1f, vl), vl);
    vfloat32m8_t r2 = __riscv_vfmul_vv_f32m8(r, r, vl);
    vfloat32m8_t y = __riscv_vfmacc_vv_f32m8(__riscv_vfadd_vf_f32m8(r, 1.0f, vl), p, r2, vl);
    vint32m8_t e = __riscv_vsll_vx_i32m8(__riscv_vadd_vx_i32m8(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m8(y, __riscv_vreinterpret_v_i32m8_f32m8(e), vl);
}

static inline float ag_first(vfloat32m1_t v) { return __riscv_vfmv_f_s_f32m1_f32(v); }

void ag_init(ag_state_t *s, int nh) {
    for (int h = 0; h < nh; h++) {
        s->m[h] = -INFINITY;
        s->l[h] = 0.0f;
        for (int d = 0; d < AG_HS; d++) s->o[h * AG_HS + d] = 0.0f;
    }
}

void ag_block(ag_state_t *s, const float *q, const float *blk, int nt, int nh) {
    float sc[AG_MAXH * AG_BLK] __attribute__((aligned(64)));   // scores, then p
    float scale[AG_MAXH];
    const float *kt = blk;                         // [AG_HS][AG_BLK]
    const float *vv = blk + AG_HS * AG_BLK;        // [AG_BLK][AG_HS]

    // scores: 4 heads x 32 timesteps per pass; one K^T row load per d feeds 4 FMAs
    for (int h = 0; h < nh; h += 4) {
        const float *q0 = q + (h + 0) * AG_HS, *q1 = q + (h + 1) * AG_HS;
        const float *q2 = q + (h + 2) * AG_HS, *q3 = q + (h + 3) * AG_HS;
        for (int t0 = 0; t0 < nt; t0 += 32) {
            const size_t vl = __riscv_vsetvl_e32m4(nt - t0 < 32 ? nt - t0 : 32);
            vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), a1 = a0, a2 = a0, a3 = a0;
            for (int d = 0; d < AG_HS; d++) {
                const vfloat32m4_t k = __riscv_vle32_v_f32m4(kt + d * AG_BLK + t0, vl);
                a0 = __riscv_vfmacc_vf_f32m4(a0, q0[d], k, vl);
                a1 = __riscv_vfmacc_vf_f32m4(a1, q1[d], k, vl);
                a2 = __riscv_vfmacc_vf_f32m4(a2, q2[d], k, vl);
                a3 = __riscv_vfmacc_vf_f32m4(a3, q3[d], k, vl);
            }
            __riscv_vse32_v_f32m4(sc + (h + 0) * AG_BLK + t0, a0, vl);
            __riscv_vse32_v_f32m4(sc + (h + 1) * AG_BLK + t0, a1, vl);
            __riscv_vse32_v_f32m4(sc + (h + 2) * AG_BLK + t0, a2, vl);
            __riscv_vse32_v_f32m4(sc + (h + 3) * AG_BLK + t0, a3, vl);
        }
    }

    // online softmax per head: new max, rescale factor, p = exp(s - m), sum
    {
        const size_t vl = __riscv_vsetvl_e32m8(nt);
        for (int h = 0; h < nh; h++) {
            float *row = sc + h * AG_BLK;
            vfloat32m8_t x = __riscv_vle32_v_f32m8(row, vl);
            const float bm = ag_first(__riscv_vfredmax_vs_f32m8_f32m1(x, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vl));
            const float mn = bm > s->m[h] ? bm : s->m[h];
            scale[h] = expf(s->m[h] - mn);         // 0 on the first block (m = -inf)
            vfloat32m8_t p = ag_vexp(__riscv_vfsub_vf_f32m8(x, mn, vl), vl);
            __riscv_vse32_v_f32m8(row, p, vl);
            const float bs = ag_first(__riscv_vfredusum_vs_f32m8_f32m1(p, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
            s->l[h] = s->l[h] * scale[h] + bs;
            s->m[h] = mn;
        }
    }
    __asm__ volatile("fence rw, rw" ::: "memory");   // scalar reads of p below

    // PV: 4 heads x 32 dims per pass; one V row load per t feeds 4 FMAs
    const size_t vh = __riscv_vsetvl_e32m4(32);
    for (int h = 0; h < nh; h += 4) {
        const float *p0 = sc + (h + 0) * AG_BLK, *p1 = sc + (h + 1) * AG_BLK;
        const float *p2 = sc + (h + 2) * AG_BLK, *p3 = sc + (h + 3) * AG_BLK;
        for (int d0 = 0; d0 < AG_HS; d0 += 32) {
            float *o0 = s->o + (h + 0) * AG_HS + d0, *o1 = s->o + (h + 1) * AG_HS + d0;
            float *o2 = s->o + (h + 2) * AG_HS + d0, *o3 = s->o + (h + 3) * AG_HS + d0;
            vfloat32m4_t a0 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o0, vh), scale[h + 0], vh);
            vfloat32m4_t a1 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o1, vh), scale[h + 1], vh);
            vfloat32m4_t a2 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o2, vh), scale[h + 2], vh);
            vfloat32m4_t a3 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(o3, vh), scale[h + 3], vh);
            for (int t = 0; t < nt; t++) {
                const vfloat32m4_t v = __riscv_vle32_v_f32m4(vv + t * AG_HS + d0, vh);
                a0 = __riscv_vfmacc_vf_f32m4(a0, p0[t], v, vh);
                a1 = __riscv_vfmacc_vf_f32m4(a1, p1[t], v, vh);
                a2 = __riscv_vfmacc_vf_f32m4(a2, p2[t], v, vh);
                a3 = __riscv_vfmacc_vf_f32m4(a3, p3[t], v, vh);
            }
            __riscv_vse32_v_f32m4(o0, a0, vh);
            __riscv_vse32_v_f32m4(o1, a1, vh);
            __riscv_vse32_v_f32m4(o2, a2, vh);
            __riscv_vse32_v_f32m4(o3, a3, vh);
        }
    }
    __asm__ volatile("fence rw, rw" ::: "memory");
}

void ag_merge(ag_state_t *a, const ag_state_t *b, int nh) {
    for (int h = 0; h < nh; h++) {
        const float mn = a->m[h] > b->m[h] ? a->m[h] : b->m[h];
        if (mn == -INFINITY) continue;               // both empty
        const float ea = expf(a->m[h] - mn), eb = expf(b->m[h] - mn);
        for (int d = 0; d < AG_HS; d++)
            a->o[h * AG_HS + d] = a->o[h * AG_HS + d] * ea + b->o[h * AG_HS + d] * eb;
        a->l[h] = a->l[h] * ea + b->l[h] * eb;
        a->m[h] = mn;
    }
}

void ag_finish(float *out, const ag_state_t *s, int nh) {
    for (int h = 0; h < nh; h++) {
        const float inv = 1.0f / s->l[h];
        for (int d = 0; d < AG_HS; d++) out[h * AG_HS + d] = s->o[h * AG_HS + d] * inv;
    }
}
