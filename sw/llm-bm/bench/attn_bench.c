// Lean attention timing for M4 S0 (RTL iteration loop). Variants of the score
// loop, with K/V in cached DRAM as in forward():
//   red    : M3 kernel (one vfredusum per timestep, lanes = head dims)
//   strd   : lanes = timesteps, K column d by strided load (stride kv_dim*4)
//   kt     : lanes = timesteps, K cache transposed per head ([kvh][d][S])
// and the parts: scores only, softmax only, weighted sum only.
// Prints "ATTN <variant> T<T> <cycles> <cycles per head-timestep>". Timing only.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <riscv_vector.h>
#include "kernels.h"
#include "kernels_pack.h"

void plat_exit(int c) { exit(c); }

#define NH 6
#define HS 48
#define KVD (NH * HS)
#define SS 256

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static float kc[SS * KVD], vc[SS * KVD], kt[KVD * SS], q[KVD], att[NH * SS], xb[KVD];

// scores for one head, lanes = timesteps, strided K column loads
static void scores_strided(float *a, const float *qh, const float *kch, int T, float sc) {
    for (int t0 = 0; t0 < T;) {
        size_t vl = __riscv_vsetvl_e32m8(T - t0);
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        const float *k = kch + (long)t0 * KVD;
        for (int d = 0; d < HS; d++)
            acc = __riscv_vfmacc_vf_f32m8(acc, qh[d], __riscv_vlse32_v_f32m8(k + d, KVD * 4, vl), vl);
        __riscv_vse32_v_f32m8(a + t0, __riscv_vfmul_vf_f32m8(acc, sc, vl), vl);
        t0 += vl;
    }
}
// scores for one head, lanes = timesteps, transposed K ([d][SS])
static void scores_kt(float *a, const float *qh, const float *kth, int T, float sc) {
    for (int t0 = 0; t0 < T;) {
        size_t vl = __riscv_vsetvl_e32m8(T - t0);
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int d = 0; d < HS; d++)
            acc = __riscv_vfmacc_vf_f32m8(acc, qh[d], __riscv_vle32_v_f32m8(kth + (long)d * SS + t0, vl), vl);
        __riscv_vse32_v_f32m8(a + t0, __riscv_vfmul_vf_f32m8(acc, sc, vl), vl);
        t0 += vl;
    }
}
static void scores_red(float *a, const float *qh, const float *kch, int T, float sc) {
    size_t vh = __riscv_vsetvl_e32m8(HS);
    vfloat32m8_t qv = __riscv_vle32_v_f32m8(qh, vh);
    for (int t = 0; t < T; t++) {
        vfloat32m8_t kv = __riscv_vle32_v_f32m8(kch + (long)t * KVD, vh);
        vfloat32m1_t s = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(qv, kv, vh),
                                                         __riscv_vfmv_s_f_f32m1(0.0f, 1), vh);
        a[t] = __riscv_vfmv_f_s_f32m1_f32(s) * sc;
    }
}
// weighted sum, lanes = head dims (M3)
static void wsum(float *o, const float *a, const float *vch, int T, float inv) {
    size_t vh = __riscv_vsetvl_e32m8(HS);
    vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vh);
    for (int t = 0; t < T; t++)
        acc = __riscv_vfmacc_vf_f32m8(acc, a[t] * inv, __riscv_vle32_v_f32m8(vch + (long)t * KVD, vh), vh);
    __riscv_vse32_v_f32m8(o, acc, vh);
}
// weighted sum, m4 strips of head dims (32 lanes at VLEN 256), two timesteps
// per iteration into two accumulators
static void wsum2(float *o, const float *a, const float *vch, int T, float inv) {
    for (int d0 = 0; d0 < HS;) {
        size_t vl = __riscv_vsetvl_e32m4(HS - d0);
        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), acc1 = acc0;
        int t = 0;
        for (; t + 1 < T; t += 2) {
            acc0 = __riscv_vfmacc_vf_f32m4(acc0, a[t] * inv, __riscv_vle32_v_f32m4(vch + (long)t * KVD + d0, vl), vl);
            acc1 = __riscv_vfmacc_vf_f32m4(acc1, a[t + 1] * inv, __riscv_vle32_v_f32m4(vch + (long)(t + 1) * KVD + d0, vl), vl);
        }
        if (t < T) acc0 = __riscv_vfmacc_vf_f32m4(acc0, a[t] * inv, __riscv_vle32_v_f32m4(vch + (long)t * KVD + d0, vl), vl);
        __riscv_vse32_v_f32m4(o + d0, __riscv_vfadd_vv_f32m4(acc0, acc1, vl), vl);
        d0 += vl;
    }
}

static inline vfloat32m8_t vexp8(vfloat32m8_t x, size_t vl) {   // copy of kernels_rvv.c vexp_f32m8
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
// softmax as in the M3 kernel: one reduction per strip, for max and for sum
static float sm_strip(float *att, int T) {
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
        vfloat32m8_t e = vexp8(__riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(att + t, vl), m, vl), vl);
        __riscv_vse32_v_f32m8(att + t, e, vl);
        sum = __riscv_vfredusum_vs_f32m8_f32m1(e, sum, vl);
        t += vl;
    }
    return 1.0f / __riscv_vfmv_f_s_f32m1_f32(sum);
}
// softmax with elementwise max/sum across strips (tail-undisturbed), one reduction each
static float sm_one(float *att, int T) {
    size_t vl0 = __riscv_vsetvl_e32m8(T);
    vfloat32m8_t vm = __riscv_vle32_v_f32m8(att, vl0);
    for (int t = vl0; t < T;) {
        size_t vl = __riscv_vsetvl_e32m8(T - t);
        vm = __riscv_vfmax_vv_f32m8_tu(vm, vm, __riscv_vle32_v_f32m8(att + t, vl), vl);
        t += vl;
    }
    const float m = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(vm, __riscv_vfmv_s_f_f32m1(att[0], 1), vl0));
    vfloat32m8_t vs = __riscv_vfmv_v_f_f32m8(0.0f, vl0);
    for (int t = 0; t < T;) {
        size_t vl = __riscv_vsetvl_e32m8(T - t);
        vfloat32m8_t e = vexp8(__riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(att + t, vl), m, vl), vl);
        __riscv_vse32_v_f32m8(att + t, e, vl);
        vs = __riscv_vfadd_vv_f32m8_tu(vs, vs, e, vl);
        t += vl;
    }
    return 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl0));
}
static volatile float sink;
static uint64_t run_sm(int which, int T) {
    uint64_t t0 = rdcycle();
    for (int h = 0; h < NH; h++) sink = which ? sm_one(att + h * SS, T) : sm_strip(att + h * SS, T);
    return rdcycle() - t0;
}

typedef void (*score_fn)(float *, const float *, const float *, int, float);

static uint64_t run_scores(score_fn f, int T, int trans) {
    uint64_t t0 = rdcycle();
    for (int h = 0; h < NH; h++)
        f(att + h * SS, q + h * HS, trans ? kt + (long)h * HS * SS : kc + h * HS, T, 0.1f);
    return rdcycle() - t0;
}
static uint64_t run_wsum(int which, int T) {
    uint64_t t0 = rdcycle();
    for (int h = 0; h < NH; h++) {
        if (which) wsum2(xb + h * HS, att + h * SS, vc + h * HS, T, 0.5f);
        else wsum(xb + h * HS, att + h * SS, vc + h * HS, T, 0.5f);
    }
    return rdcycle() - t0;
}

static void pr(const char *v, int T, uint64_t c) {
    printf("ATTN %s T%d %lu %lu.%02lu\n", v, T, (unsigned long)c, (unsigned long)(c / (NH * T)),
           (unsigned long)(100 * c / (NH * T) % 100));
}

int main(void) {
    for (int i = 0; i < SS * KVD; i++) { kc[i] = (float)((i * 37) % 2001 - 1000) / 1000.0f; vc[i] = (float)((i * 53) % 2001 - 1000) / 1000.0f; }
    for (int t = 0; t < SS; t++) for (int c = 0; c < KVD; c++) kt[(long)c * SS + t] = kc[(long)t * KVD + c];
    for (int i = 0; i < KVD; i++) q[i] = (float)((i * 11) % 201 - 100) / 100.0f;
    const int Ts[] = { 128, 256 };
    for (int i = 0; i < 2; i++) {
        int T = Ts[i];
        k_attention(xb, KVD, q, KVD, kc, vc, SS, att, T - 1, NH, 1, HS, KVD, 0, NH, 1);    // warm
        uint64_t t0 = rdcycle();
        k_attention(xb, KVD, q, KVD, kc, vc, SS, att, T - 1, NH, 1, HS, KVD, 0, NH, 1);
        pr("k_attention", T, rdcycle() - t0);
#ifndef ATB_SHORT
        run_scores(scores_red, T, 0); pr("sc_red", T, run_scores(scores_red, T, 0));
        run_scores(scores_strided, T, 0); pr("sc_strd", T, run_scores(scores_strided, T, 0));
#endif
        run_scores(scores_kt, T, 1); pr("sc_kt", T, run_scores(scores_kt, T, 1));
        run_wsum(0, T); pr("ws_m8", T, run_wsum(0, T));
#ifndef ATB_SHORT
        run_wsum(1, T); pr("ws_m4x2", T, run_wsum(1, T));
#endif
        run_scores(scores_kt, T, 1);
        run_sm(0, T); run_scores(scores_kt, T, 1); pr("sm_strip", T, run_sm(0, T));
        run_scores(scores_kt, T, 1);
        run_sm(1, T); run_scores(scores_kt, T, 1); pr("sm_one", T, run_sm(1, T));
    }
    printf("attn_bench: done\n");
    return 0;
}
