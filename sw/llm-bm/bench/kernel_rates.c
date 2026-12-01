// M3 gate 4 (plans/M3.md): kernel rates on the Iris study SoC, for M1's
// iris_measured.yaml. Bare metal, hart 0 (plus hart 1 for the two-hart split).
// Prints one "RATE <name> <work> <cycles> <metric>" line per measurement.
//
// Shapes are stories15M-like: matmul 256 x 288 (packed weights 72 KiB, which
// fits a 128 KiB Shuttle TCM), attention 6 heads x 48 at 128 positions.
// "tcm" = packed weights in hart 0's TCM (compute rate, no memory stalls),
// "dram" = packed weights in cached DRAM.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>
#include "kernels.h"
#include "kernels_pack.h"
#include "par.h"

void plat_exit(int c) { exit(c); }

#define TCM0 0x70000000UL
#define D 256
#define N 288
#define GS 32
#define MAXB 16

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static int8_t wq[D * N];
static float ws[D * (N / GS)];
static int8_t xq[MAXB * N];
static float xs[MAXB * (N / GS)];
static float out[MAXB * D];
static float xf[MAXB * 768], yf[MAXB * 768];
static uint8_t dram_pack[96 * 1024] __attribute__((aligned(64)));

static uint32_t lcg = 12345;
static int rnd(int m) { lcg = lcg * 1103515245u + 12345u; return (int)((lcg >> 8) % (uint32_t)m); }

#define TIME(reps, stmt) ({ stmt; uint64_t _t0 = rdcycle(); for (int _r = 0; _r < (reps); _r++) { stmt; } (rdcycle() - _t0) / (reps); })

int main(void) {
    for (int i = 0; i < D * N; i++) wq[i] = (int8_t)(rnd(255) - 127);
    for (int i = 0; i < D * (N / GS); i++) ws[i] = 0.001f * (1 + rnd(100));
    for (int i = 0; i < MAXB * N; i++) xq[i] = (int8_t)(rnd(255) - 127);
    for (int i = 0; i < MAXB * (N / GS); i++) xs[i] = 0.01f * (1 + rnd(100));
    for (int i = 0; i < MAXB * 768; i++) { xf[i] = (rnd(2000) - 1000) / 250.0f; yf[i] = (rnd(2000) - 1000) / 500.0f; }

    size_t pb = kernels_pack_bytes(D, N, GS);
    printf("kernel_rates: matmul %dx%d, packed %lu bytes", D, N, (unsigned long)pb);
#ifdef VME_PROFILE
    printf(" [VME_PROFILE=%d: results wrong, timing only]", VME_PROFILE);
#endif
#ifdef GEMV_PROFILE
    printf(" [GEMV_PROFILE: results wrong, timing only]");
#endif
    printf("\n");
    QBuf x = { xq, xs };

    // Two packed copies: one in the TCM, one in DRAM. The registry is keyed by
    // the original q pointer, so the DRAM copy is packed from wq + 1 (its values
    // are shifted by one byte, which doesn't matter for timing).
    QView w_tcm = { wq, ws }, w_dram = { wq + 1, ws };
    kernels_pack(w_tcm, D, N, GS, (void *)TCM0);
    kernels_pack(w_dram, D, N, GS, dram_pack);

    const int Bs[] = { 1, 2, 4, 8, 16 };
    for (int where = 0; where < 2; where++) {
        QView w = where ? w_dram : w_tcm;
        for (unsigned i = 0; i < sizeof Bs / sizeof Bs[0]; i++) {
            int B = Bs[i];
            uint64_t c = TIME(3, k_matmul_q8(out, D, x, w, N, 0, D, B, GS));
            uint64_t macs = (uint64_t)D * N * B;
            printf("RATE matmul_%s_B%d %lu %lu %lu.%02lu MAC/cycle\n", where ? "dram" : "tcm", B,
                   (unsigned long)macs, (unsigned long)c, (unsigned long)(macs / c), (unsigned long)(100 * macs / c % 100));
        }
    }
    // RVV GEMV directly (k_matmul_q8 uses VME for every B >= VME_MIN_B)
    {
        uint64_t c = TIME(3, k_matmul_q8_rvv(out, D, x, w_tcm, N, 0, D, 1, GS));
        uint64_t macs = (uint64_t)D * N;
        printf("RATE gemv_rvv_tcm_B1 %lu %lu %lu.%02lu MAC/cycle\n", (unsigned long)macs, (unsigned long)c,
               (unsigned long)(macs / c), (unsigned long)(100 * macs / c % 100));
    }
#ifdef LLM_PAR
    // two-hart split (hart 1 takes the second half of the rows)
    for (int B = 1; B <= 4; B *= 4) {
        uint64_t c1 = TIME(3, k_matmul_q8(out, D, x, w_tcm, N, 0, D, B, GS));
        uint64_t c2 = TIME(3, par_matmul(out, D, x, w_tcm, N, 0, D, B, GS));
        printf("RATE par2_matmul_tcm_B%d %lu %lu speedup %lu.%02lu (1 hart %lu cycles)\n", B,
               (unsigned long)D * N * B, (unsigned long)c2, (unsigned long)(c1 / c2), (unsigned long)(100 * c1 / c2 % 100), (unsigned long)c1);
    }
    // fork-join overhead: a split of a 64-row matmul with n = 32 (almost no work)
    {
        uint64_t c1 = TIME(10, k_matmul_q8(out, D, x, w_tcm, 32, 0, 64, 1, GS));
        uint64_t c2 = TIME(10, par_matmul(out, D, x, w_tcm, 32, 0, 64, 1, GS));
        printf("RATE par2_overhead_small 0 %lu (1 hart %lu)\n", (unsigned long)c2, (unsigned long)c1);
    }
#endif
    // per-op overhead: tiny calls where fixed costs dominate
    printf("RATE ovh_matmul_32x32_B1 1024 %lu cycles\n", (unsigned long)TIME(10, k_matmul_q8(out, D, x, w_tcm, 32, 0, 32, 1, GS)));
    printf("RATE ovh_gemv_rvv_32x32_B1 1024 %lu cycles\n", (unsigned long)TIME(10, k_matmul_q8_rvv(out, D, x, w_tcm, 32, 0, 32, 1, GS)));
    printf("RATE ovh_matmul_32x32_B4 4096 %lu cycles\n", (unsigned long)TIME(10, k_matmul_q8(out, D, x, w_tcm, 32, 0, 32, 4, GS)));
    printf("RATE ovh_quantize_n32_B1 32 %lu cycles\n", (unsigned long)TIME(10, k_quantize_q8(x, xf, 768, 32, 1, GS)));
    printf("RATE ovh_rmsnorm_n32_B1 32 %lu cycles\n", (unsigned long)TIME(10, k_rmsnorm(yf, xf, xf + 400, 768, 32, 1)));
    printf("RATE ovh_residual_n8_B1 8 %lu cycles\n", (unsigned long)TIME(10, k_residual_add(xf, yf, 768, 8, 1)));
    // vector exp (K3): cycles per element over 768 elements (exp only, no SiLU)
    {
        uint64_t c = TIME(5, k_vexp(yf, xf, 768));
        printf("RATE vexp_n768 768 %lu cycles (%lu.%02lu per element)\n", (unsigned long)c,
               (unsigned long)(c / 768), (unsigned long)(100 * c / 768 % 100));
    }
    // elementwise kernels
    QBuf q2 = { xq, xs };
    printf("RATE quantize_n288_B1 288 %lu cycles\n", (unsigned long)TIME(5, k_quantize_q8(q2, xf, 768, 288, 1, GS)));
    printf("RATE quantize_n768_B1 768 %lu cycles\n", (unsigned long)TIME(5, k_quantize_q8(q2, xf, 768, 768, 1, GS)));
    printf("RATE rmsnorm_n288_B1 288 %lu cycles\n", (unsigned long)TIME(5, k_rmsnorm(yf, xf, xf + 400, 768, 288, 1)));
    printf("RATE swiglu_n768_B1 768 %lu cycles\n", (unsigned long)TIME(5, k_swiglu(xf, yf, 768, 768, 1)));
    printf("RATE residual_n288_B1 288 %lu cycles\n", (unsigned long)TIME(5, k_residual_add(xf, yf, 768, 288, 1)));
    printf("RATE argmax_n8192 8192 %lu cycles\n", (unsigned long)TIME(2, k_argmax(xf, 8192 < MAXB * 768 ? 8192 : MAXB * 768)));
    // attention: 6 heads x 48, kv_dim 288, at pos 127 (128 timesteps)
    {
        static float kc[128 * 288], vc[128 * 288], q[288], att[6 * 128], xb[288];
        for (int i = 0; i < 128 * 288; i++) { kc[i] = (rnd(2000) - 1000) / 1000.0f; vc[i] = (rnd(2000) - 1000) / 1000.0f; }
        for (int i = 0; i < 288; i++) q[i] = (rnd(2000) - 1000) / 1000.0f;
        uint64_t c = TIME(2, k_attention(xb, 288, q, 288, kc, vc, 128, att, 127, 6, 1, 48, 288, 0, 6, 1));
        printf("RATE attention_h6x48_T128 %d %lu cycles (%lu per head-timestep)\n", 6 * 128, (unsigned long)c, (unsigned long)(c / (6 * 128)));
    }
    printf("kernel_rates: done\n");
    return 0;
}
