// Lean matmul timing for the M3 matmul speedup (RTL iteration loop): minimal
// setup (kernel_rates' setup dominates its RTL wall time). Packed weights live
// in hart 0's TCM; activations in cached DRAM.
// Prints "MM <variant> B<b> <cycles> <MAC/cycle>". Timing only, no checks
// (correctness: test/test_kernels.c on Spike).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"
#include "kernels_pack.h"

void plat_exit(int c) { exit(c); }

#define TCM0 0x70000000UL
#ifndef MM_D
#define MM_D 128
#endif
#ifndef MM_N
#define MM_N 288
#endif
#define GS 32
#define MAXB 16

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static int8_t wq[MM_D * MM_N];
static float ws[MM_D * (MM_N / GS)];
static int8_t xq[MAXB * MM_N];
static float xs[MAXB * (MM_N / GS)];
static float out[MAXB * MM_D];

#ifndef VARIANT
#define VARIANT "vme"
#endif

int main(void) {
    for (int i = 0; i < MM_D * MM_N; i++) wq[i] = (int8_t)(i * 37 + (i >> 7));
    for (int i = 0; i < MM_D * (MM_N / GS); i++) ws[i] = 1e-3f;
    for (int i = 0; i < MAXB * MM_N; i++) xq[i] = (int8_t)(i * 11 + 5);
    for (int i = 0; i < MAXB * (MM_N / GS); i++) xs[i] = 1e-2f;
    QView w = { wq, ws };
    size_t pb = kernels_pack_bytes(MM_D, MM_N, GS);
    static uint8_t dram_pack[MM_D * MM_N * 5 / 4 + 4096] __attribute__((aligned(64)));
    // TCM when it fits (128 KiB), else cached DRAM
    kernels_pack(w, MM_D, MM_N, GS, pb <= 128 * 1024 ? (void *)TCM0 : (void *)dram_pack);
    printf("mm_bench %s: %dx%d, packed %lu B in %s\n", VARIANT, MM_D, MM_N, (unsigned long)pb, pb <= 128 * 1024 ? "TCM" : "DRAM");
    QBuf x = { xq, xs };
    const int Bs[] = { 1, 2, 4, 16 };
    for (unsigned i = 0; i < sizeof Bs / sizeof Bs[0]; i++) {
        int B = Bs[i];
        k_matmul_q8(out, MM_D, x, w, MM_N, 0, MM_D, B, GS);      // warm
        uint64_t t0 = rdcycle();
        k_matmul_q8(out, MM_D, x, w, MM_N, 0, MM_D, B, GS);
        uint64_t c = rdcycle() - t0, macs = (uint64_t)MM_D * MM_N * B;
        printf("MM %s B%d %lu %lu.%02lu\n", VARIANT, B, (unsigned long)c, (unsigned long)(macs / c), (unsigned long)(100 * macs / c % 100));
    }
    {
        k_matmul_q8_rvv(out, MM_D, x, w, MM_N, 0, MM_D, 1, GS);
        uint64_t t0 = rdcycle();
        k_matmul_q8_rvv(out, MM_D, x, w, MM_N, 0, MM_D, 1, GS);
        uint64_t c = rdcycle() - t0, macs = (uint64_t)MM_D * MM_N;
        printf("MM gemv_rvv B1 %lu %lu.%02lu\n", (unsigned long)c, (unsigned long)(macs / c), (unsigned long)(100 * macs / c % 100));
    }
    printf("mm_bench: done\n");
    return 0;
}
