// Shuttle D$ uncached-response starvation micro-tests (hart-0 wedge hunt,
// results/m6/probe2-f2). Hypothesis: an FP memory op held in EX on an FP
// hazard re-sends its D$ request every cycle (Core.scala:596 is not gated by
// ex_stall); the D$ accepts an uncached response only after an idle request
// cycle (DCache.scala:514). So "flw fa5 <- uncached; fsw fa5" deadlocks: the
// fsw waits in EX for fa5, and floods, so fa5's data is never accepted.
// One pattern per binary (-DTEST=<n>):
//   11 flw  <- TCM (0x7001ffc0), fsw -> DRAM   predicted hang
//   12 lw   <- TCM,              sw  -> DRAM   predicted pass (int hazard waits in rrd)
//   13 flw  <- spad (0x580000000), fsw -> DRAM predicted hang
//   14 lw   <- spad,             sw  -> DRAM   predicted pass
//   15 flw  <- DRAM (cached),    fsw -> DRAM   predicted pass (control)
//   16 flw  <- TCM, fadd.s, fsw -> DRAM        open question (fadd isn't a memory op)
// Each runs N iterations. Prints FSD <test> begin / end <cycles> <checksum bits>.
#include <stdio.h>
#include <stdint.h>

#ifndef TEST
#error "-DTEST=<n>"
#endif
#ifndef N
#define N 100000
#endif

static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static volatile float dram_src[16] __attribute__((aligned(64)));
static volatile float dram_dst[16] __attribute__((aligned(64)));

int main(void) {
#if TEST == 11 || TEST == 12 || TEST == 16
    volatile float *src = (volatile float *)0x7001ffc0UL;
#elif TEST == 13 || TEST == 14
    volatile float *src = (volatile float *)0x580000000UL;
#else
    volatile float *src = dram_src;
#endif
    *src = 1.5f;
    dram_src[0] = 1.5f;
    __asm__ volatile("fence" ::: "memory");
    printf("FSD %d begin src %lx\n", TEST, (unsigned long)(uintptr_t)src);
    const uint64_t t0 = cyc();
    for (int i = 0; i < N; i++) {
#if TEST == 11 || TEST == 13 || TEST == 15
        __asm__ volatile("flw ft0, 0(%0)\n fsw ft0, 0(%1)" :: "r"(src), "r"(dram_dst) : "ft0", "memory");
#elif TEST == 12 || TEST == 14
        __asm__ volatile("lw t0, 0(%0)\n sw t0, 0(%1)" :: "r"(src), "r"(dram_dst) : "t0", "memory");
#elif TEST == 16
        __asm__ volatile("flw ft0, 0(%0)\n fadd.s ft1, ft0, ft0\n fsw ft1, 0(%1)" :: "r"(src), "r"(dram_dst) : "ft0", "ft1", "memory");
#endif
    }
    const uint64_t dt = cyc() - t0;
    union { float f; uint32_t u; } c = { dram_dst[0] };
    printf("FSD %d end %lu %08x\n", TEST, (unsigned long)dt, c.u);
    return 0;
}
