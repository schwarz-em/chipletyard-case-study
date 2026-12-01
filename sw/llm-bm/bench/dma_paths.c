// Where is the ~5.3 B/cycle copy cap? (plans/M2.md, DMA engine comparison)
// The mempress memcopy engine on hart 2 copies 16 KiB along paths that do and
// don't involve a Shuttle TCM, and do and don't cross the NoC far:
//   spad->tcm0, spad->tcm1, tcm0->spad, spad->dram, dram->spad, dram->tcm0, spad->spad, dram->dram
// (dram = through the L2-bypass alias). Hart 0 fills sources and checks
// destinations. Needs IrisStudyMempressRTLConfig.
//   PATH <name> <bytes> <cycles> <B/cycle x100> PASS|FAIL
// -DN=<bytes> sets the copy size (<= 64 KiB with the TCM paths); -DDRAM_ONLY runs only
// dram<->spad, for long streams (SPAD_B = SPAD_A + 2 MiB bounds N at 2 MiB).
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <riscv_vector.h>

#define BYPASS_BASE  0x200000000UL
#define DRAM_A       (0x88000000UL + BYPASS_BASE)
#define DRAM_B       (0x88800000UL + BYPASS_BASE)      // 8 MiB above DRAM_A (room for long streams)
#include "../include/iris_map.h"
#define SPAD_A       IRIS_SPAD_BASE                // 0x5_8000_0000 (D1); 0x4000_0000 with MAP=n8
#define SPAD_B       (IRIS_SPAD_BASE + 0x200000UL)     // +2 MiB: inside the 4 MiB FireSim scratchpad too
#define TCM0         0x70000000UL
#define TCM1         0x70020000UL
#define MAILBOX      0x89000000UL
#ifndef N
#define N            (16 * 1024)       // -DN=... (<= 64 KiB: TCM0 holds 128 KiB)
#endif
#ifndef DMA_HART
#define DMA_HART 1          // the Rocket tile: 1 in the study config, 2 in two-Shuttle Iris
#endif

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void)  { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define FENCE() __asm__ volatile("fence" ::: "memory")

static uint64_t mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    FENCE();
    return cyc;
}

typedef struct { volatile uint64_t cmd, src, dst, n, cycles, done; } mailbox_t;
#define MB ((mailbox_t *)MAILBOX)

void __main(void) {
    if (hartid() != DMA_HART) for (;;) __asm__ volatile("wfi");
    uint64_t seen = 0;
    for (;;) {
        uint64_t c = MB->cmd;
        if (c == 9) break;
        if (c == 1 && MB->done == seen) {
            FENCE();
            uint64_t t0 = rdcycle();
            mempress_copy(MB->dst, MB->src, MB->n);
            MB->cycles = rdcycle() - t0;
            MB->cmd = 0;
            FENCE();
            MB->done = ++seen;
        }
    }
    for (;;) __asm__ volatile("wfi");
}

static inline uint64_t pat(uint64_t seed, uint64_t w) { return (w * 0x9E3779B97F4A7C15ULL) ^ seed; }
static void vfill(uint64_t addr, uint64_t seed, size_t n) {
    uint64_t *p = (uint64_t *)addr;
    for (size_t w = 0, words = n / 8; w < words;) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        vuint64m8_t v = __riscv_vadd_vx_u64m8(__riscv_vid_v_u64m8(vl), w, vl);
        v = __riscv_vxor_vx_u64m8(__riscv_vmul_vx_u64m8(v, 0x9E3779B97F4A7C15ULL, vl), seed, vl);
        __riscv_vse64_v_u64m8(p + w, v, vl);
        w += vl;
    }
    FENCE();
}
static void vzero(uint64_t addr, size_t n) {
    uint64_t *p = (uint64_t *)addr;
    for (size_t w = 0, words = n / 8; w < words;) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        __riscv_vse64_v_u64m8(p + w, __riscv_vmv_v_x_u64m8(0, vl), vl);
        w += vl;
    }
    FENCE();
}
static int verify(uint64_t addr, uint64_t seed, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)addr;
    size_t bad = 0;
    for (size_t w = 0; w < n / 8; w++) if (p[w] != pat(seed, w)) bad++;
    return bad != 0;
}

static int run(const char *name, uint64_t src, uint64_t seed, uint64_t dst) {
    vfill(src, seed, N);
    vzero(dst, N);
    uint64_t want = MB->done + 1;
    MB->src = src; MB->dst = dst; MB->n = N;
    FENCE();
    MB->cmd = 1;
    while (MB->done != want) ;
    FENCE();
    int bad = verify(dst, seed, N);
    printf("PATH %s %d %lu %lu %s\n", name, N, (unsigned long)MB->cycles,
           (unsigned long)((100UL * N) / MB->cycles), bad ? "FAIL" : "PASS");
    return bad;
}

int main(void) {
    int f = 0;
    MB->cmd = 0; MB->done = 0;
    FENCE();
#ifdef DRAM_ONLY       // long streams (N > 64 KiB): skip the TCM paths
    f += run("dram->spad", DRAM_A, 5, SPAD_B);
    f += run("spad->dram", SPAD_A, 4, DRAM_B);
#else
    f += run("spad->tcm0", SPAD_A, 1, TCM0);
#ifdef HAVE_TCM1
    f += run("spad->tcm1", SPAD_A, 2, TCM1);
#endif
    f += run("tcm0->spad", TCM0, 3, SPAD_B);
    f += run("spad->dram", SPAD_A, 4, DRAM_B);
    f += run("dram->spad", DRAM_A, 5, SPAD_B);
    f += run("dram->tcm0", DRAM_A, 8, TCM0);     // the M4 weight stream (HBM in FireSim)
    f += run("spad->spad", SPAD_A, 6, SPAD_B);
    f += run("dram->dram", DRAM_A, 7, DRAM_B);
#endif
    MB->cmd = 9;
    FENCE();
    printf("dma_paths: %s (%d failures)\n", f ? "FAIL" : "PASS", f);
    return f;
}
