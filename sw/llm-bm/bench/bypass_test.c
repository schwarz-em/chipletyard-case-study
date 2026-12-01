// L2-bypass and DMA-path check for the Iris study chiplet (plans/M2.md gate 1).
// Runs on chipyard RTL sim (IrisStudyRTLConfig) and FireSim (IrisStudy*FireSimConfig).
//
// Hart 0 (Shuttle 0) runs the checks and prints. Hart DMA_HART (the Rocket tile:
// 1 in the study config, 2 in the two-Shuttle Iris configs) runs the copies when
// hart 0 asks, with mempress (default) or, with -DUSE_SATURN_DMA, a Saturn vector
// copy. Other harts park.
//
// Checks:
//   B1  write through the bypass alias, read it back through the alias
//   B2  read the same bytes through the cached address: the alias reaches the
//       same DRAM (lines never touched through the cached path, so the L2 misses)
//   B3  the bypass does not go through the L2: write Q through the alias, write P
//       through the cached address, push P out of L1 into the L2, then read
//       through the alias: it must still see Q (P sits dirty in the L2)
//   D1  hart 2 vector-copies DRAM (alias) -> Shuttle 0 TCM; hart 0 checks the TCM
//   D2  hart 2 vector-copies scratchpad -> Shuttle 0 TCM; hart 0 checks the TCM
// Also prints rough cycle counts (scalar read of the same bytes through each
// path, and each DMA copy). These are RTL-sim sanity numbers, not the gate-2
// measurements.
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <riscv_vector.h>

// Must match chipyard IrisStudy (IrisStudyConfigs.scala) and the elaborated map.
#define DRAM_BASE    0x80000000UL
#define BYPASS_BASE  0x200000000UL             // alias of DRAM: BYPASS_BASE + addr
#include "../include/iris_map.h"
#define SPAD_BASE    IRIS_SPAD_BASE         // 0x5_8000_0000 (D1); 0x4000_0000 with MAP=n8
#define TCM0_BASE    0x70000000UL              // Shuttle hart 0 TCM (base + 128 KiB * hartid)

// The L2 is 512 KiB, 4 ways, 2048 sets: addresses 128 KiB apart share a set.
// Regions sit at distinct offsets within one 128 KiB window, clear of the image
// (offsets 0-0x2780) and the hart stack tops (0xB000, 0x13000, 0x1B000), so B3's
// dirty lines are not evicted from the L2 by set conflicts.
#define TEST_BASE    (DRAM_BASE + 0x08000000UL)   // 128 MiB above the image
#define REGION_B1    (TEST_BASE + 0x4000UL)
#define REGION_B3    (TEST_BASE + 0x6000UL)
#define MAILBOX      (TEST_BASE + 0x7000UL)
#define EVICT_BUF    (TEST_BASE + 0xC000UL)       // L2 sets 0xC000-0x13FFF; same L1 sets as B3
#define TCM_DST      (TCM0_BASE + 0x10000UL)       // upper half of hart 0's TCM

#define N_BYTES      4096
#define EVICT_BYTES  (32 * 1024)                   // 4x the Shuttle L1 D$ (8 KiB), << L2

#define ALIAS(a)     ((a) + BYPASS_BASE)
#ifndef DMA_HART
#define DMA_HART 1
#endif

static inline uint64_t rdcycle(void) {
    uint64_t c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    return c;
}
static inline uint64_t hartid(void) {
    uint64_t h;
    __asm__ volatile("csrr %0, mhartid" : "=r"(h));
    return h;
}

// Mailbox, through the cached (coherent) DRAM path.
typedef struct {
    volatile uint64_t cmd;      // 0 idle, 1 copy, 2 quit
    volatile uint64_t src, dst, n;
    volatile uint64_t cycles;
    volatile uint64_t done;     // incremented by hart 2 after each command
} mailbox_t;
#define MB ((mailbox_t *)MAILBOX)

#ifdef USE_SATURN_DMA
static uint64_t vcopy(uint8_t *dst, const uint8_t *src, size_t n) {
    uint64_t t0 = rdcycle();
    for (size_t vl; n > 0; n -= vl, src += vl, dst += vl) {
        vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_u8m8(dst, __riscv_vle8_v_u8m8(src, vl), vl);
    }
    __asm__ volatile("fence" ::: "memory");
    return rdcycle() - t0;
}
#else
// mempress memcopy (RoCC custom2): see dma_compare.c
static uint64_t vcopy(uint8_t *dst, const uint8_t *src, size_t n) {
    uint64_t one = 1, len = n, cyc, t0 = rdcycle();
    __asm__ volatile("fence" ::: "memory");
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    __asm__ volatile("fence" ::: "memory");
    (void)cyc;
    return rdcycle() - t0;
}
#endif

// Report traps instead of libgloss's silent _exit(mcause).
void _exit(int) __attribute__((noreturn));
uintptr_t handle_trap(uintptr_t epc, uintptr_t cause, uintptr_t tval, uintptr_t regs[32]) {
    (void)regs;
    printf("TRAP hart %lu mcause %lx mepc %lx mtval %lx\n", (unsigned long)hartid(),
           (unsigned long)cause, (unsigned long)epc, (unsigned long)tval);
    _exit(100 + (int)(cause & 0xff));
}

// Secondary harts. libgloss calls __main on every hart but 0.
void __main(void) {
    if (hartid() != DMA_HART) {
        for (;;) __asm__ volatile("wfi");
    }
    uint64_t seen = 0;
    for (;;) {
        uint64_t c = MB->cmd;
        if (c == 2) break;
        if (c == 1 && MB->done == seen) {
            __asm__ volatile("fence" ::: "memory");
            MB->cycles = vcopy((uint8_t *)MB->dst, (const uint8_t *)MB->src, MB->n);
            MB->cmd = 0;
            __asm__ volatile("fence" ::: "memory");
            MB->done = ++seen;
        }
    }
    for (;;) __asm__ volatile("wfi");
}

static uint64_t dma(uint64_t src, uint64_t dst, uint64_t n) {
    uint64_t want = MB->done + 1;
    MB->src = src; MB->dst = dst; MB->n = n;
    __asm__ volatile("fence" ::: "memory");
    MB->cmd = 1;
    while (MB->done != want) ;
    __asm__ volatile("fence" ::: "memory");
    return MB->cycles;
}

static uint64_t pat(uint64_t seed, size_t i) { return (seed * 0x9E3779B97F4A7C15ULL) ^ (i * 0xD1B54A32D192ED03ULL); }

static void fill(uint64_t addr, uint64_t seed) {
    volatile uint64_t *p = (volatile uint64_t *)addr;
    for (size_t i = 0; i < N_BYTES / 8; i++) p[i] = pat(seed, i);
    __asm__ volatile("fence" ::: "memory");
}
static int check(const char *name, uint64_t addr, uint64_t seed) {
    volatile uint64_t *p = (volatile uint64_t *)addr;
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < N_BYTES / 8; i++)
        if (p[i] != pat(seed, i)) { if (first == (size_t)-1) first = i; bad++; }
    if (bad) printf("%s FAIL: %lu of %d words wrong, first at %lu (got %016lx want %016lx)\n",
                    name, (unsigned long)bad, N_BYTES / 8, (unsigned long)first,
                    (unsigned long)p[first], (unsigned long)pat(seed, first));
    else printf("%s PASS\n", name);
    return bad != 0;
}
static uint64_t time_read(uint64_t addr) {
    volatile uint64_t *p = (volatile uint64_t *)addr;
    uint64_t s = 0, t0 = rdcycle();
    for (size_t i = 0; i < N_BYTES / 8; i++) s += p[i];
    uint64_t t = rdcycle() - t0;
    __asm__ volatile("" :: "r"(s));
    return t;
}

int main(void) {
    int fails = 0;
    MB->cmd = 0; MB->done = 0;
    __asm__ volatile("fence" ::: "memory");
    printf("bypass_test: dram %lx alias %lx spad %lx tcm0 %lx\n", DRAM_BASE, BYPASS_BASE, SPAD_BASE, TCM0_BASE);

    // B1, B2
    fill(ALIAS(REGION_B1), 1);
    fails += check("B1 alias write -> alias read", ALIAS(REGION_B1), 1);
    uint64_t t_alias = time_read(ALIAS(REGION_B1));
    uint64_t t_cached_miss = time_read(REGION_B1);
    fails += check("B2 alias write -> cached read (same DRAM)", REGION_B1, 1);
    uint64_t t_cached_hit = time_read(REGION_B1);
    printf("TIME read %d B: alias %lu, cached (L2 miss) %lu, cached (L1/L2 hit) %lu cycles\n",
           N_BYTES, (unsigned long)t_alias, (unsigned long)t_cached_miss, (unsigned long)t_cached_hit);

    // B3
    fill(ALIAS(REGION_B3), 3);              // DRAM holds Q
    fill(REGION_B3, 4);                     // L1 (then L2) holds P, dirty
    volatile uint64_t *ev = (volatile uint64_t *)EVICT_BUF;
    for (size_t i = 0; i < EVICT_BYTES / 8; i++) ev[i] = i;   // push P from L1 into the L2
    __asm__ volatile("fence" ::: "memory");
    fails += check("B3 cached write stays in L2; alias still reads DRAM", ALIAS(REGION_B3), 3);
    fails += check("B3' cached read sees the cached write", REGION_B3, 4);

    // D1: DRAM (alias) -> TCM, D2: scratchpad -> TCM, by hart 2's vector unit
    uint64_t c1 = dma(ALIAS(REGION_B1), TCM_DST, N_BYTES);
    fails += check("D1 DMA alias -> TCM0", TCM_DST, 1);
    fill(SPAD_BASE, 5);
    uint64_t c2 = dma(SPAD_BASE, TCM_DST, N_BYTES);
    fails += check("D2 DMA spad -> TCM0", TCM_DST, 5);
    printf("TIME dma %d B: alias->tcm %lu, spad->tcm %lu cycles\n", N_BYTES, (unsigned long)c1, (unsigned long)c2);

    MB->cmd = 2;
    __asm__ volatile("fence" ::: "memory");
    printf("bypass_test: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
