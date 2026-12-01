// DMA engine comparison for the Iris study chiplet (plans/M2.md): copies into
// Shuttle 0's TCM from DRAM (through the L2-bypass alias) and from the SBUS
// scratchpad, by
//   saturn:   Rocket hart 2's Saturn DMA vector unit (vle8/vse8 loop + fence)
//   mempress: the mempress memcopy engine (RoCC custom2) on hart 2, if built
//             (IrisStudyMempressRTLConfig; build with -DHAVE_MEMPRESS)
// at 4, 32 and 128 KiB. Hart 0 (Shuttle 0) fills the sources with vector
// stores, clears the destination, asks hart 2 for the copy, then checks every
// word of the destination in its own TCM. Hart 1 parks.
//
// Output, one line per copy:
//   DMA <engine> <src> <bytes> <cycles> <engine_cycles> <B/cycle x100> PASS|FAIL
// cycles = rdcycle on hart 2 around the whole copy (including setup and the
// final fence / completion wait); engine_cycles = mempress's own count (0 for saturn).
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <riscv_vector.h>

#define DRAM_BASE    0x80000000UL
#define BYPASS_BASE  0x200000000UL            // uncached alias of DRAM
#include "../include/iris_map.h"
#define SPAD_BASE    IRIS_SPAD_BASE         // 0x5_8000_0000 (D1); 0x4000_0000 with MAP=n8
#define TCM0_BASE    0x70000000UL             // Shuttle hart 0's TCM, 128 KiB

#define SRC_DRAM     (DRAM_BASE + 0x08000000UL)   // 128 MiB above the image
#define MAILBOX      (DRAM_BASE + 0x08400000UL)
#define MAX_BYTES    (128 * 1024)

#define ALIAS(a)     ((a) + BYPASS_BASE)
#ifndef DMA_HART
#define DMA_HART 1          // the Rocket tile: 1 in the study config, 2 in two-Shuttle Iris
#endif

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void)  { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define FENCE() __asm__ volatile("fence" ::: "memory")

// ---- engines (hart 2) --------------------------------------------------------
#ifdef HAVE_SATURN_DMA
static void saturn_copy(uint64_t dst, uint64_t src, size_t n) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (size_t vl; n > 0; n -= vl, s += vl, d += vl) {
        vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_u8m8(d, __riscv_vle8_v_u8m8(s, vl), vl);
    }
    FENCE();
}
#endif

#ifdef HAVE_MEMPRESS
// RoCC custom2 (opcode 0x5b). funct7 selects the command; funct3 bits are
// xd (4), xs1 (2), xs2 (1). From mempress `dma` software/src/mempress-memcpy.c.
#define MP_GLOBAL 1
#define MP_LOCAL  2
#define MP_CYCLE  3
static uint64_t mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, %2, x0, %0, %1" :: "r"(one), "r"(len), "i"(MP_GLOBAL));
    __asm__ volatile(".insn r 0x5b, 3, %2, x0, %0, %1" :: "r"(dst), "r"(src), "i"(MP_LOCAL));
    __asm__ volatile(".insn r 0x5b, 4, %1, %0, x0, x0" : "=r"(cyc) : "i"(MP_CYCLE));   // blocks until done
    FENCE();
    return cyc;
}
#endif

// ---- mailbox (cached DRAM: coherent between hart 0 and hart 2) ----------------
typedef struct {
    volatile uint64_t cmd;        // 0 idle, 1 saturn, 2 mempress, 9 quit
    volatile uint64_t src, dst, n;
    volatile uint64_t cycles, engine_cycles;
    volatile uint64_t done;
} mailbox_t;
#define MB ((mailbox_t *)MAILBOX)

void __main(void) {
    if (hartid() != DMA_HART) for (;;) __asm__ volatile("wfi");
    uint64_t seen = 0;
    for (;;) {
        uint64_t c = MB->cmd;
        if (c == 9) break;
        if ((c == 1 || c == 2) && MB->done == seen) {
            FENCE();
            uint64_t s = MB->src, d = MB->dst, n = MB->n, ec = 0;
            uint64_t t0 = rdcycle();
#ifdef HAVE_SATURN_DMA
            if (c == 1) saturn_copy(d, s, n);
#endif
#ifdef HAVE_MEMPRESS
            if (c == 2) ec = mempress_copy(d, s, n);
#endif
            MB->cycles = rdcycle() - t0;
            MB->engine_cycles = ec;
            MB->cmd = 0;
            FENCE();
            MB->done = ++seen;
        }
    }
    for (;;) __asm__ volatile("wfi");
}

// ---- hart 0 ---------------------------------------------------------------------
static inline uint64_t pat(uint64_t seed, uint64_t w) { return (w * 0x9E3779B97F4A7C15ULL) ^ seed; }

// Vector-store pattern words [0, n/8) at addr (works through the alias and into the spad).
static void vfill(uint64_t addr, uint64_t seed, size_t n) {
    uint64_t *p = (uint64_t *)addr;
    size_t words = n / 8, w = 0;
    while (w < words) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        vuint64m8_t v = __riscv_vid_v_u64m8(vl);
        v = __riscv_vadd_vx_u64m8(v, w, vl);
        v = __riscv_vmul_vx_u64m8(v, 0x9E3779B97F4A7C15ULL, vl);
        v = __riscv_vxor_vx_u64m8(v, seed, vl);
        __riscv_vse64_v_u64m8(p + w, v, vl);
        w += vl;
    }
    FENCE();
}
static void vzero(uint64_t addr, size_t n) {
    uint64_t *p = (uint64_t *)addr;
    size_t words = n / 8, w = 0;
    while (w < words) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        __riscv_vse64_v_u64m8(p + w, __riscv_vmv_v_x_u64m8(0, vl), vl);
        w += vl;
    }
    FENCE();
}
static int verify(uint64_t addr, uint64_t seed, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)addr;
    size_t bad = 0;
    for (size_t w = 0; w < n / 8; w++)
        if (p[w] != pat(seed, w)) {
            if (bad < 3) printf("  mismatch word %lu: got %016lx want %016lx\n",
                                (unsigned long)w, (unsigned long)p[w], (unsigned long)pat(seed, w));
            bad++;
        }
    return bad != 0;
}

static int run(int engine, const char *ename, const char *sname, uint64_t src, uint64_t seed, size_t n) {
    vzero(TCM0_BASE, n);
    uint64_t want = MB->done + 1;
    MB->src = src; MB->dst = TCM0_BASE; MB->n = n;
    FENCE();
    MB->cmd = engine;
    while (MB->done != want) ;
    FENCE();
    uint64_t cyc = MB->cycles, ec = MB->engine_cycles;
    int bad = verify(TCM0_BASE, seed, n);
    printf("DMA %s %s %lu %lu %lu %lu %s\n", ename, sname, (unsigned long)n, (unsigned long)cyc,
           (unsigned long)ec, (unsigned long)(cyc ? (100 * n) / cyc : 0), bad ? "FAIL" : "PASS");
    return bad;
}

int main(void) {
    static const size_t sizes[] = {4096, 32768, MAX_BYTES};
    int fails = 0;
    MB->cmd = 0; MB->done = 0;
    FENCE();
    printf("dma_compare: src dram (alias) %lx, spad %lx, dst tcm0 %lx\n",
           ALIAS(SRC_DRAM), SPAD_BASE, TCM0_BASE);
    vfill(ALIAS(SRC_DRAM), 0x1111, MAX_BYTES);   // straight to DRAM, not the L2
    vfill(SPAD_BASE, 0x2222, MAX_BYTES);

    int engines[] = {
#ifdef HAVE_SATURN_DMA
                     1,
#endif
#ifdef HAVE_MEMPRESS
                     2,
#endif
    };
    const char *enames[] = {"", "saturn", "mempress"};
    for (size_t e = 0; e < sizeof(engines) / sizeof(engines[0]); e++)
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            fails += run(engines[e], enames[engines[e]], "dram", ALIAS(SRC_DRAM), 0x1111, sizes[i]);
            fails += run(engines[e], enames[engines[e]], "spad", SPAD_BASE, 0x2222, sizes[i]);
        }

    MB->cmd = 9;
    FENCE();
    printf("dma_compare: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
