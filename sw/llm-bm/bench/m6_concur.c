// M6 test-2 corruption hunt: decode-like concurrency between the mempress copy
// engine (hart 1) and hart 0's cached DRAM traffic.
//
// Hart 1 copies chunk i (CHUNK bytes, from a DRAM source region read through the
// L2-bypass alias, like stage.c) into TCM slot i % 2, then bumps `produced`; it
// waits for `consumed` like the staging ring (depth 2).
// Hart 0, per chunk: waits for it, verifies the slot against the source pattern,
// then rewrites ARENA_STEP bytes of a 1 MiB cached arena (larger than the 512 KiB
// L2, so lines are written back while hart 1 streams) after verifying what it
// wrote there on its previous visit; then bumps `consumed`.
//   CHUNKERR <i> <bad words>      first few failing chunks
//   ARENAERR <i> <offset> <bad>   first few failing arena slices
//   CONCUR chunks <n> chunkfail <a> arenafail <b> cycles <c>
// -DSRC_SP: source in the scratchpad instead of DRAM (the Cmax staging path).
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <riscv_vector.h>

#define BYPASS_BASE  0x200000000UL
#define SRC_DRAM     (0x8A000000UL + BYPASS_BASE)   // via the bypass alias
#include "../include/iris_map.h"
#define SPAD_BASE    IRIS_SPAD_BASE         // 0x5_8000_0000 (D1); 0x4000_0000 with MAP=n8
#define TCM0         0x70000000UL
#define ARENA        0x8C000000UL                   // cached DRAM
#define ARENA_BYTES  (1u << 20)
#ifndef CHUNK
#define CHUNK        41984u                         // stories15M n=288 chunk (4 row blocks)
#endif
#ifndef NSRC
#define NSRC         48                             // distinct source chunks (~2 MiB)
#endif
#ifndef NCHUNKS
#define NCHUNKS      200
#endif
#ifndef ARENA_STEP
#define ARENA_STEP   (64u * 1024u)
#endif
#ifdef SRC_SP
#define SRC SPAD_BASE
#else
#define SRC SRC_DRAM
#endif

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void)  { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define FENCE() __asm__ volatile("fence" ::: "memory")

typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) Line;
static Line go, produced, consumed;

static void mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    FENCE();
    (void)cyc;
}

static uint64_t src_of(uint64_t i) { return SRC + (i % NSRC) * (uint64_t)CHUNK; }
static uint64_t slot_of(uint64_t i) { return TCM0 + (i % 2) * (uint64_t)CHUNK; }

void __main(void) {
    if (hartid() != 1) for (;;) __asm__ volatile("wfi");
    while (!go.v) ;
    FENCE();
    for (uint64_t i = 0; i < NCHUNKS; i++) {
        while (consumed.v + 2 <= i) ;
        FENCE();
        mempress_copy(slot_of(i), src_of(i), CHUNK);
        FENCE();
        produced.v = i + 1;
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
// number of words that differ from pat(seed, w), vector compare
static size_t vcheck(uint64_t addr, uint64_t seed, size_t n) {
    const uint64_t *p = (const uint64_t *)addr;
    size_t bad = 0;
    for (size_t w = 0, words = n / 8; w < words;) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        vuint64m8_t v = __riscv_vadd_vx_u64m8(__riscv_vid_v_u64m8(vl), w, vl);
        v = __riscv_vxor_vx_u64m8(__riscv_vmul_vx_u64m8(v, 0x9E3779B97F4A7C15ULL, vl), seed, vl);
        vbool8_t ne = __riscv_vmsne_vv_u64m8_b8(__riscv_vle64_v_u64m8(p + w, vl), v, vl);
        bad += __riscv_vcpop_m_b8(ne, vl);
        w += vl;
    }
    return bad;
}

int main(void) {
    for (uint64_t k = 0; k < NSRC; k++) vfill(src_of(k), 0x5000 + k, CHUNK);
    const uint64_t nslices = ARENA_BYTES / ARENA_STEP;
    for (uint64_t s = 0; s < nslices; s++) vfill(ARENA + s * ARENA_STEP, 0xA000 + s, ARENA_STEP);
    uint64_t aseed[64];
    for (uint64_t s = 0; s < nslices; s++) aseed[s] = 0xA000 + s;
    produced.v = consumed.v = 0;
    FENCE();
    go.v = 1;
    uint64_t t0 = rdcycle();
    unsigned cfail = 0, afail = 0;
    for (uint64_t i = 0; i < NCHUNKS; i++) {
        while (produced.v <= i) ;
        FENCE();
        size_t bad = vcheck(slot_of(i), 0x5000 + i % NSRC, CHUNK);
        if (bad) { if (cfail < 8) printf("CHUNKERR %lu %lu\n", (unsigned long)i, (unsigned long)bad); cfail++; }
        uint64_t s = i % nslices, a = ARENA + s * ARENA_STEP;
        bad = vcheck(a, aseed[s], ARENA_STEP);
        if (bad) { if (afail < 8) printf("ARENAERR %lu %lu %lu\n", (unsigned long)i, (unsigned long)(s * ARENA_STEP), (unsigned long)bad); afail++; }
        aseed[s] = 0xB0000 + i;
        vfill(a, aseed[s], ARENA_STEP);
        FENCE();
        consumed.v = i + 1;
    }
    printf("CONCUR chunks %d chunkfail %u arenafail %u cycles %lu\n", NCHUNKS, cfail, afail,
           (unsigned long)(rdcycle() - t0));
    return (cfail || afail) ? 1 : 0;
}
