// LBA Phase 0 (plans/LBA.md rev 4): one GPT-OSS-20B expert FFN at the real shape on one chip.
//
// Weights are packed Q8_0 records (src/kernels_pack.h), cut into staging chunks of one
// 32-row block x up to SLG activation groups (k_matmul_q8_packed_sl slices along n):
// at H = I = 2880 (90 groups), SLG = 30 gives 34,560-byte chunks. That is about the
// 32 KiB pull granularity measured in results/d2dpull (LBA Phase 1).
//   gate_up: 2I x H (rows x n)    down: H x I
// A row split of fraction f keeps intermediate units [0, fI): gate_up rows [0, 2fI) and
// down's input groups [0, fI/32). It yields the partial down output (summed at the owner).
//
// Per (k tokens, f) three timings, each the second of two runs:
//   STREAM : hart 1 (mempress) copies chunks from DRAM through the L2-bypass alias into a
//            TCM ring of DEPTH slots while hart 0 computes (the staged design)
//   COMPUTE: the chunks are already in the TCM (no copies): the kernel's own rate
//   COPY   : hart 1 copies every chunk with no compute: the local source rate
// The per-expert elementwise work (bias, SwiGLU clamp, quantize) runs inside STREAM and COMPUTE.
// Prints  EXP <mode> k <k> fI <rows> bytes <B> cycles <c> wBx100 <weight bytes per cycle x100>
//         macx100 <MAC per cycle x100>
// and     EXPCHECK k <k> fI <rows> maxrel <e> PASS|FAIL  (STREAM output vs a scalar reference).
//
// -DSPIKE: hart 1 copies with memcpy from the plain DRAM address (no mempress, no alias).
// -DSMALL: H = I = 192, SLG = 2 (several slices per block), for Spike.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>
#include "kernels.h"
#include "kernels_pack.h"

void plat_exit(int c) { exit(c); }

#ifdef SMALL
#define HD 192
#define ID 192
#define SLG 2
#else
#define HD 2880
#define ID 2880
#define SLG 30
#endif
#define GS 32
#define DEPTH 3
#define TCM_BASE 0x70000000UL
#define W_BASE   0x90000000UL               // packed chunks in DRAM (written via the alias)
#define UNC_OFF  0x200000000UL
#define KMAX 16
#define SLOT_BYTES (BLOB_PK_RB_BYTES(SLG))
_Static_assert(DEPTH * SLOT_BYTES <= 128 * 1024, "ring fits the TCM");

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define FENCE() __asm__ volatile("fence" ::: "memory")

// ---------------------------------------------------------------- chunk list
typedef struct { uint64_t off; uint32_t bytes; uint16_t mat, rb, g0, ngs; } chunk_t;
#define MAXCH ((2 * ID / RB) * ((HD / GS + SLG - 1) / SLG) + (HD / RB) * ((ID / GS + SLG - 1) / SLG))
static chunk_t chs[MAXCH];
static int nch_full;
static int sel[MAXCH], nsel;

// The chunks of a row split with fI intermediate units (a multiple of 32): gate_up rows
// [0, 2fI) and down's input groups [0, fI/32), packed with slices aligned to fI.
static void build_chunks(int fI) {
    uint64_t off = 0; int n = 0;
    const int rows[2] = { 2 * fI, HD }, ng[2] = { HD / GS, fI / GS };
    for (int mat = 0; mat < 2; mat++)
        for (int rb = 0; rb < rows[mat] / RB; rb++)
            for (int g0 = 0; g0 < ng[mat]; g0 += SLG) {
                const int ngs = ng[mat] - g0 < SLG ? ng[mat] - g0 : SLG;
                chs[n] = (chunk_t){ off, (uint32_t)BLOB_PK_RB_BYTES(ngs), (uint16_t)mat, (uint16_t)rb, (uint16_t)g0, (uint16_t)ngs };
                off += chs[n].bytes; n++;
            }
    nch_full = n;
    nsel = n;
    for (int i = 0; i < n; i++) sel[i] = i;
}

// Deterministic chunk contents, cheap to generate on F2: int8 weights depend on (matrix,
// group, k, row-in-block) only; the scales also carry a per-block multiplier, so every
// 32-row block gives a different output (a misplaced block shows up in the check).
static uint32_t hsh(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }
static inline int8_t wq(int mat, int G, int k, int r) { return (int8_t)(((G * 37 + k * 13 + r * 7 + mat * 11) & 127) - 64); }
static inline float wsb(int mat, int G, int r) { return (1.0f + (float)((G * 5 + r * 3 + mat) & 15) / 16.0f) / 256.0f; }
static inline float rbm(int rb) { return 1.0f + (float)(rb & 31) / 64.0f; }
static void fill_chunk(const chunk_t *c, uint8_t *dst) {
    static uint8_t tq[SLG * RB * RB]; static int tmat = -1, tg0 = -1, tngs = -1;
    if (tmat != c->mat || tg0 != c->g0 || tngs != c->ngs) {
        for (int g = 0; g < c->ngs; g++)
            for (int k = 0; k < RB; k++)
                for (int r = 0; r < RB; r++) tq[(g * RB + k) * RB + r] = (uint8_t)wq(c->mat, c->g0 + g, k, r);
        tmat = c->mat; tg0 = c->g0; tngs = c->ngs;
    }
    memcpy(dst, tq, (size_t)c->ngs * RB * RB);
    float *s = (float *)(dst + (size_t)c->ngs * RB * RB);
    for (int g = 0; g < c->ngs; g++)
        for (int r = 0; r < RB; r++) s[g * RB + r] = wsb(c->mat, c->g0 + g, r) * rbm(c->rb);
}

static inline uintptr_t chunk_src(const chunk_t *c) {
#ifdef SPIKE
    return W_BASE + c->off;
#else
    return UNC_OFF + W_BASE + c->off;
#endif
}

// ---------------------------------------------------------------- hart 1: copy engine
// Every variable shared by hart 0 and hart 1 sits alone on its own 64-B line: on this SoC a
// line shared with hart 1's writes has corrupted neighbouring data before (Iris g9 staging stall).
typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) line_t;
static line_t go, produced, consumed, quit, h1done, cmode, h1depth;   // own lines each
static line_t h1cyc_l;
#define h1_cyc (h1cyc_l.v)

static void copy_one(uintptr_t dst, uintptr_t src, size_t n) {
#ifdef SPIKE
    memcpy((void *)dst, (const void *)src, n);
#else
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    (void)cyc;
#endif
    FENCE();
}
static inline uintptr_t slot(int i) { return TCM_BASE + (uintptr_t)(i % DEPTH) * SLOT_BYTES; }

static void hart1(void) {
    uint64_t seen = 0;
    for (;;) {
        while (go.v == seen) if (quit.v) for (;;) __asm__ volatile("wfi");
        seen = go.v;
        FENCE();
        const int copy_only = (int)cmode.v;
        const uint64_t t0 = rdcycle();
        for (int i = 0; i < nsel; i++) {
            if (!copy_only) while (consumed.v + h1depth.v <= (uint64_t)i) ;
            const chunk_t *c = &chs[sel[i]];
            copy_one(copy_only ? slot(0) : slot(i), chunk_src(c), c->bytes);
            produced.v = (uint64_t)i + 1;
        }
        h1_cyc = rdcycle() - t0;
        FENCE();
        h1done.v = seen;
    }
}
void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}

// ---------------------------------------------------------------- hart 0: the expert
static int8_t xq_q[KMAX * HD], hq_q[KMAX * ID];
static float xq_s[KMAX * HD / GS], hq_s[KMAX * ID / GS];
static float hb[KMAX * 2 * ID], hact[KMAX * ID], y[KMAX * HD], ref[KMAX * HD], refh[KMAX * 2 * ID];
static float bgu[2 * ID], bdn[HD];

#ifdef VERIFY
// Before each streamed chunk is consumed, hart 0 compares its head (64 B) and tail (256 B)
// in the TCM slot with the DRAM source (volatile scalar loads). On a mismatch it waits
// VERIFY_WAIT cycles and compares again, to tell late-arriving data from wrong data.
static uint64_t v_chunks, v_mis, v_late, v_stuck;
static int v_first_run = -1, v_first_i = -1; static uint64_t v_run;
static int cmp_slot(const chunk_t *c, uintptr_t sl) {
    const volatile uint64_t *t = (const volatile uint64_t *)sl, *d = (const volatile uint64_t *)(W_BASE + c->off);
    const size_t n = c->bytes / 8;
    int bad = 0;
    for (size_t j = 0; j < 8; j++) bad |= t[j] != d[j];
    for (size_t j = n - 32; j < n; j++) bad |= t[j] != d[j];
    return bad;
}
static void verify_chunk(int i) {
    const chunk_t *c = &chs[sel[i]];
    v_chunks++;
    if (!cmp_slot(c, slot(i))) return;
    v_mis++;
    if (v_first_i < 0) { v_first_run = (int)v_run; v_first_i = i; }
    const uint64_t t0 = rdcycle();
    while (rdcycle() - t0 < VERIFY_WAIT) ;
    if (cmp_slot(c, slot(i))) v_stuck++; else v_late++;
}
#endif
#ifdef RELEASE_DRAIN
// A vector load from the TCM moved to a scalar register: the scalar side can't continue until
// Saturn has completed it, and (assuming in-order completion) every earlier vector load.
static inline void vdrain(void) {
    uint64_t v;
    __asm__ volatile("vsetivli zero, 1, e64, m1, ta, ma\n\tvle64.v v31, (%1)\n\tvmv.x.s %0, v31"
                     : "=r"(v) : "r"(TCM_BASE) : "memory", "v31");
    __asm__ volatile("" :: "r"(v));
    FENCE();
}
#endif
// Evict hart 0's L1 D-cache: scalar loads over 256 KiB of otherwise unused DRAM.
static void l1_scrub(void) {
    uint64_t acc = 0;
    for (size_t j = 0; j < (256u << 10) / 8; j += 8) acc += ((volatile uint64_t *)0xC0000000UL)[j];
    __asm__ volatile("" :: "r"(acc));
    FENCE();
}
static void consume(int i, const void *src, int k) {
    const chunk_t *c = &chs[sel[i]];
    if (c->mat == 0) {
        QBuf x = { xq_q, xq_s };
        k_matmul_q8_packed_sl(hb + c->rb * RB, 2 * ID, x, src, HD, c->g0, c->ngs, RB, k, GS, c->g0 > 0);
    } else {
        QBuf x = { hq_q, hq_s };
        k_matmul_q8_packed_sl(y + c->rb * RB, HD, x, src, ID, c->g0, c->ngs, RB, k, GS, c->g0 > 0);
    }
}

// Runs the expert over the selected chunks. stream: chunks arrive from hart 1;
// otherwise chunk i is read from TCM slot i % DEPTH as it is (already resident).
static uint64_t run_expert(int k, int fI, int mode) {
    const int stream = mode == 1 || mode == 3;
#ifdef VERIFY
    v_run++;
#endif
    h1depth.v = mode == 3 ? 1 : DEPTH;
    const uint64_t t0 = rdcycle();
    if (stream) { consumed.v = 0; produced.v = 0; cmode.v = 0; FENCE(); go.v++; }
    int i = 0;
    for (; i < nsel && chs[sel[i]].mat == 0; i++) {
        if (stream) while (produced.v <= (uint64_t)i) ;
        FENCE();
#ifdef VERIFY
        if (stream) verify_chunk(i);
#endif
        consume(i, mode == 2 ? (const void *)(W_BASE + chs[sel[i]].off) : (const void *)slot(i), k);
        FENCE();
#if defined(RELEASE_LAG)
        if (stream && i > 0) consumed.v = (uint64_t)i;     // release chunk i-1 only after chunk i is done
#else
#if defined(RELEASE_DRAIN)
        vdrain();                                          // wait for Saturn's loads before releasing
#endif
        if (stream) consumed.v = (uint64_t)i + 1;
#endif
    }
    k_bias_add(hb, 2 * ID, bgu, 2 * fI, k);
    k_swiglu_clamp(hact, ID, hb, 2 * ID, fI, 1.702f, 7.0f, k);
#ifdef QPOISON
    // Poison hq before the quantize (scalar stores, then a fence), so any down-projection read
    // that misses the quantize's vector stores sees an obviously wrong value instead of last run's.
    for (int i = 0; i < k * ID; i++) ((volatile int8_t *)hq_q)[i] = 127;
    for (int i = 0; i < k * ID / GS; i++) ((volatile float *)hq_s)[i] = 1000.0f;
    FENCE();
#ifdef SCRUB_AFTER_POISON
    l1_scrub();
#endif
#endif
    k_quantize_q8((QBuf){ hq_q, hq_s }, hact, ID, ID, k, GS);   // groups past fI are unused
#if defined(QFIX_SCALAR)
    {   // scalar loads of every line of hq (int8 values and fp32 scales): with scalar-vector
        // address disambiguation each one waits for the vector store that wrote it
        uint64_t acc = 0;
        for (int b = 0; b < k; b++) {
            for (int j = 0; j < ID; j += 64) acc += ((volatile int8_t *)hq_q)[b * ID + j];
            acc += ((volatile int8_t *)hq_q)[b * ID + ID - 1];
            for (int g = 0; g < ID / GS; g += 16) acc += (uint64_t)((volatile uint32_t *)hq_s)[b * (ID / GS) + g];
            acc += (uint64_t)((volatile uint32_t *)hq_s)[b * (ID / GS) + ID / GS - 1];
        }
        __asm__ volatile("" :: "r"(acc));
        FENCE();
    }
#elif defined(QFIX_VRELOAD)
    {   // Reload all of hq with unit-stride vector loads and reduce to a scalar: the scalar
        // side waits for the result, so every vector load (and, if the VLSU orders
        // load-after-store, every earlier store to hq) has completed before the down pass.
        size_t n = (size_t)k * ID, i = 0;
        vuint8m1_t acc = __riscv_vmv_v_x_u8m1(0, 1);
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - i);
            acc = __riscv_vredxor_vs_u8m8_u8m1(__riscv_vle8_v_u8m8((const uint8_t *)hq_q + i, vl), acc, vl);
            i += vl;
        }
        n = (size_t)k * ID / GS * 4; i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - i);
            acc = __riscv_vredxor_vs_u8m8_u8m1(__riscv_vle8_v_u8m8((const uint8_t *)hq_s + i, vl), acc, vl);
            i += vl;
        }
        volatile uint8_t sink = __riscv_vmv_x_s_u8m1_u8(acc); (void)sink;
        FENCE();
    }
#elif defined(QFIX_DELAY)
    { const uint64_t t1 = rdcycle(); while (rdcycle() - t1 < QFIX_DELAY) ; FENCE(); }
#endif
    for (; i < nsel; i++) {
        if (stream) while (produced.v <= (uint64_t)i) ;
        FENCE();
#ifdef VERIFY
        if (stream) verify_chunk(i);
#endif
        consume(i, mode == 2 ? (const void *)(W_BASE + chs[sel[i]].off) : (const void *)slot(i), k);
        FENCE();
#if defined(RELEASE_LAG)
        if (stream && i > 0) consumed.v = (uint64_t)i;     // release chunk i-1 only after chunk i is done
#else
#if defined(RELEASE_DRAIN)
        vdrain();                                          // wait for Saturn's loads before releasing
#endif
        if (stream) consumed.v = (uint64_t)i + 1;
#endif
    }
    k_bias_add(y, HD, bdn, HD, k);
#if defined(RELEASE_LAG)
    if (stream) { FENCE(); consumed.v = (uint64_t)nsel; }
#endif
    const uint64_t dt = rdcycle() - t0;
    if (stream) { while (h1done.v != go.v) ; FENCE(); }
    return dt;
}

static uint64_t run_copy(void) {
    cmode.v = 1; produced.v = 0; FENCE(); go.v++;
    while (h1done.v != go.v) ;
    FENCE();
    cmode.v = 0;
    return h1_cyc;
}

// Scalar reference for the STREAM output (integer dot products per (group, row) are
// shared by every block; the block multiplier is applied per block).
static void reference(int k, int fI) {
    float *h = refh; static float a[KMAX * ID];
    static int32_t acc[KMAX * (HD > ID ? HD : ID) / GS * RB];
    static int8_t aq[KMAX * ID]; static float as[KMAX * ID / GS];
    const int ngu = HD / GS, ndn = fI / GS;
    for (int b = 0; b < k; b++)
        for (int G = 0; G < ngu; G++)
            for (int r = 0; r < RB; r++) {
                int32_t t = 0;
                for (int kk = 0; kk < RB; kk++) t += wq(0, G, kk, r) * xq_q[b * HD + G * GS + kk];
                acc[(b * ngu + G) * RB + r] = t;
            }
    for (int b = 0; b < k; b++)
        for (int row = 0; row < 2 * fI; row++) {
            const int rb = row / RB, r = row % RB;
            float sum = 0;
            for (int G = 0; G < ngu; G++)
                sum += (float)acc[(b * ngu + G) * RB + r] * (wsb(0, G, r) * rbm(rb)) * xq_s[b * ngu + G];
            h[b * 2 * ID + row] = sum;
        }
    k_bias_add(h, 2 * ID, bgu, 2 * fI, k);
    k_swiglu_clamp(a, ID, h, 2 * ID, fI, 1.702f, 7.0f, k);
    k_quantize_q8((QBuf){ aq, as }, a, ID, ID, k, GS);
    for (int b = 0; b < k; b++)
        for (int G = 0; G < ndn; G++)
            for (int r = 0; r < RB; r++) {
                int32_t t = 0;
                for (int kk = 0; kk < RB; kk++) t += wq(1, G, kk, r) * hq_q[b * ID + G * GS + kk];
                acc[(b * ndn + G) * RB + r] = t;
            }
    for (int b = 0; b < k; b++)
        for (int row = 0; row < HD; row++) {
            const int rb = row / RB, r = row % RB;
            float sum = 0;
            for (int G = 0; G < ndn; G++)
                sum += (float)acc[(b * ndn + G) * RB + r] * (wsb(1, G, r) * rbm(rb)) * hq_s[b * (ID / GS) + G];
            ref[b * HD + row] = sum;
        }
    k_bias_add(ref, HD, bdn, HD, k);
}

static void report(const char *mode, int k, int fI, uint64_t bytes, uint64_t c) {
    const uint64_t macs = (uint64_t)k * ((uint64_t)2 * fI * HD + (uint64_t)HD * fI);
    printf("EXP %s k %d fI %d bytes %lu cycles %lu wBx100 %lu macx100 %lu\n", mode, k, fI,
           (unsigned long)bytes, (unsigned long)c, (unsigned long)(bytes * 100 / c), (unsigned long)(macs * 100 / c));
}

int main(void) {
    printf("EXPINFO H %d I %d slg %d slot %lu\n", HD, ID, SLG, (unsigned long)SLOT_BYTES);
    for (int i = 0; i < 2 * ID; i++) bgu[i] = 0.01f * (float)((int)(hsh(7000 + i) & 63) - 32);
    for (int i = 0; i < HD; i++) bdn[i] = 0.01f * (float)((int)(hsh(9000 + i) & 63) - 32);
    {
        static float x[KMAX * HD];
        for (int i = 0; i < KMAX * HD; i++) x[i] = (float)((int)(hsh(1234 + i) & 1023) - 512) / 256.0f;
        k_quantize_q8((QBuf){ xq_q, xq_s }, x, HD, HD, KMAX, GS);
    }
#ifdef KLIST
    static const int ks[] = { KLIST };
#else
    static const int ks[] = { 1, 2, 3, 4, 6, 8, 12, 16 };
#endif
#ifdef FILIST
    static const int fis[] = { FILIST };
#elif defined(SMALL)
    static const int fis[] = { ID, ID / 2, 64 };
#else
    static const int fis[] = { ID, ID / 2, 704 };              // f = 1, 1/2, 0.244 (22 groups)
#endif
    int fails = 0;
    for (unsigned a = 0; a < sizeof fis / sizeof fis[0]; a++) {
        const int fI = fis[a];
        build_chunks(fI);
        // weights: written through the cache at W_BASE, then a 2 MiB scrub elsewhere evicts
        // every dirty line, so DRAM (read by mempress through the bypass alias) is current.
        for (int n = 0; n < nch_full; n++) fill_chunk(&chs[n], (uint8_t *)(W_BASE + chs[n].off));
#ifndef SPIKE
        {
                volatile uint64_t *z = (volatile uint64_t *)0xB0000000UL;
                for (int rep = 0; rep < 2; rep++)
                        for (size_t j = 0; j < (2u << 20) / 8; j += 8) z[j] = z[j] + 1;
        }
#endif
        FENCE();
#ifdef VERIFY
        {   // after the scrub, does DRAM (read through the bypass alias) match the cached copy?
            int stale = 0, first = -1;
            for (int n = 0; n < nch_full; n++) {
                const volatile uint64_t *u = (const volatile uint64_t *)(UNC_OFF + W_BASE + chs[n].off);
                const volatile uint64_t *c = (const volatile uint64_t *)(W_BASE + chs[n].off);
                const size_t m = chs[n].bytes / 8;
                int bad = 0;
                for (size_t j = 0; j < 8; j++) bad |= u[j] != c[j];
                for (size_t j = m - 32; j < m; j++) bad |= u[j] != c[j];
                if (bad) { stale++; if (first < 0) first = n; }
            }
            printf("STALEDRAM fI %d chunks %d stale %d first %d\n", fI, nch_full, stale, first);
        }
#endif
        printf("STAGE weights fI %d chunks %d\n", fI, nch_full);
        uint64_t bytes = 0;
        for (int i = 0; i < nsel; i++) bytes += chs[sel[i]].bytes;
        run_copy(); report("COPY", 0, fI, bytes, run_copy());
        for (unsigned b = 0; b < sizeof ks / sizeof ks[0]; b++) {
            const int k = ks[b];
            run_expert(k, fI, 1);
            const uint64_t cs = run_expert(k, fI, 1);
            report("STREAM", k, fI, bytes, cs);
            if (b == 0 || k == 4 || k == 16) {
#ifdef SCRUB_BEFORE_CHECK
                l1_scrub();
#endif
                reference(k, fI);
                // gate_up output vs reference (rows [0, 2fI)), then down output vs a reference
                // fed the kernel's own quantized activation. Error relative to |ref| + 1e-3 rms.
                double eg = 0, ed = 0, rg = 0, rd = 0;
                for (int b = 0; b < k; b++) for (int i = 0; i < 2 * fI; i++) rg += (double)refh[b * 2 * ID + i] * refh[b * 2 * ID + i];
                for (int i = 0; i < k * HD; i++) rd += (double)ref[i] * ref[i];
                rg = sqrt(rg / (k * 2 * fI)); rd = sqrt(rd / (k * HD));
                for (int b = 0; b < k; b++) for (int i = 0; i < 2 * fI; i++) {
                    const double r = refh[b * 2 * ID + i], e = fabs(hb[b * 2 * ID + i] - r) / (fabs(r) + 1e-3 * rg);
                    if (!(e <= eg)) eg = e;
                }
                for (int i = 0; i < k * HD; i++) {
                    const double e = fabs((double)y[i] - ref[i]) / (fabs((double)ref[i]) + 1e-3 * rd);
                    if (!(e <= ed)) ed = e;
                }
                const int ok = eg < 1e-3 && ed < 1e-3;
                printf("EXPCHECK k %d fI %d gu_maxrel %.3g dn_maxrel %.3g gu_rms %.3g dn_rms %.3g %s\n", k, fI, eg, ed, rg, rd, ok ? "PASS" : "FAIL");
                if (!ok) fails++;
#ifdef VERIFY
                printf("VERIFY k %d fI %d chunks %lu mismatch %lu late %lu stuck %lu first_run %d first_i %d\n", k, fI,
                       (unsigned long)v_chunks, (unsigned long)v_mis, (unsigned long)v_late, (unsigned long)v_stuck, v_first_run, v_first_i);
                v_chunks = v_mis = v_late = v_stuck = 0; v_first_i = v_first_run = -1;
#endif
            }
            run_expert(k, fI, 0);
            report("COMPUTE", k, fI, bytes, run_expert(k, fI, 0));
        }
    }
#ifdef DIAG
    // For each (fI, k) in DIAG_FI x DIAG_K: DIAG_REPS checks per mode (1 stream, 2 direct
    // from DRAM, 3 stream with no copy/compute overlap). Prints bad-element counts and the worst.
    {
        static const int dfi[] = { DIAG_FI }, dk[] = { DIAG_K };
        for (unsigned a = 0; a < sizeof dfi / sizeof dfi[0]; a++) {
            const int fI = dfi[a];
            build_chunks(fI);
            for (int n = 0; n < nch_full; n++) fill_chunk(&chs[n], (uint8_t *)(W_BASE + chs[n].off));
            {
                volatile uint64_t *z = (volatile uint64_t *)0xB0000000UL;
                for (int rep = 0; rep < 2; rep++)
                    for (size_t j = 0; j < (2u << 20) / 8; j += 8) z[j] = z[j] + 1;
            }
            FENCE();
            for (unsigned b = 0; b < sizeof dk / sizeof dk[0]; b++) {
                const int k = dk[b];
                for (int mode = 1; mode <= 3; mode++)
                    for (int rep = 0; rep < DIAG_REPS; rep++) {
                        run_expert(k, fI, mode);
                        reference(k, fI);
                        double rd = 0;
                        for (int i = 0; i < k * HD; i++) rd += (double)ref[i] * ref[i];
                        rd = sqrt(rd / (k * HD));
                        int nbad = 0, wi = -1; double we = 0;
                        for (int i = 0; i < k * HD; i++) {
                            const double e = fabs((double)y[i] - ref[i]) / (fabs((double)ref[i]) + 1e-3 * rd);
                            if (e > 1e-3) nbad++;
                            if (!(e <= we)) { we = e; wi = i; }
                        }
                        int gbad = 0;
                        for (int bb = 0; bb < k; bb++) for (int i = 0; i < 2 * fI; i++) {
                            const double r = refh[bb * 2 * ID + i];
                            if (fabs(hb[bb * 2 * ID + i] - r) > 1e-3 * (fabs(r) + 1e-3 * 13.0)) gbad++;
                        }
                        printf("DIAG fI %d k %d mode %d rep %d dn_bad %d gu_bad %d worst b %d row %d rb %d y %.6g ref %.6g rel %.3g\n",
                               fI, k, mode, rep, nbad, gbad, wi / HD, wi % HD, (wi % HD) / RB, y[wi], ref[wi], we);
                        if (nbad) fails++;
                    }
            }
        }
    }
#endif
    quit.v = 1;
    printf("EXP done fails %d\n", fails);
    return fails;
}
