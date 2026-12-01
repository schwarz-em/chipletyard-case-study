// LBA Phase 0 (plans/LBA.md): GQA-shared paged attention kernel vs today's k_attention.
// One kv group (NH = 8 q heads, head size 64), T timesteps, single chip, hart 0 only.
//   check : ag_* over paged blocks in DRAM vs a double-precision reference (skip with -DNO_REF)
//   OLD   : k_attention (lanes = timesteps, K^T with seq_stride, V row-major), KV in cached DRAM
//   NEW   : ag_block over the T/64 blocks in cached DRAM
//   NEWTCM: ag_block with each block read from the TCM (2 blocks reused: timing only)
// Every timing is the second of two back-to-back runs (warm caches).
// Prints "AGQA <variant> T <T> cycles <c> cyc_per_head_ts_x100 <..> kv_Bx100 <..>"
// where kv_B is unique KV bytes (T * 512 B) per cycle.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "attn_gqa.h"
#include "kernels.h"

void plat_exit(int c) { exit(c); }

#ifndef TMAX
#define TMAX 2048
#endif
#define NH 8
#define HS AG_HS
#define TCM_BASE 0x70000000UL

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static float Kr[TMAX * HS], Vr[TMAX * HS];                 // row-major reference K, V
static float blocks[(TMAX / AG_BLK) * AG_BLKF] __attribute__((aligned(64)));
static float kold[HS * TMAX], vold[TMAX * HS];             // k_attention layout (kv_dim = 64)
static float q[NH * HS], qs[NH * HS], out_new[NH * HS], out_old[NH * HS], att[NH * TMAX];
static ag_state_t st;

static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) * (1.0f / 16777216.0f)) - 0.5f; }

static void pack(int T) {
    for (int b = 0; b < T / AG_BLK; b++) {
        float *blk = blocks + (long)b * AG_BLKF;
        for (int d = 0; d < HS; d++)
            for (int t = 0; t < AG_BLK; t++) blk[d * AG_BLK + t] = Kr[(b * AG_BLK + t) * HS + d];
        for (int t = 0; t < AG_BLK; t++)
            for (int d = 0; d < HS; d++) blk[AG_HS * AG_BLK + t * HS + d] = Vr[(b * AG_BLK + t) * HS + d];
    }
    for (int d = 0; d < HS; d++)
        for (int t = 0; t < T; t++) kold[d * TMAX + t] = Kr[t * HS + d];
    for (int t = 0; t < T; t++)
        for (int d = 0; d < HS; d++) vold[t * HS + d] = Vr[t * HS + d];
}

static void run_new(int T, const float *base, int nreuse) {
    ag_init(&st, NH);
    for (int b = 0; b < T / AG_BLK; b++) {
        const float *blk = base + (long)(nreuse ? b % nreuse : b) * AG_BLKF;
        ag_block(&st, qs, blk, AG_BLK, NH);
    }
    ag_finish(out_new, &st, NH);
}

static void run_old(int T) {
    k_attention(out_old, NH * HS, q, NH * HS, kold, vold, TMAX, att, T - 1, NH, NH, HS, HS, 0, NH, 1);
}

static void report(const char *v, int T, uint64_t c) {
    const uint64_t hts = (uint64_t)NH * T;
    printf("AGQA %s T %d cycles %lu cyc_per_head_ts_x100 %lu kv_Bx100 %lu\n", v, T, (unsigned long)c,
           (unsigned long)(c * 100 / hts), (unsigned long)((uint64_t)T * 2 * HS * 4 * 100 / c));
}

#ifndef NO_REF
static double check(int T, const float *o) {
    double worst = 0;
    static double sc[TMAX];
    for (int h = 0; h < NH; h++) {
        double mx = -1e300;
        for (int t = 0; t < T; t++) {
            double s = 0;
            for (int d = 0; d < HS; d++) s += (double)q[h * HS + d] * Kr[t * HS + d];
            sc[t] = s / sqrt((double)HS);
            if (sc[t] > mx) mx = sc[t];
        }
        double sum = 0;
        for (int t = 0; t < T; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
        for (int d = 0; d < HS; d++) {
            double r = 0;
            for (int t = 0; t < T; t++) r += sc[t] * Vr[t * HS + d];
            r /= sum;
            double e = fabs(o[h * HS + d] - r) / (fabs(r) + 1e-3);
            if (e > worst) worst = e;
        }
    }
    return worst;
}
#endif

int main(void) {
    static const int Ts[] = {
#ifdef TLIST
        TLIST
#else
        64, 512, 2048
#endif
    };
    for (int i = 0; i < TMAX * HS; i++) { Kr[i] = frand() * 2; Vr[i] = frand(); }
    for (int i = 0; i < NH * HS; i++) { q[i] = frand() * 2; qs[i] = q[i] / sqrtf((float)HS); }
    int fails = 0;
    for (unsigned k = 0; k < sizeof Ts / sizeof Ts[0]; k++) {
        const int T = Ts[k];
        pack(T);
        uint64_t c0, c1;
#ifndef NO_REF
        run_new(T, blocks, 0);
        double en = check(T, out_new);
        run_old(T);
        double eo = check(T, out_old);
        printf("AGQA check T %d err_new %.3g err_old %.3g %s\n", T, en, eo, en < 1e-4 ? "PASS" : "FAIL");
        if (!(en < 1e-4)) fails++;
#endif
#ifndef NO_OLD
        run_old(T); c0 = rdcycle(); run_old(T); c1 = rdcycle(); report("OLD", T, c1 - c0);
#endif
        run_new(T, blocks, 0); c0 = rdcycle(); run_new(T, blocks, 0); c1 = rdcycle(); report("NEW", T, c1 - c0);
        float *tcm = (float *)TCM_BASE;
        for (int i = 0; i < 2 * AG_BLKF; i++) tcm[i] = blocks[i % (T / AG_BLK * AG_BLKF)];
        run_new(T, tcm, 2); c0 = rdcycle(); run_new(T, tcm, 2); c1 = rdcycle(); report("NEWTCM", T, c1 - c0);
    }
    printf("AGQA done fails %d\n", fails);
    return fails;
}
