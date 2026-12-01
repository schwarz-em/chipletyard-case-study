// FPGA matmul self-check (M4 gate 5: the 15M VME runs give wrong wq outputs on
// the F2 4 MiB AGFI while the tiny-model metasim passed). Small ELF: random int8
// weights/activations generated on target, packed with kernels_pack, then
//   vme   k_matmul_q8 (VME matmul_b1), weights in DRAM
//   tcm   k_matmul_q8_packed on a TCM copy of the packed records
//   rvv   gemv_rvv_packed (RVV GEMV), weights in DRAM
// each run twice, compared against matmul_scalar. Shapes: tiny (64), 15M (288,
// 768) and a few in between, to find a shape threshold.
//   MM <rows> <n> <path> <rep> <PASS|FAIL> maxerr <e> ref <max|ref|> fnv <h> first <bits>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include "kernels.h"
#include "kernels_pack.h"
#include "stage.h"

void plat_exit(int c) { exit(c); }

#define MAXR 1024
#define MAXN 768
static int8_t wq_all[MAXR * MAXN + 64 * 16];
static int8_t *wq;              // per-shape offset into wq_all: the pack registry is keyed by the q pointer
static float ws[MAXR * MAXN / RB];
static int8_t xq[MAXN];
static float xs[MAXN / RB];
static float ref[MAXR], out[MAXR];
static uint8_t pk[(MAXR / RB) * BLOB_PK_RB_BYTES(MAXN / RB)] __attribute__((aligned(256)));
static uint32_t rs = 1;
static uint32_t rnd(void) { rs = rs * 1103515245u + 12345u; return rs >> 8; }

static uint32_t fnv(const void *p, size_t n) {
    const uint8_t *b = p; uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}

static int fails;
static void report(int rows, int n, const char *path, int rep) {
    float me = 0, mr = 0;
    for (int i = 0; i < rows; i++) {
        float e = fabsf(out[i] - ref[i]);
        if (!(e <= me)) me = e;                 // NaN-sticky
        if (fabsf(ref[i]) > mr) mr = fabsf(ref[i]);
    }
    int ok = me <= 1e-4f * mr;
    fails += !ok;
    uint32_t b0; memcpy(&b0, out, 4);
    printf("MM %d %d %s %d %s maxerr %e ref %e fnv %08x first %08x\n", rows, n, path, rep,
           ok ? "PASS" : "FAIL", (double)me, (double)mr, fnv(out, 4 * rows), b0);
}

static void one(int rows, int n, int id) {
    wq = wq_all + 64 * id;
    const int ng = n / RB;
    for (int i = 0; i < rows * n; i++) wq[i] = (int8_t)(rnd() & 0xff);
    for (int i = 0; i < rows * ng; i++) ws[i] = 0.001f + 0.0001f * (float)(rnd() & 63);
    for (int i = 0; i < n; i++) xq[i] = (int8_t)(rnd() & 0xff);
    for (int i = 0; i < ng; i++) xs[i] = 0.01f + 0.001f * (float)(rnd() & 63);
    QView w = { wq, ws };
    QBuf x = { xq, xs };
    matmul_scalar(ref, rows, x, w, n, 0, rows, 1, RB);
    kernels_pack(w, rows, n, RB, pk);   // new registry entry (fresh key wq)
    const Packed *p = find_packed(wq);
    size_t bytes = (size_t)p->nb * p->rb_bytes;
    for (int rep = 0; rep < 2; rep++) {
        memset(out, 0xff, sizeof out);
        k_matmul_q8(out, rows, x, w, n, 0, rows, 1, RB);
        report(rows, n, "vme", rep);
    }
    if (bytes <= TCM_BYTES) {
        memcpy((void *)TCM_BASE, p->base, bytes);
        for (int rep = 0; rep < 2; rep++) {
            memset(out, 0xff, sizeof out);
            k_matmul_q8_packed(out, rows, x, (const void *)TCM_BASE, n, rows, 1, RB);
            report(rows, n, "tcm", rep);
        }
    }
    for (int rep = 0; rep < 2; rep++) {
        memset(out, 0xff, sizeof out);
        gemv_rvv_packed(out, rows, x, p, 0, rows, 1);
        report(rows, n, "rvv", rep);
    }
}

int main(void) {
    printf("MM start\n");
    static const int shapes[][2] = {
        { 64, 64 }, { 128, 64 }, { 192, 64 }, { 64, 192 }, { 32, 288 }, { 128, 288 },
        { 288, 288 }, { 768, 288 }, { 288, 768 }, { 1024, 288 },
    };
#ifndef NSHAPES                         // metasim: -DNSHAPES=7 stops after 288 x 288
#define NSHAPES (sizeof shapes / sizeof shapes[0])
#endif
    for (unsigned i = 0; i < NSHAPES; i++) {
        one(shapes[i][0], shapes[i][1], (int)i);
    }
    printf("MM done fails %d\n", fails);
    return 0;
}
