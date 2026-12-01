// M6 S1 (plans/M6.md): the split-along-n packed matmul must be bit-identical to
// the unsplit pass: the slices continue one partial sum in group order.
//   bare (Spike, KERNELS=vme build): VME (B = 1 and B >= 2 paths) and the RVV GEMV,
//     split chunks (place_chunking order, k_matmul_q8_packed_sl) vs the unsplit
//     packed pass of the same kernel;
//   hosted (KERNELS=ref): the reference _sl over split chunks vs k_matmul_q8.
// Shapes: n in {2880, 4096} (GPT-OSS, split) and 288 (stories15M, unsplit); d
// with partial row blocks and partial row-block groups; B in {1, 2, 4}.
//   SPLIT <d> <n> <B> <kernel> ok|FAIL <mismatches>      SPLIT_DONE fails <k>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"
#include "place.h"
#include "blob.h"

#ifdef LLM_BARE
#include "kernels_pack.h"
#endif

void plat_exit(int c) { exit(c); }
#ifdef LLM_BARE
int par_hart(void) { return 0; }
#else
#include "stage.h"
#endif

static uint8_t arena[40u << 20] __attribute__((aligned(256)));
static size_t top;
static void *talloc(size_t n) {
    void *p = arena + top;
    top += (n + 255) & ~(size_t)255;
    if (top > sizeof arena) { printf("arena full\n"); exit(2); }
    return p;
}

static uint32_t lcg = 7;
static uint32_t rnd32(void) { lcg = lcg * 1664525u + 1013904223u; return lcg; }
static float rndf(void) { return (float)(rnd32() >> 8) / 8388608.0f; }

// Records for row blocks [rb0, rb1), groups [g0, g1) (kernels_pack.h format, ng = g1 - g0).
static size_t put_recs(uint8_t *dst, const int8_t *q, const float *s, int d, int n, int rb0, int rb1, int g0, int g1) {
    const int ng = n / 32, ngs = g1 - g0;
    const size_t rbb = BLOB_PK_RB_BYTES(ngs);
    memset(dst, 0, (size_t)(rb1 - rb0) * rbb);
    for (int rb = rb0; rb < rb1; rb++) {
        uint8_t *rec = dst + (size_t)(rb - rb0) * rbb;
        for (int g = g0; g < g1; g++)
            for (int r = 0; r < 32; r++) {
                int row = rb * 32 + r;
                if (row >= d) continue;
                ((float *)(rec + (size_t)ngs * 1024))[(g - g0) * 32 + r] = s[(size_t)row * ng + g];
                for (int k = 0; k < 32; k++)
                    ((int8_t *)rec)[((g - g0) * 32 + k) * 32 + r] = q[(size_t)row * n + g * 32 + k];
            }
    }
    return (size_t)(rb1 - rb0) * rbb;
}

static int fails;

static void one(int d, int n, int B) {
    const int ng = n / 32, nb = (d + 31) / 32;
    size_t mark = top;
    int8_t *q = talloc((size_t)d * n);
    float *s = talloc((size_t)d * ng * 4);
    for (size_t i = 0; i < (size_t)d * n; i++) q[i] = (int8_t)((int)(rnd32() >> 24) - 128);
    for (size_t i = 0; i < (size_t)d * ng; i++) s[i] = rndf() * 0.01f;
    QBuf x = { talloc((size_t)B * n), talloc((size_t)B * ng * 4) };
    for (size_t i = 0; i < (size_t)B * n; i++) x.q[i] = (int8_t)((int)(rnd32() >> 24) - 128);
    for (size_t i = 0; i < (size_t)B * ng; i++) x.s[i] = rndf();

    MatPlace g;
    place_chunking(&g, d, n);
    uint8_t *split = talloc(g.bytes);
    size_t off = 0;
    for (int c = 0; c < g.nchunks; c++) {
        int rb0 = place_chunk_row0(&g, c) / 32, rb1 = rb0 + g.P;
        if (rb1 > nb) rb1 = nb;
        int g0 = place_chunk_g0(&g, c);
        off += put_recs(split + off, q, s, d, n, rb0, rb1, g0, g0 + place_chunk_ngs(&g, c));
    }
    if (off != g.bytes) { printf("SPLIT layout size %lu != %lu\n", (unsigned long)off, (unsigned long)g.bytes); fails++; }

    float *want = talloc((size_t)B * d * 4), *got = talloc((size_t)B * d * 4);
    const char *kn[2] = { "vme", "rvv" };
#ifdef LLM_BARE
    uint8_t *whole = talloc((size_t)nb * BLOB_PK_RB_BYTES(ng));
    put_recs(whole, q, s, d, n, 0, nb, 0, ng);
    for (int kk = 0; kk < 2; kk++) {
        if (kk == 0) k_matmul_q8_packed(want, d, x, whole, n, d, B, 32);
        else {
            Packed p = { 0, whole, d, n, nb, ng, BLOB_PK_RB_BYTES(ng), 0, 0, 0 };
            gemv_rvv_packed(want, d, x, &p, 0, d, B);
        }
        memset(got, 0xff, (size_t)B * d * 4);
        off = 0;
        for (int c = 0; c < g.nchunks; c++) {
            const int g0 = place_chunk_g0(&g, c), r0 = place_chunk_row0(&g, c);
            if (kk == 0)
                k_matmul_q8_packed_sl(got + r0, d, x, split + off, n, g0, place_chunk_ngs(&g, c),
                                      place_chunk_rows(&g, c), B, 32, g0 > 0);
            else {
                const int ngs = place_chunk_ngs(&g, c), rows = place_chunk_rows(&g, c);
                Packed p = { 0, split + off, rows, n, (rows + 31) / 32, ngs, BLOB_PK_RB_BYTES(ngs), g0, ng, g0 > 0 };
                gemv_rvv_packed(got + r0, d, x, &p, 0, rows, B);
            }
            off += place_chunk_bytes(&g, c);
        }
#else
    for (int kk = 0; kk < 1; kk++) {
        QView w = { q, s };
        k_matmul_q8(want, d, x, w, n, 0, d, B, 32);
        memset(got, 0xff, (size_t)B * d * 4);
        stage_matmul_direct(&g, split, got, d, x, B, 32);
        kn[0] = "ref";
#endif
        int bad = 0;
        for (size_t i = 0; i < (size_t)B * d; i++) if (memcmp(&want[i], &got[i], 4)) bad++;
        if (bad) fails++;
        printf("SPLIT %d %d %d %s P=%d ns=%d nsl=%d %s %d\n", d, n, B, kn[kk], g.P, g.ns, g.nsl, bad ? "FAIL" : "ok", bad);
    }
    top = mark;
}

int main(void) {
    static const int shapes[][2] = { { 200, 2880 }, { 32, 2880 }, { 72, 4096 }, { 160, 2880 }, { 100, 288 } };
    static const int Bs[] = { 1, 2, 4 };
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++)
        for (unsigned j = 0; j < 3; j++) one(shapes[i][0], shapes[i][1], Bs[j]);
    printf("SPLIT_DONE fails %d\n", fails);
    return fails != 0;
}
