// Unstaged packed matmul over split chunks (plans/M6.md S1), shared by llm and gptoss.
#include "stage.h"

void chunk_matmul(const MatPlace *g, int c, const void *src, float *out, int ldo, QBuf x, int B, int gs) {
    const int g0 = place_chunk_g0(g, c);
    k_matmul_q8_packed_sl(out + place_chunk_row0(g, c), ldo, x, src, g->n, g0, place_chunk_ngs(g, c),
                          place_chunk_rows(g, c), B, gs, g0 > 0);
}

void stage_matmul_direct(const MatPlace *g, const uint8_t *pk, float *out, int ldo, QBuf x, int B, int gs) {
    size_t off = 0;
    for (int c = 0; c < g->nchunks; c++) {
        chunk_matmul(g, c, pk + off, out, ldo, x, B, gs);
        off += place_chunk_bytes(g, c);
    }
}
