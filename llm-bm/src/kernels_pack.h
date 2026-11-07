// Packed Q8_0 matmul weights shared by the RVV and VME kernels (plans/M3.md K2).
// Layout (kernels_rvv.c): 32-row blocks; per (block rb, group g) the int8
// weights k-major, q[rb][g][k][r], then the block's row scales s[rb][g][r].
// For VME that k-major block is directly the B operand (rows k, 32 columns).
#ifndef LLM_KERNELS_PACK_H
#define LLM_KERNELS_PACK_H
#include "kernels.h"

#define RB 32

typedef struct {
    const int8_t *orig_q;
    const int8_t *q;
    const float *s;
    int d, n, nb, ng;
} Packed;

const Packed *find_packed(const int8_t *q);
void matmul_scalar(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);
void k_matmul_q8_rvv(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);

#endif
