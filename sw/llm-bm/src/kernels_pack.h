// Packed Q8_0 matmul weights shared by the RVV and VME kernels (plans/M3.md K2,
// M4 S1). 32-row blocks; one record of rb_bytes per block rb, records back to
// back (so P consecutive blocks are one contiguous range, a staging chunk):
//     q[g][k][r]  int8, ng x 32 x 32   (k-major: for VME directly the B operand)
//     s[g][r]     fp32, ng x 32        (the block's row scales)
//     (pad)       scales padded to a multiple of 256 B (BLOB_PK_RB_BYTES)
// Rows past d are zero. tools/pack_blob.py
// --packed writes the same records (blob v2).
#ifndef LLM_KERNELS_PACK_H
#define LLM_KERNELS_PACK_H
#include "kernels.h"

#define RB 32

// Physical row p of a packed (rb, g) block holds logical k = pack_k(p). The
// order is natural (identity): the VME kernel pairs k0, k0+2, k0+4, k0+6 on both
// operands (kernels_vme.c). Kept as a function so a layout change stays local.
static inline int pack_k(int p) { return p; }

#include "blob.h"
#define PK_RB_BYTES(ng) BLOB_PK_RB_BYTES(ng)

typedef struct {
    const int8_t *orig_q;               // registry key (v1 blobs packed on target)
    const uint8_t *base;                // record of block 0
    int d, n, nb, ng;
    size_t rb_bytes;
    // Split along n (k_matmul_q8_packed_sl): the records hold activation groups
    // [xg0, xg0 + ng) of xng per sequence (0: xng = ng); acc: add to out.
    int xg0, xng, acc;
} Packed;
static inline int pk_xng(const Packed *p) { return p->xng ? p->xng : p->ng; }

static inline const int8_t *pk_q(const Packed *p, int rb, int g) {
    return (const int8_t *)(p->base + (size_t)rb * p->rb_bytes) + (size_t)g * RB * RB;
}
static inline const float *pk_s(const Packed *p, int rb, int g) {
    return (const float *)(p->base + (size_t)rb * p->rb_bytes + (size_t)p->ng * RB * RB) + (size_t)g * RB;
}

const Packed *find_packed(const int8_t *q);
void matmul_scalar(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);
void k_vexp(float *o, const float *x, int n);   // fp32 vector exp (K3)
void k_matmul_q8_rvv(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);
void gemv_rvv_packed(float *out, int ldo, QBuf x, const Packed *p, int r0, int r1, int B);

#endif
