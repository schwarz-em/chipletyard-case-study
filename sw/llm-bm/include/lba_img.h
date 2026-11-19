// LBA Phase 2 per-chip data image (plans/LBA.md; written by tools/pack_lba.py).
//
// One image per chip, loaded at LBA_IMG_BASE. It holds this chip's experts (frequency
// placement, 4 per layer) for every studied layer, in the split-friendly layout below, plus
// the replayed decode steps (routing and quantized MoE inputs) and host reference outputs.
//
// Expert layout (intermediate units in NS slices of SU = 192 units = 6 groups):
//   gu: for slice s, its 2*SU rows (gate rows of s, then up rows of s) as 12 row blocks; per
//       row block the H/32 groups in GU_SLG-group records (k_matmul_q8_packed_sl), one record
//       per chunk. Chunk j of slice s: row block j / GU_NSL, groups (j % GU_NSL) * GU_SLG.
//   dn: for slice s, the 90 row blocks (H rows) restricted to s's 6 input groups, DN_P
//       records per chunk (consecutive row blocks; one kernel call per chunk).
//   bgu: fp32 [NS][2*SU] in the same gate/up-per-slice order; bdn: fp32 [H].
// A row split is a slice range [s0, s1): its gu chunks and dn chunks are each contiguous.
//
// Steps: for (layer li, batch bi, step si) a block with kv[E] tokens per expert, tok[E][KMAX]
// (indices into the B tokens, ascending), then the B tokens' Q8 inputs xq_q [B][H] int8 and
// xq_s [B][H/32] fp32. ref[li][bi][si][le] is the host output y [k][H] fp32 of local expert le
// (bias included), or 0 when the expert has no tokens in that step.
#ifndef LBA_IMG_H
#define LBA_IMG_H
#include <stdint.h>

#define LBA_MAGIC   0x3141424CU            // "LBA1"
#define LBA_VERSION 1
#define LBA_MAXL    4
#define LBA_MAXB    4
#define LBA_MAXS    16
#define LBA_E       32
#define LBA_EPC     4                      // experts per chip
#define LBA_KMAX    16

typedef struct {
    uint32_t magic, version, H, I, NS, SU, nl, nb, nsteps, gu_slg, dn_p, chunk_bytes;
    uint32_t gu_chunks_per_slice, dn_chunks_per_slice, chip, nchip;
    uint32_t layers[LBA_MAXL], Bs[LBA_MAXB];
    uint8_t place[LBA_MAXL][LBA_E];        // owning chip (0-based rank) of each expert
    uint8_t local[LBA_MAXL][LBA_E];        // its index on that chip
    uint8_t mine[LBA_MAXL][LBA_EPC];       // this chip's experts
    uint64_t exp_stride, w_off, b_off, b_stride;
    uint64_t act[LBA_MAXL][LBA_MAXB][LBA_MAXS];
    uint64_t ref[LBA_MAXL][LBA_MAXB][LBA_MAXS][LBA_EPC];
} lba_hdr_t;

#define LBA_ACT_KV      0                  // uint8 kv[32]
#define LBA_ACT_TOK     64                 // uint8 tok[32][16]
#define LBA_ACT_XQ      1024               // int8 xq_q[B][H], then fp32 xq_s[B][H/32] (256-B aligned)

#endif
