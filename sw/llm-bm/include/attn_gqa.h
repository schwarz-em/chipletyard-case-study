// GQA-shared decode attention over paged KV blocks (plans/LBA.md, Phase 0).
//
// KV is paged per (sequence, kv group) in blocks of AG_BLK timesteps. One block is
// AG_BLKB contiguous bytes, so one copy-engine transfer moves it (local or remote):
//   K^T [AG_HS][AG_BLK]  (row d holds timesteps 0..AG_BLK-1)
//   V   [AG_BLK][AG_HS]
// A partially filled block (nt < AG_BLK) keeps the same strides.
//
// The kernel keeps a flash-decoding partial state per q head of the group:
//   m (running max), l (running sum of exp), o[AG_HS] (unnormalized output).
// Partials over disjoint timestep ranges merge with ag_merge; ag_finish divides o by l.
// Each K/V block is read once for all kv_mul q heads of the group.
#ifndef ATTN_GQA_H
#define ATTN_GQA_H

#define AG_HS   64                       // head size
#define AG_BLK  64                       // timesteps per KV block
#define AG_MAXH 8                        // max q heads per kv group (kv_mul), multiple of 4
#define AG_BLKF (2 * AG_HS * AG_BLK)     // floats per block
#define AG_BLKB (AG_BLKF * 4)            // bytes per block (32 KiB)

typedef struct {
    float m[AG_MAXH];
    float l[AG_MAXH];
    float o[AG_MAXH * AG_HS];
} ag_state_t;

// Reset a state for nh q heads (m = -inf, l = 0, o = 0).
void ag_init(ag_state_t *s, int nh);

// Fold one block of nt (1..AG_BLK) timesteps into s. q is [nh][AG_HS], already
// scaled by 1/sqrt(AG_HS). nh is a multiple of 4, at most AG_MAXH.
void ag_block(ag_state_t *s, const float *q, const float *blk, int nt, int nh);

// a <- merge(a, b): both are partials over disjoint ranges for the same heads.
void ag_merge(ag_state_t *a, const ag_state_t *b, int nh);

// out[h][:] = o[h][:] / l[h]
void ag_finish(float *out, const ag_state_t *s, int nh);

#endif
