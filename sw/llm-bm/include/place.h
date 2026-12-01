// Scratchpad placement and the capacity knob (plans/M4.md S2, S4).
//
// Every matmul weight (MAT_ID order) is cut into staging chunks of P packed
// 32-row blocks: the largest P <= 4 whose chunk fits CHUNK_MAX; a row block
// bigger than CHUNK_MAX but at most CHUNK_SPLIT_RB is a chunk of its own
// (stories42M w2, 48.4 KiB). A row block bigger than CHUNK_SPLIT_RB (GPT-OSS:
// n = 2880 is 101 KiB, plans/M6.md S1) is split along n: chunk = P = min(4, nb)
// row blocks x a slice of ns groups, ns the largest with P slice records <=
// CHUNK_MAX. Chunk c is (row-block group c / nsl, slice c % nsl); each chunk
// holds its P records of the slice (record format of kernels_pack.h with ng =
// the slice's groups), chunks back to back in c order (tools/pack_blob.py and
// tools/pack_gptoss.py write the same order). Without a split, nsl = 1 and
// ns = ng: the M4 layout.
// Placement is a port of tools/perfmodel/mapping.py place() with policy
// small_first and kv_policy after_weights:
//   - shards = whole tensors, bytes = packed bytes (whole chunks);
//   - spill whole tensors in (bytes ascending, compute index descending) order
//     until the rest fits the capacity C; the last spilled tensor is split at
//     chunk granularity: its trailing chunks are spilled, as few as needed to
//     free the bytes Python would spill (so resident bytes never exceed C);
//   - the KV cache goes to the scratchpad if it fits in C after the weights
//     (as in Python: never once any weight is spilled), else HBM.
// tools/placement_check.py compares this with Python (gate 2).
#ifndef LLM_PLACE_H
#define LLM_PLACE_H
#include <stddef.h>
#include "blob.h"

#ifndef CHUNK_MAX
#define CHUNK_MAX (48u * 1024u)
#endif
#define CHUNK_P_MAX 4               // row blocks per chunk: one per VME tile
#ifndef CHUNK_SPLIT_RB
#define CHUNK_SPLIT_RB (64u * 1024u)  // larger row blocks are split along n
#endif

typedef struct {
    int d, n;                       // rows, cols
    int P, nb, nchunks;             // row blocks per chunk, row blocks, chunks
    int ng, ns, nsl;                // groups; groups per slice; slices (1: no split)
    size_t rb_bytes, bytes;         // per row block (all ng groups); whole tensor
    int resident;                   // chunks [0, resident) live in the scratchpad
    size_t spad_off;                // offset of chunk 0 in the scratchpad
} MatPlace;

typedef struct {
    MatPlace *mats;
    int n;
    size_t cap;                     // capacity C after clamping
    size_t weights, resident, spilled;
    size_t kv_bytes, kv_off;        // KV cache size; its offset in the scratchpad if kv_sp
    int kv_sp;
    size_t spad_used;               // resident weights + KV if kv_sp
    size_t chunk_max_bytes;         // largest chunk (= TCM slot size)
} Placement;

// Chunking of one d x n weight (group size 32).
void place_chunking(MatPlace *mp, int d, int n);
// Chunk c: first row, rows, first group, groups, bytes.
static inline int place_chunk_row0(const MatPlace *mp, int c) { return (c / mp->nsl) * mp->P * 32; }
static inline int place_chunk_rows(const MatPlace *mp, int c) {
    int r = mp->d - place_chunk_row0(mp, c);
    return r < mp->P * 32 ? r : mp->P * 32;
}
static inline int place_chunk_g0(const MatPlace *mp, int c) { return (c % mp->nsl) * mp->ns; }
static inline int place_chunk_ngs(const MatPlace *mp, int c) {
    int g = mp->ng - place_chunk_g0(mp, c);
    return g < mp->ns ? g : mp->ns;
}
static inline size_t place_chunk_bytes(const MatPlace *mp, int c) {
    int nbc = mp->nb - (c / mp->nsl) * mp->P;
    return (size_t)(nbc < mp->P ? nbc : mp->P) * BLOB_PK_RB_BYTES(place_chunk_ngs(mp, c));
}
// GPT-OSS (plans/M6.md D4): weights resident in priority order (order[0..n)
// = matmul ids, most valuable first) at chunk granularity until cap is used;
// the first weight that doesn't fit keeps its leading chunks that do. KV in HBM.
void place_priority(Placement *pl, size_t cap, const int *order);
// Fill resident/spad_off/kv_* from capacity cap (bytes) and the KV size.
void place_small_first(Placement *pl, size_t cap, size_t kv_bytes);

#endif
