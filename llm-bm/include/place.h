// Scratchpad placement and the capacity knob (plans/M4.md S2, S4).
//
// Every matmul weight (MAT_ID order) is cut into staging chunks of P packed
// 32-row blocks: the largest P <= 4 whose chunk fits CHUNK_MAX; a row block
// bigger than CHUNK_MAX is a chunk of its own (stories42M w2, 48.4 KiB).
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

#ifndef CHUNK_MAX
#define CHUNK_MAX (48u * 1024u)
#endif
#define CHUNK_P_MAX 4               // row blocks per chunk: one per VME tile

typedef struct {
    int d, n;                       // rows, cols
    int P, nb, nchunks;             // row blocks per chunk, row blocks, chunks
    size_t rb_bytes, bytes;         // per row block; whole tensor (nb * rb_bytes)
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
static inline int place_chunk_rows(const MatPlace *mp, int c) {
    int r = mp->d - c * mp->P * 32;
    return r < mp->P * 32 ? r : mp->P * 32;
}
static inline size_t place_chunk_bytes(const MatPlace *mp, int c) {
    int nbc = mp->nb - c * mp->P;
    return (size_t)(nbc < mp->P ? nbc : mp->P) * mp->rb_bytes;
}
// Fill resident/spad_off/kv_* from capacity cap (bytes) and the KV size.
void place_small_first(Placement *pl, size_t cap, size_t kv_bytes);

#endif
