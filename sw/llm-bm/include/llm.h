// llm-bm: bare-metal-shaped llama2.c int8 (Q8_0) decoder with static batching.
#ifndef LLM_H
#define LLM_H

#include <stddef.h>
#include <stdint.h>
#include "blob.h"
#include "kernels.h"
#include "place.h"

// Per-layer weights, bound to tensors in the blob. In a v2 (packed) blob the
// matmul QViews are empty; the weights are in Model.mats.
typedef struct {
    const float *rms_att, *rms_ffn;
    QView wq, wk, wv, wo, w1, w2, w3;
} LayerWeights;

// Matmul weights in forward() order: per layer wq wk wv wo w1 w3 w2, then the
// classifier (index MAT_ID(n_layers, 0)).
enum { M_WQ, M_WK, M_WV, M_WO, M_W1, M_W3, M_W2, M_PER_LAYER };
#define MAT_ID(l, k) ((l) * M_PER_LAYER + (k))

typedef struct {
    QView w;                   // v1 form (q == NULL in a v2 blob)
    const uint8_t *pk;         // v2 packed records, in chunk order (NULL in a v1 blob)
    size_t rb_bytes;           // bytes per packed 32-row block
    int d, n;                  // rows, cols
    MatPlace geo;              // chunking (place_chunking; v2 only), resident unused
} MatW;

typedef struct {
    Config c;
    int gs, head_size, kv_dim, kv_mul;
    int q_dim;                 // n_heads * head_size: dim, or this chip's heads under TP
    int tp_n, tp_rank;         // tensor parallelism (plans/M5.md): 1, 0 without
    int vocab_global, vocab_off;   // tok_emb rows; first classifier row of this chip
    const uint8_t *blob;
    const BlobHeader *hdr;
    const void *table;         // BlobTensor (v1) or BlobTensor2 (v2) entries
    int packed;                // blob v2
    LayerWeights *layers;      // [n_layers], carved from the arena
    MatW *mats;                // [n_mats], carved from the arena
    int n_mats;
    const float *rms_final;
    QView tok_emb, wcls;
} Model;

// Activations and KV cache for B sequences decoded in lockstep (every
// sequence is at the same position each step).
typedef struct {
    int B, seq_stride;         // seq_stride: KV-cache capacity in positions
    float *x, *xb, *xb2;       // [B][dim]
    float *hb, *hb2;           // [B][hidden_dim]
    QBuf xq, hq;               // [B][dim], [B][hidden_dim] (+ scales)
    float *q, *k, *v;          // [B][dim], [B][kv_dim], [B][kv_dim]
    float *att;                // [B][n_heads][seq_stride]
    float *logits;             // [B][vocab_size]
    float *key_cache;          // [n_layers][B][seq_stride * kv_dim], layout: k_kv_store
    float *value_cache;        // [n_layers][B][seq_stride][kv_dim]
} State;

// Simple bump allocator over caller-provided memory.
typedef struct {
    uint8_t *base;
    size_t size, used;
} Arena;

// Returns 0 on success, nonzero (and prints why) on a bad blob.
int model_bind(Model *m, const void *blob, Arena *a);
// Bytes of arena that state_init will need (plus model_bind's small table).
size_t state_bytes(const Model *m, int B, int seq_stride);
int state_init(State *s, const Model *m, Arena *a, int B, int seq_stride);

// One decode step at position `pos` for all B sequences: tokens[b] is the
// input token of sequence b. Logits land in s->logits [B][vocab_size].
void forward(const Model *m, State *s, const int *tokens, int pos);

void *arena_alloc(Arena *a, size_t bytes);

// Kernel weight preparation (kernels_pack) for every matmul weight; 0 bytes and
// a no-op for the reference kernels.
size_t model_pack_bytes(const Model *m);
void model_pack(const Model *m, Arena *a);

#endif
