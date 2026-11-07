// llm-bm: bare-metal-shaped llama2.c int8 (Q8_0) decoder with static batching.
#ifndef LLM_H
#define LLM_H

#include <stddef.h>
#include <stdint.h>
#include "blob.h"
#include "kernels.h"

// Per-layer weights, bound to tensors in the blob.
typedef struct {
    const float *rms_att, *rms_ffn;
    QView wq, wk, wv, wo, w1, w2, w3;
} LayerWeights;

typedef struct {
    Config c;
    int gs, head_size, kv_dim, kv_mul;
    const uint8_t *blob;
    const BlobHeader *hdr;
    const BlobTensor *table;
    LayerWeights *layers;      // [n_layers], carved from the arena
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
    float *key_cache;          // [n_layers][B][seq_stride][kv_dim]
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
