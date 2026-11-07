// Kernel interface for llm-bm.
//
// Every op takes explicit pointers, strides, a batch count B and (where it
// matters for tensor parallelism) a row or head range. No globals. Later
// milestones swap Saturn/OPU implementations in behind these signatures.
//
// Batched activations are row-major [B][ld]: sequence b's vector starts at
// base + b*ld.
//
// Bit-exactness contract: for each sequence, every kernel must perform the
// same floating-point operations in the same order as upstream runq.c's
// batch-1 code. Integer work (int8 dot products within a group) may be
// reordered freely, since it is exact.
#ifndef LLM_KERNELS_H
#define LLM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

// Q8_0 tensor view: int8 values plus one fp32 scale per group of `gs`.
typedef struct {
    const int8_t *q;
    const float *s;
} QView;

// Mutable Q8_0 activation buffer for B sequences of n elements:
// q is [B][n], s is [B][n/gs].
typedef struct {
    int8_t *q;
    float *s;
} QBuf;

// out[b*ldo + i] = sum over groups of (W row i) . (x_b), for i in [r0, r1).
// W is (d, n) row-major Q8_0; x is B quantized vectors of length n.
void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);

// Quantize B vectors x[b*ldx .. +n) into xq (per-sequence scales).
void k_quantize_q8(QBuf xq, const float *x, int ldx, int n, int B, int gs);

// Dequantize row `token` of the Q8_0 embedding table into x (length dim).
void k_embed(float *x, QView emb, int token, int dim, int gs);

// o_b = rmsnorm(x_b) * weight. o may alias x.
void k_rmsnorm(float *o, const float *x, const float *weight, int ld, int n, int B);

// Rotate q (length dim) and k (length kv_dim) of each sequence in place.
void k_rope(float *q, int ldq, float *k, int ldk, int dim, int kv_dim, int head_size, int pos, int B);

// Multi-head attention at position `pos` over heads [h0, h1).
// kcache/vcache for this layer are [B][seq_stride][kv_dim]; att is a scratch
// buffer of at least B*n_heads*seq_stride floats. Output to xb [B][ldx].
void k_attention(float *xb, int ldx, const float *q, int ldq,
                 const float *kcache, const float *vcache, int seq_stride,
                 float *att, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                 int h0, int h1, int B);

// hb_b[i] = silu(hb_b[i]) * hb2_b[i]
void k_swiglu(float *hb, const float *hb2, int ld, int n, int B);

// x_b[i] += y_b[i]
void k_residual_add(float *x, const float *y, int ld, int n, int B);

// Index of the first maximum (upstream sample_argmax semantics).
int k_argmax(const float *x, int n);

// One-time weight preparation for the fast kernels (plans/M3.md), e.g. the RVV
// GEMV's repacked layout. Called once per Q8_0 matrix (d rows, n columns) after
// model_bind; buf has kernels_pack_bytes(d, n, gs) bytes, 64-byte aligned.
// The reference kernels need none: 0 bytes, no-op.
size_t kernels_pack_bytes(int d, int n, int gs);
void kernels_pack(QView w, int d, int n, int gs, void *buf);

#endif
