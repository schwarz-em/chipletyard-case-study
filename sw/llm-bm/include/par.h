// Two-hart split on one chiplet (plans/M3.md K4): hart 0 runs the decode loop
// and forks the second half of each matmul / attention call to hart 1 (one
// fork-join, i.e. one barrier, per op). Other ops stay on hart 0.
// Bare-metal builds with PAR=2; otherwise par_* call the kernels directly.
#ifndef LLM_PAR_H
#define LLM_PAR_H
#include "kernels.h"

void par_matmul(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);
void par_attention(float *xb, int ldx, const float *q, int ldq,
                   const float *kcache, const float *vcache, int seq_stride,
                   float *att, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                   int h0, int h1, int B);
// Calling hart's id (0 on hosted builds); kernels use it for per-hart scratch.
int par_hart(void);

#endif
