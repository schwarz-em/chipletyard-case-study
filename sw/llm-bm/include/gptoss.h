// GPT-OSS single-layer image and forward pass (plans/M6.md S2, S3).
//
// Image (tools/pack_gptoss.py; all little-endian):
//   [0, GOS_HDR_BYTES)  GosHeader, then n_tensors BlobTensor2 entries (blob.h)
//   [GOS_HDR_BYTES, ..) tensor data, 256-byte aligned segments
// Matmul weights are Q8_0 packed records in chunk order (place.h, kernels_pack.h);
// vectors and activations are fp32 in q_off/q_bytes. Tensor `layer` field: the
// expert id for expert tensors, the window index for activation dumps, else 0.
// Expert matmuls: gate_up has the gate rows first, then the up rows (the
// checkpoint interleaves them; the packer de-interleaves rows and bias).
//
// A classifier image (kind GOS_CLS) holds only GT_WCLS and GT_CLS_X.
#ifndef LLM_GPTOSS_H
#define LLM_GPTOSS_H
#include <stdint.h>
#include "blob.h"
#include "kernels.h"
#include "place.h"

#define GOS_MAGIC     0x31534f47u   // 'GOS1'
#define GOS_VERSION   1u
#define GOS_HDR_BYTES 65536u
#define GOS_MAX_WIN   4
#define GOS_MAX_E     128
#define GOS_MAX_B     4

enum { GOS_LAYER = 0, GOS_CLS = 1 };

typedef enum {
    GT_RMS_ATT = 0, GT_WQ, GT_BQ, GT_WK, GT_BK, GT_WV, GT_BV, GT_WO, GT_BO, GT_SINKS,
    GT_RMS_FFN, GT_WR, GT_BR, GT_GU, GT_BGU, GT_DN, GT_BDN, GT_INV_FREQ, GT_EXPERT_ORDER,
    GT_X_IN, GT_K_DUMP, GT_V_DUMP, GT_WCLS, GT_CLS_X, GT_NKINDS
} GosKind;

typedef struct {
    uint32_t magic, version;
    int32_t kind;                       // GOS_LAYER or GOS_CLS
    int32_t layer, sliding_window;      // model layer index; 0 = full attention
    int32_t hidden, n_heads, n_kv_heads, head_dim, n_experts, top_k, inter, vocab;
    int32_t gs;
    float rms_eps, swiglu_limit, swiglu_alpha, rope_attn_scale;
    int32_t n_tensors;
    // activation dumps: n_seq sequences, n_win windows; window w times n_tok
    // tokens at positions win_pos[w] .. + n_tok - 1, with K/V for 0 .. win_pos[w] - 1
    int32_t n_seq, n_tok, n_win, win_pos[GOS_MAX_WIN];
    // tensor parallelism (plans/M6.md D6): local heads / intermediate of this rank
    int32_t tp_n, tp_rank, q_head_off, kv_head_off, inter_off, vocab_off;
    int32_t reserved[16];
} GosHeader;

// Matmul ids (staging / placement order of tensors in the image)
enum { GM_WQ, GM_WK, GM_WV, GM_WO, GM_WR, GM_EXPERT0 };
#define GM_GU(e) (GM_EXPERT0 + 2 * (e))
#define GM_DN(e) (GM_EXPERT0 + 2 * (e) + 1)
#define GM_N(E)  (GM_EXPERT0 + 2 * (E))

typedef struct {
    const uint8_t *pk;
    int d, n;
    MatPlace geo;
} GosMat;

typedef struct {
    const GosHeader *h;
    const uint8_t *img;
    int q_dim, kv_dim, kv_mul;
    const float *rms_att, *bq, *bk, *bv, *bo, *sinks, *rms_ffn, *br, *inv_freq;
    const float *bgu[GOS_MAX_E], *bdn[GOS_MAX_E];
    const int32_t *expert_order;        // hottest first (S4 dump statistics)
    GosMat mats[GM_EXPERT0 + 2 * GOS_MAX_E];
    int n_mats;
    const float *x_in[GOS_MAX_WIN], *k_dump[GOS_MAX_WIN], *v_dump[GOS_MAX_WIN];
    const float *cls_x;                 // classifier image: [n_seq * n_tok][hidden]
} GosModel;

enum { ROUTE_MODEL = 0, ROUTE_FIXED = 1, ROUTE_UNIFORM = 2 };
enum { ONLY_ALL = 0, ONLY_ATTN = 1, ONLY_EXPERT = 2 };

typedef struct {
    int B, S;                           // batch; KV capacity (positions)
    float *x, *xb, *xb2, *q, *k, *v, *att, *moe, *hb, *hact, *y, *rlog;
    QBuf xq, aq, hq;                    // [B][hidden], [B][q_dim], [B][inter]
    float *kc, *vc;                     // [B][S * kv_dim] (layout: k_kv_store)
    int ids[GOS_MAX_B][8];              // chosen experts per sequence (top_k <= 8)
    float gates[GOS_MAX_B][8];
    int route, only;                    // ROUTE_*, ONLY_*
    uint64_t rng;
    float rope_cos[64], rope_sin[64];
} GosState;

int gos_bind(GosModel *m, const void *img);
size_t gos_state_bytes(const GosModel *m, int B, int S);
struct Arena;
// One decode step of the layer at position pos: s->x [B][hidden] in, out in place.
void gos_layer(const GosModel *m, GosState *s, int pos);
// Classifier: logits [B][vocab] = Wcls * x (x already final-normed).
void gos_cls(const GosModel *m, GosState *s, const float *x, float *logits);

// Matmul dispatch for GPT-OSS weights (staged builds: from the TCM slots).
void gos_matmul(const GosModel *m, int id, float *out, int ldo, QBuf x, int B);

#endif
