// Whole-model GPT-OSS container for one chip (plans/M7.md W1/W3; tools/pack_gptoss_model.py).
// Offsets are from the container start; every part is 4096-byte aligned.
#ifndef LLM_GPTOSS_MODEL_H
#define LLM_GPTOSS_MODEL_H
#include <stdint.h>

#define GOSM_MAGIC   0x4D534F47u   // 'GOSM'
#define GOSM_VERSION 1u
#define GOSM_MAXL    32

typedef struct {
    uint32_t magic, version;
    int32_t n_layers, tp_n, tp_rank, hidden, vocab, n_seq, n_tok, pos0, n_heads, n_kv_heads;
    int32_t reserved[6];
    uint64_t layer_off[GOSM_MAXL], layer_bytes[GOSM_MAXL];  // GOS layer images (this rank's shards)
    uint64_t cls_off, cls_bytes;                           // GOS classifier image (this rank's vocab rows)
    uint64_t emb_off;                                      // bf16 [vocab][hidden] (full table)
    uint64_t norm_off;                                     // f32 [hidden]
    uint64_t tok_off;                                      // i32 [n_seq][n_tok + 1]: tokens at pos0 ..
    uint64_t hf_off;                                       // i32 [n_seq][n_tok]: HF argmax at pos0 ..
    uint64_t total;
} GosmHeader;

#endif
