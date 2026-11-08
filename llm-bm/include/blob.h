// Weight blob format written by tools/pack_blob.py. Keep the two in sync.
#ifndef LLM_BLOB_H
#define LLM_BLOB_H

#include <stdint.h>

#define BLOB_MAGIC     0x314d424cu  // 'LBM1'
#define BLOB_VERSION   1u
#define BLOB_VERSION_PACKED 2u   // tools/pack_blob.py --packed (plans/M4.md S1)
#define BLOB_HDR_BYTES 16384u
#define BLOB_ALIGN     64u

typedef enum {
    T_RMS_ATT = 0, T_WQ = 1, T_WK = 2, T_WV = 3, T_WO = 4, T_RMS_FFN = 5,
    T_W1 = 6, T_W3 = 7, T_W2 = 8, T_RMS_FINAL = 9, T_TOK_EMB = 10, T_WCLS = 11,
    T_NKINDS
} TensorKind;

typedef struct {
    int32_t dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
} Config;

typedef struct {
    uint32_t magic, version;
    Config config;
    int32_t group_size, n_tensors, shared_classifier;
} BlobHeader;

// One tensor. For fp32 vectors (rmsnorm weights) q_* holds the fp32 data and
// s_* is zero. For Q8_0 matrices q_* is int8 (rows x cols, row-major) and s_*
// the fp32 group scales (rows*cols/group_size, row-major).
typedef struct {
    uint64_t kind, layer, rows, cols, q_off, q_bytes, s_off, s_bytes;
} BlobTensor;

// Version 2 entry: the v1 fields, then the packed form of a matmul weight
// (pk_*; q_* and s_* are then 0): ceil(rows/32) records of pk_rb_bytes each,
// back to back (layout: src/kernels_pack.h). Non-matmul tensors have pk_* = 0.
// In v2 the classifier always has its own (packed) T_WCLS entry.
// Record size for ng groups: ng KiB of int8, then ng*128 B of scales padded to
// a multiple of 256 B, so every record (and each int8 block) starts 256-byte
// aligned relative to the tensor (unaligned records cost B=1 VME 8.4 -> 5.9
// MAC/cycle in RTL: plans/M4.md results).
#define BLOB_PK_RB_BYTES(ng) ((size_t)(ng) * 1024 + (((size_t)(ng) * 128 + 255) & ~(size_t)255))
typedef struct {
    uint64_t kind, layer, rows, cols, q_off, q_bytes, s_off, s_bytes;
    uint64_t pk_off, pk_bytes, pk_rb_bytes, reserved;
} BlobTensor2;

// TP block (plans/M5.md T1): the last sizeof(BlobTP) bytes of the header. magic is
// BLOB_TP_MAGIC in a tools/pack_blob.py --tp shard, 0 otherwise. The header config
// then holds the LOCAL n_heads, n_kv_heads, hidden_dim and vocab_size (classifier rows).
#define BLOB_TP_MAGIC 0x31305054u   // 'TP01'
typedef struct {
    uint32_t magic;
    int32_t n_chips, rank, head_size, n_heads, n_kv_heads, hidden_dim, vocab_size;
    int32_t hidden_off, vocab_off, q_off;
} BlobTP;
#define BLOB_TP(blob) ((const BlobTP *)((const uint8_t *)(blob) + BLOB_HDR_BYTES - sizeof(BlobTP)))

#endif
