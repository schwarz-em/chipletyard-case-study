// DLRM on BOOM (Linux) + Iris (bare metal): shared layouts and protocol (dlrm/PLAN.md).
//
// Data images (tools/dlrm_gen.py, mkimage format: 4096-B mkimage header, then payload):
//   BOOM: 'DLB1' container at DLRM_BOOM_IMG (above Linux mem=), +loadmem
//   Iris: 'DLI1' container at DATA_BASE (0x84000000), +loadmem
//
// Mailboxes (store remote, poll local; one 64-B line per flag; payload, fence, flag):
//   Iris DRAM  DLRM_IRIS_MBOX + 64*k   command line for slot k (written by BOOM)
//   BOOM DRAM  DLRM_BOOM_CARVE + DLRM_RESP_OFF(k)  response for slot k (written by Iris)
//   BOOM DRAM  DLRM_BOOM_CARVE + DLRM_SLOT_OFF(k)  transfer block for slot k (pulled by Iris)
// Pipelining: BOOM fills slot i%2, posts cmd i%2, then fills the other slot while Iris
// works; before refilling a slot it waits for that slot's previous response.
#ifndef DLRM_MBOX_H
#define DLRM_MBOX_H
#include <stdint.h>

#define DLRM_WINDOW      0x400000000ull       // D2D window per chip id (N8 map)
#define DLRM_BOOM_CHIP   1
#define DLRM_IRIS_CHIP   2
#define DLRM_IRIS_MBOX   0x83F00000ull        // Iris DRAM, below the Iris data image
#define DLRM_BOOM_IMG    0x110000000ull       // BOOM data image (Linux mem=2304M)
#define DLRM_BOOM_CARVE  0x17C000000ull       // BOOM carve-out (top 64 MiB)
#define DLRM_CARVE_BYTES (64ull << 20)
#define DLRM_NSLOT       2
#define DLRM_RESP_OFF(k) ((uint64_t)(k) * 8192u)
#define DLRM_SLOT_OFF(k) ((1ull << 20) + (uint64_t)(k) * (2ull << 20))
#define DLRM_SLOT_MAX    (2u << 20)
#define DLRM_MAX_B       256
#define DLRM_MAX_T       32
#define DLRM_MAX_L       8                    // MLP layers per stack
#define DLRM_GS          32

enum { DLRM_OP_PING = 1, DLRM_OP_BATCH = 2, DLRM_OP_EXIT = 3 };
enum { DLRM_OK = 0, DLRM_ERR = 1 };

typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) DlrmLine;

// Command line (one per slot). seq is written last, in its own 8 bytes of the same line:
// BOOM writes words 1..7, fences, then word 0.
typedef struct {
    volatile uint64_t seq;
    uint64_t op, batch, slot, boom_t_send, block_bytes, pad[2];
} __attribute__((aligned(64))) DlrmCmd;

// Response (one per slot): seq line, then the header and outputs.
typedef struct {
    uint64_t status, op, batch, slot;
    uint64_t t_seen;        // Iris mcycle when the command was seen
    uint64_t t_idle;        // Iris cycles idle since its previous response
    uint64_t t_pull, t_scrub, t_bot, t_top, t_work;   // Iris cycles
    uint64_t t_resp;        // Iris mcycle at response start
    uint64_t boom_t_send;   // echoed
    uint64_t layer[2 * DLRM_MAX_L];                   // per layer (matmul+bias+act+quant)
    uint64_t t_pull_hw;     // hart-1 mempress copy cycles (F2 bare build)
    uint64_t pad[2];
} DlrmRespHdr;                                        // 256 B
typedef struct {
    DlrmLine seq;
    DlrmRespHdr h;
    float logit[DLRM_MAX_B];
    float prob[DLRM_MAX_B];
} DlrmResp;

// ---- BOOM container 'DLB1' (payload offset 0 = the 4096-B container header)
#define DLB_MAGIC 0x31424C44u
typedef struct {
    uint32_t magic, version, cfg, n_tables, dim, lookups, m_den, batch, n_batches, row_bytes, d_bot, n_top, pad[4];
    uint64_t tables_off, idx_off, dense_off, ref_off;
    uint64_t rows[DLRM_MAX_T], toff[DLRM_MAX_T];
} DlbHdr;
// tables: rows x row_bytes, row = dim uint8, fp32 scale, fp32 bias (FBGEMM fused 8-bit rowwise)
// idx:    int32 [n_batches][n_tables][batch * lookups]
// dense:  fp32  [n_batches][batch][m_den]
// ref:    fp32 logitq [n_batches][batch], then fp32 probq [n_batches][batch]

// ---- Iris container 'DLI1'
#define DLI_MAGIC 0x31494C44u
typedef struct {
    uint32_t magic, version, cfg, n_bot, n_top, batch, m_den, d_bot, n_top_in, n_blocks, pad[6];
    uint64_t blocks_off, block_bytes;
} DliHdr;
typedef struct {
    uint32_t n_in, rows_pad, rows, relu;              // relu 0 = last layer (sigmoid)
    uint64_t pk_off, bias_off;                        // packed Q8_0 records, fp32 bias [rows_pad]
} DliLayer;

// ---- transfer block (dlrm_gen.py block_layout): offsets for batch B
typedef struct { uint64_t dq, ds, tq, ts, bytes; } DlrmBlock;
static inline uint64_t dlrm_a64(uint64_t n) { return (n + 63) & ~63ull; }
static inline DlrmBlock dlrm_block_layout(uint32_t B, uint32_t m_den, uint32_t n_top) {
    DlrmBlock o;
    o.dq = 0;
    o.ds = dlrm_a64(o.dq + (uint64_t)B * m_den);
    o.tq = dlrm_a64(o.ds + (uint64_t)B * (m_den / DLRM_GS) * 4);
    o.ts = dlrm_a64(o.tq + (uint64_t)B * n_top);
    o.bytes = dlrm_a64(o.ts + (uint64_t)B * (n_top / DLRM_GS) * 4);
    return o;
}

// round(v) (half away from zero) for |v| < 2^23 without the libm call: truncate, then
// the remainder v - t is exact, so the result is bit-identical to round().
static inline int32_t dlrm_round_away(float v) {
    int32_t t = (int32_t)v;
    const float f = v - (float)t;
    if (f >= 0.5f) t++;
    else if (f <= -0.5f) t--;
    return t;
}

// Q8_0 activation quantization, the exact kernels_ref.c k_quantize_q8 rule (scalar).
// Shared by BOOM (inputs) and the hosted builds. Needs <math.h>.
static inline void dlrm_quantize_row(int8_t *q, float *s, const float *x, int n) {
    for (int g = 0; g < n / DLRM_GS; g++) {
        float wmax = 0.0f;
        for (int i = 0; i < DLRM_GS; i++) {
            float v = fabsf(x[g * DLRM_GS + i]);
            if (v > wmax) wmax = v;
        }
        const float scale = wmax / 127.0f;
        s[g] = scale;
        if (scale == 0.0f) { for (int i = 0; i < DLRM_GS; i++) q[g * DLRM_GS + i] = 0; continue; }
        // Fast path, still bit-identical to round(x / scale): v' = x * (1/scale) is within
        // ~2e-5 of x / scale (|v| <= 127.5, a few ulp), so round-half-away of v' equals that
        // of the exact quotient unless v' is within 1e-4 of a half-integer; then divide.
        const float inv = 1.0f / scale;
        for (int i = 0; i < DLRM_GS; i++) {
            const float xv = x[g * DLRM_GS + i];
            float v = xv * inv;
            int32_t t = (int32_t)v;
            float f = v - (float)t;
            const float d = fabsf(fabsf(f) - 0.5f);
            if (d < 1e-4f) { v = xv / scale; t = (int32_t)v; f = v - (float)t; }
            t += (f >= 0.5f) - (f <= -0.5f);
            q[g * DLRM_GS + i] = (int8_t)t;
        }
    }
}
_Static_assert(sizeof(DlrmRespHdr) == 256, "response header is 256 B");
#endif
