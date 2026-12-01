// Iris side of the DLRM case study (dlrm/PLAN.md): the dense MLPs of DLRM on llm-bm's
// Q8_0 kernels. BOOM (Linux) gathers and pools embeddings, quantizes each batch's dense
// and pooled inputs into a transfer block in its DRAM, and posts a command; Iris pulls
// the block, runs bottom MLP -> cat -> top MLP -> sigmoid, and writes the logits and
// probabilities back to BOOM.
//
// Builds (Makefile):
//   hosted shm    dlrm_fw-shm <iris.img> <boom_carve file> <iris_mbox file>   (with boom/dlrm_agent -s)
//   script        DLRM_SCRIPT: no BOOM; the transfer blocks come from iris.img (dlrm_gen --script K);
//                 prints LOGITS lines (tools/dlrm_check.py compares with ref.npz). Hosted or bare (Spike).
//   bare          LLM_BARE: F2. Image at DATA_BASE (+loadmem-bin), weights copied to the scratchpad.
//
// Vector/scalar rules (memory: Saturn vstore vs scalar L1): the vector unit bypasses hart 0's
// L1 and does not invalidate it. Every vector-written buffer is scalar-read at most once per
// batch, after its vector write, and l1_scrub() runs between batches (after compute, before
// the next pull): it writes back the scalar-dirty lines (the bottom-output scales stored into
// the pull buffer) and evicts every stale line, so the next batch's scalar reads miss to L2.
// Bias+ReLU is RVV (vector read of the vector-written matmul output).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"
#include "platform.h"
#include "dlrm_mbox.h"

#if defined(LLM_BARE) && !defined(DLRM_SCRIPT)
#define CHIP_ID DLRM_IRIS_CHIP
#define NCHIP 2
#define IRIS_MAP_N8
#include "d2d.h"
#endif

#if defined(__riscv) && defined(KVME)
#include <riscv_vector.h>
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")
#elif defined(__riscv)
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")
#else
#define FENCE() __sync_synchronize()
#endif

static inline uint64_t mcycle(void) { return plat_cycles(); }

#ifndef DATA_BASE
#define DATA_BASE 0x84000000UL
#endif
#ifdef LLM_BARE
#ifndef SPAD_BASE
#define SPAD_BASE 0x40000000UL               // IRIS_MAP_N8 scratchpad (16 MiB on the q8 image)
#endif
#ifndef SCRUB_BASE
#define SCRUB_BASE 0xC0000000UL              // 256 KiB of DRAM read by l1_scrub (llm-bm expert_rate.c)
#endif
#endif

#define TE 32                                // kernel rows per call (kernels_vme MAX_BV)

typedef struct {
    const DliLayer *L;
    const uint8_t *pk;                       // packed records (scratchpad on bare)
    const float *bias;                       // fp32 [rows_pad] (DRAM image; never vector-written)
} Layer;

static const DliHdr *H;
static const uint8_t *img;                   // container base
static Layer lay[2 * DLRM_MAX_L];
static int nlay;
static DlrmBlock BL;
static uint8_t *pullbuf;                     // this batch's transfer block (local copy)
static float *act_f;                         // fp32 matmul output [TE][max rows_pad]
static int8_t *act_q[2];                     // Q8_0 activations, ping-pong [B][max dim]
static float *act_s[2];
static float logit[DLRM_MAX_B], prob[DLRM_MAX_B];
static uint64_t t_layer[2 * DLRM_MAX_L];
static int max_rows, max_in;

// ------------------------------------------------------------------ helpers
static void l1_scrub(void) {
#ifdef LLM_BARE
    uint64_t acc = 0;
    for (size_t j = 0; j < (256u << 10) / 8; j += 8) acc += ((volatile uint64_t *)SCRUB_BASE)[j];
    __asm__ volatile("" :: "r"(acc));
    FENCE();
#endif
}

// y[b][i] = max(y[b][i] + bias[i], 0) for b < nb, i < rows (ld = row stride)
static void bias_relu(float *y, int ld, const float *bias, int rows, int nb, int relu) {
#if defined(__riscv) && defined(KVME)
    for (int b = 0; b < nb; b++) {
        float *r = y + (long)b * ld;
        for (int i = 0; i < rows;) {
            size_t vl = __riscv_vsetvl_e32m8(rows - i);
            vfloat32m8_t v = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(r + i, vl),
                                                     __riscv_vle32_v_f32m8(bias + i, vl), vl);
            if (relu) v = __riscv_vfmax_vf_f32m8(v, 0.0f, vl);
            __riscv_vse32_v_f32m8(r + i, v, vl);
            i += vl;
        }
    }
#else
    for (int b = 0; b < nb; b++)
        for (int i = 0; i < rows; i++) {
            float v = y[(long)b * ld + i] + bias[i];
            if (relu && v < 0.0f) v = 0.0f;
            y[(long)b * ld + i] = v;
        }
#endif
}

static void copy_in(void *dst, const void *src, size_t n) {
#if defined(LLM_BARE) && !defined(DLRM_SCRIPT)
    d2d_vcopy((uintptr_t)dst, (uintptr_t)src, n);
#elif defined(LLM_BARE) && defined(__riscv_vector)
    for (size_t w = n / 4; w;) {             // RVV copy (same as d2d_vcopy)
        size_t vl;
        __asm__ volatile("vsetvli %0, %1, e32, m8, ta, ma\n\tvle32.v v0, (%2)\n\tvse32.v v0, (%3)\n\t"
                         : "=&r"(vl) : "r"(w), "r"(src), "r"(dst) : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
        w -= vl; src = (const uint8_t *)src + vl * 4; dst = (uint8_t *)dst + vl * 4;
    }
#else
    memcpy(dst, src, n);
#endif
}

// ------------------------------------------------------------------ pull engine
// F2 (bare, BOOM-driven): hart 1 drives the mempress RoCC copy engine, as in
// sram-vs-bw-study/hetero-boom/fw/d0a_pull.c (D0(a): 11 B/cycle from BOOM's DRAM at
// 64-256 KiB vs 1.1 B/cycle for hart-0 vector loads). Mailbox: line 0 hart 0 only,
// line 1 hart 1 only. Spike and hosted builds copy with vector loads / memcpy.
#if defined(LLM_BARE) && !defined(DLRM_SCRIPT) && !defined(DLRM_NO_MEMPRESS)
#define DLRM_MEMPRESS 1
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
typedef struct {
    volatile uint64_t req, dst, src, n, quit;
    uint64_t pad0[3];
    volatile uint64_t done, cyc, state;
    uint64_t pad1[5];
} Mailbox;
_Static_assert(sizeof(Mailbox) == 128, "two 64-B lines");
static Mailbox mb __attribute__((aligned(64)));
static void mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    FENCE();
}
static void hart1(void) {
    uint64_t seen = 0;
    mb.state = 1;
    while (!mb.quit) {
        uint64_t r = mb.req;
        if (r == seen) continue;
        FENCE();
        uint64_t t0 = mcycle();
        mempress_copy(mb.dst, mb.src, mb.n);
        mb.cyc = mcycle() - t0;
        seen = r;
        FENCE();
        mb.done = r;
        FENCE();
    }
    for (;;) __asm__ volatile("wfi");
}
void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}
static uint64_t pull(void *dst, const void *src, size_t n) {      // returns hart 1's copy cycles
    mb.dst = (uint64_t)(uintptr_t)dst; mb.src = (uint64_t)(uintptr_t)src; mb.n = n;
    FENCE();
    const uint64_t r = mb.req + 1;
    mb.req = r;
    FENCE();
    while (mb.done != r) ;
    FENCE();
    return mb.cyc;
}
#endif

// ------------------------------------------------------------------ setup
static int setup(const uint8_t *base, uint8_t *arena, size_t arena_bytes) {
    img = base;
    H = (const DliHdr *)img;
    if (H->magic != DLI_MAGIC) { printf("dlrm_fw: bad Iris image magic %08x\n", H->magic); return 1; }
    nlay = (int)(H->n_bot + H->n_top);
    const DliLayer *L = (const DliLayer *)(img + sizeof(DliHdr));
    BL = dlrm_block_layout(H->batch, H->m_den, H->n_top_in);
    if (BL.bytes != H->block_bytes) { printf("dlrm_fw: block layout mismatch %lu %lu\n", (unsigned long)BL.bytes, (unsigned long)H->block_bytes); return 1; }
    size_t off = 0;
    max_rows = TE; max_in = (int)H->n_top_in;
    for (int k = 0; k < nlay; k++) {
        const size_t pkb = (size_t)(L[k].rows_pad / 32) * (L[k].n_in * 32 + ((L[k].n_in / 32 * 128 + 255) & ~255u));
        uint8_t *dst = arena + off;
        copy_in(dst, img + L[k].pk_off, pkb);                    // weights -> scratchpad
        lay[k].L = &L[k]; lay[k].pk = dst; lay[k].bias = (const float *)(img + L[k].bias_off);
        off += (pkb + 4095) & ~(size_t)4095;
        if ((int)L[k].rows_pad > max_rows) max_rows = (int)L[k].rows_pad;
        if ((int)L[k].n_in > max_in) max_in = (int)L[k].n_in;
    }
    pullbuf = arena + off; off += (BL.bytes + 4095) & ~(size_t)4095;
    const int B = (int)H->batch;
    const int md = max_rows > max_in ? max_rows : max_in;
    // activation buffers in the arena too (libgloss's heap is small)
    act_f = (float *)(arena + off); off += ((size_t)TE * max_rows * 4 + 4095) & ~(size_t)4095;
    for (int i = 0; i < 2; i++) {
        act_q[i] = (int8_t *)(arena + off); off += ((size_t)B * md + 4095) & ~(size_t)4095;
        act_s[i] = (float *)(arena + off); off += ((size_t)B * md / 32 * 4 + 4095) & ~(size_t)4095;
    }
    if (off > arena_bytes) { printf("dlrm_fw: arena too small (%lu > %lu)\n", (unsigned long)off, (unsigned long)arena_bytes); return 1; }
    printf("dlrm_fw: cfg rm%u layers %d+%d batch %u m_den %u n_top %u block %lu weights %lu B\n", H->cfg, H->n_bot,
           H->n_top, H->batch, H->m_den, H->n_top_in, (unsigned long)BL.bytes, (unsigned long)(pullbuf - arena));
    return 0;
}

// ------------------------------------------------------------------ one batch
// Input: pullbuf holds the transfer block. Output: logit[], prob[], t_layer[].
static void run_batch(void) {
    const int B = (int)H->batch, nbot = (int)H->n_bot;
    int8_t *tq = (int8_t *)(pullbuf + BL.tq);
    float *ts = (float *)(pullbuf + BL.ts);
    const int ntop = (int)H->n_top_in, ngt = ntop / 32;
    int cur = 0;                                     // act buffer holding this layer's input
    for (int k = 0; k < nlay; k++) {
        const uint64_t t0 = mcycle();
        const DliLayer *L = lay[k].L;
        const int last = k == nlay - 1, rows = (int)L->rows, n = (int)L->n_in;
        int8_t *xq; float *xs;
        if (k == 0) { xq = (int8_t *)(pullbuf + BL.dq); xs = (float *)(pullbuf + BL.ds); }
        else if (k == nbot) { xq = tq; xs = ts; }
        else { xq = act_q[cur]; xs = act_s[cur]; }
        int8_t *oq = act_q[cur ^ 1]; float *os = act_s[cur ^ 1];
        for (int b0 = 0; b0 < B; b0 += TE) {
            const int nb = B - b0 < TE ? B - b0 : TE;
            QBuf x = { xq + (size_t)b0 * n, xs + (size_t)b0 * (n / 32) };
            k_matmul_q8_packed(act_f, max_rows, x, lay[k].pk, n, (int)L->rows_pad, nb, 32);
            bias_relu(act_f, max_rows, lay[k].bias, rows, nb, (int)L->relu);
            if (last) {
                for (int b = 0; b < nb; b++) {          // scalar read once, after the vector write
                    const float z = act_f[(size_t)b * max_rows];
                    logit[b0 + b] = z;
                    prob[b0 + b] = 1.0f / (1.0f + expf(-z));
                }
            } else if (k == nbot - 1) {                 // bottom output -> the top input's slots
                for (int b = 0; b < nb; b++) {
                    QBuf d = { tq + (size_t)(b0 + b) * ntop, ts + (size_t)(b0 + b) * ngt };
                    k_quantize_q8(d, act_f + (size_t)b * max_rows, max_rows, rows, 1, 32);
                }
            } else {
                QBuf d = { oq + (size_t)b0 * rows, os + (size_t)b0 * (rows / 32) };
                k_quantize_q8(d, act_f, max_rows, rows, nb, 32);
            }
        }
        if (!last && k != nbot - 1) cur ^= 1;
        t_layer[k] = mcycle() - t0;
    }
}

#ifdef DLRM_SCRIPT
// ------------------------------------------------------------------ script mode
int main(int argc, char **argv) {
#ifdef LLM_BARE
    (void)argc; (void)argv;
    const uint8_t *base = (const uint8_t *)DATA_BASE + 4096;
    uint8_t *arena = (uint8_t *)SPAD_BASE;
    const size_t arena_bytes = 16u << 20;
#else
    if (argc < 2) { printf("usage: dlrm_fw-script <iris.img>\n"); return 1; }
    const uint8_t *base = (const uint8_t *)plat_load_blob(argv[1]) + 4096;
    const size_t arena_bytes = 64u << 20;
    uint8_t *arena = malloc(arena_bytes);
#endif
    if (setup(base, arena, arena_bytes)) return 1;
    for (uint32_t i = 0; i < H->n_blocks; i++) {
        const uint64_t t0 = mcycle();
        copy_in(pullbuf, img + H->blocks_off + (size_t)i * H->block_bytes, BL.bytes);
        const uint64_t t1 = mcycle();
        run_batch();
        const uint64_t t2 = mcycle();
        l1_scrub();
        const uint64_t t3 = mcycle();
        printf("BATCH %u pull %lu compute %lu scrub %lu layers", i, (unsigned long)(t1 - t0), (unsigned long)(t2 - t1),
               (unsigned long)(t3 - t2));
        for (int k = 0; k < nlay; k++) printf(" %lu", (unsigned long)t_layer[k]);
        printf("\nLOGITS %u", i);
        for (uint32_t b = 0; b < H->batch; b++) { uint32_t u; memcpy(&u, &logit[b], 4); printf(" %08x", u); }
        printf("\n");
    }
    printf("DONE\n");
    return 0;
}
#else
// ------------------------------------------------------------------ BOOM-driven mode
static void respond(volatile DlrmResp *dst, const DlrmRespHdr *h, uint64_t seq, int B) {
    volatile uint64_t *d = (volatile uint64_t *)&dst->h;
    const uint64_t *s = (const uint64_t *)h;
    for (size_t i = 0; i < sizeof *h / 8; i++) d[i] = s[i];
    d = (volatile uint64_t *)dst->logit; s = (const uint64_t *)logit;
    for (int i = 0; i < (B + 1) / 2; i++) d[i] = s[i];
    d = (volatile uint64_t *)dst->prob; s = (const uint64_t *)prob;
    for (int i = 0; i < (B + 1) / 2; i++) d[i] = s[i];
    FENCE();
    dst->seq.v = seq;
    FENCE();
}

#if !defined(LLM_BARE)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
static void *map_file(const char *path, size_t len) {
    int fd = open(path, O_RDWR | O_CREAT, 0666);
    if (fd < 0 || ftruncate(fd, (off_t)len)) { printf("cannot open %s\n", path); exit(1); }
    void *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { printf("mmap %s failed\n", path); exit(1); }
    return p;
}
#endif

#define LOG_N 512
typedef struct { DlrmRespHdr h; uint32_t lhash; } FwLog;
static FwLog fwlog[LOG_N];
static int nlog;

int main(int argc, char **argv) {
#ifdef LLM_BARE
    d2d_router_init();                       // first thing: before BOOM can send anything
    (void)argc; (void)argv;
    const uint8_t *base = (const uint8_t *)DATA_BASE + 4096;
    uint8_t *arena = (uint8_t *)SPAD_BASE;
    const size_t arena_bytes = 16u << 20;
    volatile DlrmCmd *cmd = (volatile DlrmCmd *)DLRM_IRIS_MBOX;
    const uintptr_t boom = (uintptr_t)(DLRM_BOOM_CARVE + DLRM_WINDOW * DLRM_BOOM_CHIP);
#else
    if (argc < 4) { printf("usage: dlrm_fw-shm <iris.img> <boom_carve> <iris_mbox>\n"); return 1; }
    const uint8_t *base = (const uint8_t *)plat_load_blob(argv[1]) + 4096;
    const size_t arena_bytes = 64u << 20;
    uint8_t *arena = malloc(arena_bytes);
    const uintptr_t boom = (uintptr_t)map_file(argv[2], DLRM_CARVE_BYTES);
    volatile DlrmCmd *cmd = (volatile DlrmCmd *)map_file(argv[3], 4096);
#endif
    for (int k = 0; k < DLRM_NSLOT; k++) cmd[k].seq = 0;
    FENCE();
    if (setup(base, arena, arena_bytes)) return 1;
    l1_scrub();
    printf("dlrm_fw: router up, waiting for BOOM at mcycle %lu\n", (unsigned long)mcycle());
    // Iris never sends before BOOM's first command (BOOM's router is set up late, under Linux).
    uint64_t last[DLRM_NSLOT] = { 0 }, t_last_resp = mcycle();
    int slot = 0, done = 0;
    while (!done) {
        uint64_t v;
        while ((v = cmd[slot].seq) == last[slot]) ;           // commands arrive in slot order
        const uint64_t t_seen = mcycle();
        FENCE();
        last[slot] = v;
        DlrmRespHdr h;
        memset(&h, 0, sizeof h);
        h.op = cmd[slot].op; h.batch = cmd[slot].batch; h.slot = (uint64_t)slot;
        h.boom_t_send = cmd[slot].boom_t_send;
        h.t_seen = t_seen; h.t_idle = t_seen - t_last_resp;
        const int B = (int)H->batch;
        if (h.op == DLRM_OP_BATCH) {
            if (cmd[slot].block_bytes != BL.bytes) h.status = DLRM_ERR;
            else {
                const uint64_t t0 = mcycle();
#ifdef DLRM_MEMPRESS
                h.t_pull_hw = pull(pullbuf, (const void *)(boom + DLRM_SLOT_OFF(slot)), BL.bytes);
#else
                copy_in(pullbuf, (const void *)(boom + DLRM_SLOT_OFF(slot)), BL.bytes);   // pull
#endif
                const uint64_t t1 = mcycle();
                run_batch();
                const uint64_t t2 = mcycle();
                h.t_pull = t1 - t0;
                h.t_bot = 0; h.t_top = 0;
                for (int k = 0; k < nlay; k++) {
                    h.layer[k] = t_layer[k];
                    if (k < (int)H->n_bot) h.t_bot += t_layer[k]; else h.t_top += t_layer[k];
                }
                (void)t2;
                h.status = DLRM_OK;
            }
        } else if (h.op == DLRM_OP_EXIT) { h.status = DLRM_OK; done = 1; }
        else if (h.op == DLRM_OP_PING) h.status = DLRM_OK;
        else h.status = DLRM_ERR;
        h.t_work = mcycle() - t_seen;
        h.t_resp = mcycle();
        respond((volatile DlrmResp *)(boom + DLRM_RESP_OFF(slot)), &h, v, h.op == DLRM_OP_BATCH ? B : 0);
        t_last_resp = mcycle();
        if (h.op == DLRM_OP_BATCH) {                           // between batches: scrub (see top)
            const uint64_t s0 = mcycle();
            l1_scrub();
            h.t_scrub = mcycle() - s0;
        }
        if (nlog < LOG_N) {
            fwlog[nlog].h = h;
            uint32_t x = 2166136261u;
            for (int b = 0; b < (h.op == DLRM_OP_BATCH ? B : 0); b++) {
                uint32_t u; memcpy(&u, &logit[b], 4);
                x = (x ^ u) * 16777619u;
            }
            fwlog[nlog++].lhash = x;
        }
        slot = (slot + 1) % DLRM_NSLOT;                         // every command takes the next slot
    }
    for (int i = 0; i < nlog; i++) {                           // printed after EXIT (no HTIF in the loop)
        const DlrmRespHdr *h = &fwlog[i].h;
        printf("FW op %lu batch %lu slot %lu status %lu idle %lu pull %lu pull_hw %lu bot %lu top %lu scrub %lu work %lu seen %lu resp %lu lhash %08x layers",
               (unsigned long)h->op, (unsigned long)h->batch, (unsigned long)h->slot, (unsigned long)h->status,
               (unsigned long)h->t_idle, (unsigned long)h->t_pull, (unsigned long)h->t_pull_hw, (unsigned long)h->t_bot, (unsigned long)h->t_top,
               (unsigned long)h->t_scrub, (unsigned long)h->t_work, (unsigned long)h->t_seen, (unsigned long)h->t_resp,
               fwlog[i].lhash);
        for (int k = 0; k < nlay; k++) printf(" %lu", (unsigned long)h->layer[k]);
        printf("\n");
    }
    printf("DONE\n");
    return 0;
}
#endif
