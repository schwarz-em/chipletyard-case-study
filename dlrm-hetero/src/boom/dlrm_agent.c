// BOOM side of the DLRM case study (dlrm/PLAN.md), a Linux user program.
//
// Per batch: gather + pool the embedding rows of every table (FBGEMM fused 8-bit rowwise
// tables, preloaded with +loadmem-bin above Linux's mem=), quantize the dense features and
// the pooled embeddings to Q8_0 into a transfer block in BOOM's carve-out, and post a
// command to Iris; Iris pulls the block, runs the MLPs and writes logits back. Two slots:
// BOOM prepares batch i+1 while Iris computes batch i.
//
//   dlrm_agent [-i img_phys_hex | -f boom.img] [-s carve_file mbox_file] [-g gate] [-p pings]
//              [-l iris.img | -L dir] [-n batches] [-c]
//     -i/-f  data image (mkimage format) in physical memory (default 0x110000000) or a file
//     -s     hosted transport: two shared files instead of /dev/mem (with dlrm_fw-shm)
//     -g     busy-spin until rdcycle >= gate before touching the link (latency switch)
//     -l     BOOM alone: run the MLPs locally (reference kernels) from iris.img; no link
//     -L     same, with dir/rm<cfg>-iris.img chosen from the data image's config
//     -c     verify the image's block checksums before the gate
// Output (printed after the timed loop; nothing is printed inside it):
//   DLRM setup ..., PING i rtt ..., REC <batch> slot .. gather .. quant .. post .. wait .. iris ...
//   OUT <batch> <hex logits>, SUMMARY ..., DONE
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "dlrm_mbox.h"
#include "kernels.h"

static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "dlrm_agent: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

// ---------------------------------------------------------------- timing
static inline uint64_t cycles(void) {
#if defined(__riscv)
    uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
static inline uint64_t rdtime_now(void) {
#if defined(__riscv)
    uint64_t c; __asm__ volatile("rdtime %0" : "=r"(c)); return c;
#else
    return cycles();
#endif
}
#if defined(__riscv)
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")
#else
#define FENCE() __sync_synchronize()
#endif

// ---------------------------------------------------------------- memory
static void *map_phys(int fd, uint64_t pa, size_t len, int prot) {
    void *p = mmap(0, len, prot, MAP_SHARED | MAP_POPULATE, fd, (off_t)pa);
    if (p == MAP_FAILED) die("mmap of %llx (%zu B) failed", (unsigned long long)pa, len);
    return p;
}
static void *map_file(const char *path, size_t len, int create) {
    int fd = open(path, create ? O_RDWR | O_CREAT : O_RDONLY, 0666);
    if (fd < 0) die("cannot open %s", path);
    if (create && ftruncate(fd, (off_t)len)) die("cannot size %s", path);
    if (!len) len = (size_t)lseek(fd, 0, SEEK_END);
    void *p = mmap(0, len, create ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (p == MAP_FAILED) die("mmap %s", path);
    return p;
}
static void w64(volatile void *a, uint64_t v) { *(volatile uint64_t *)a = v; }
static void router_init(volatile uint8_t *mmio) {      // N8 map: chip 1, entry 0 -> chip 2 on port 0
    w64(mmio + 0x100, DLRM_BOOM_CHIP);
    w64(mmio + 8, DLRM_IRIS_CHIP);
    w64(mmio + 16, 0);
    w64(mmio + 0, 1);
    FENCE();
}
static uint64_t rotxor(const uint64_t *w, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) s = ((s << 1) | (s >> 63)) ^ w[i];
    return s;
}

// ---------------------------------------------------------------- model data
static const uint8_t *C;                 // container base (image + 4096)
static const DlbHdr *H;
static DlrmBlock BL;
static float *pooled;                    // [B][T * dim]

// Gather + pool batch j: pooled[s][t*dim + d] = sum_l (q * scale + bias), fp32 in lookup order.
static void gather(uint32_t j) {
    const uint32_t T = H->n_tables, D = H->dim, L = H->lookups, B = H->batch, RB = H->row_bytes;
    const int32_t *idx_b = (const int32_t *)(C + H->idx_off) + (size_t)j * T * B * L;
    float acc[64];
    for (uint32_t t = 0; t < T; t++) {
        const uint8_t *tbl = C + H->toff[t];
        const int32_t *idx = idx_b + (size_t)t * B * L;
        for (uint32_t s = 0; s < B; s++) {
            for (uint32_t d = 0; d < D; d++) acc[d] = 0.0f;
            for (uint32_t l = 0; l < L; l++) {
                const uint8_t *row = tbl + (size_t)idx[s * L + l] * RB;
                float sc, bi;
                memcpy(&sc, row + D, 4); memcpy(&bi, row + D + 4, 4);
                for (uint32_t d = 0; d < D; d++) acc[d] += (float)row[d] * sc + bi;
            }
            memcpy(pooled + ((size_t)s * T + t) * D, acc, D * sizeof(float));
        }
    }
}

// Quantize batch j's dense features and pooled embeddings into the transfer block.
static void quantize(uint32_t j, uint8_t *blk) {
    const uint32_t B = H->batch, M = H->m_den, NT = H->n_top, DB = H->d_bot, P = NT - DB;
    const float *x = (const float *)(C + H->dense_off) + (size_t)j * B * M;
    for (uint32_t s = 0; s < B; s++) {
        dlrm_quantize_row((int8_t *)(blk + BL.dq) + (size_t)s * M, (float *)(blk + BL.ds) + (size_t)s * (M / 32),
                          x + (size_t)s * M, (int)M);
        int8_t *tq = (int8_t *)(blk + BL.tq) + (size_t)s * NT;
        float *ts = (float *)(blk + BL.ts) + (size_t)s * (NT / 32);
        memset(tq, 0, DB); memset(ts, 0, DB / 32 * sizeof(float));          // Iris fills the bottom slots
        dlrm_quantize_row(tq + DB, ts + DB / 32, pooled + (size_t)s * P, (int)P);
    }
}

// ---------------------------------------------------------------- BOOM-alone MLP (-l)
typedef struct { const DliLayer *L; const uint8_t *pk; const float *bias; const int8_t *wq; const float *ws; } LLayer;
static LLayer llay[2 * DLRM_MAX_L];
static int lnl, lnbot;
static void local_setup(const char *path) {
    const uint8_t *img = (const uint8_t *)map_file(path, 0, 0) + 4096;
    const DliHdr *h = (const DliHdr *)img;
    if (h->magic != DLI_MAGIC) die("bad iris image %s", path);
    if (h->batch != H->batch || h->n_top_in != H->n_top) die("iris image does not match the BOOM image");
    const DliLayer *L = (const DliLayer *)(img + sizeof(DliHdr));
    lnbot = (int)h->n_bot; lnl = (int)(h->n_bot + h->n_top);
    for (int k = 0; k < lnl; k++) {
        llay[k].L = &L[k]; llay[k].pk = img + L[k].pk_off; llay[k].bias = (const float *)(img + L[k].bias_off);
        // Unpack the blob-v2 row-block records to row-major Q8_0 for k_matmul_q8: one weight
        // row streams through the cache for all B samples (the packed layout is for the VME
        // tiles; read row by row from a scalar core it strides 32 B per element).
        const int n = (int)L[k].n_in, rp = (int)L[k].rows_pad, ng = n / 32;
        int8_t *q = malloc((size_t)rp * n); float *sc = malloc(sizeof(float) * (size_t)rp * ng);
        const size_t rbb = (size_t)ng * 1024 + (((size_t)ng * 128 + 255) & ~(size_t)255);
        for (int rb = 0; rb < rp / 32; rb++) {
            const uint8_t *rec = llay[k].pk + (size_t)rb * rbb;
            const float *rs = (const float *)(rec + (size_t)ng * 1024);
            for (int r = 0; r < 32; r++)
                for (int g = 0; g < ng; g++) {
                    for (int kk = 0; kk < 32; kk++) q[(size_t)(rb * 32 + r) * n + g * 32 + kk] = (int8_t)rec[((size_t)g * 32 + kk) * 32 + r];
                    sc[(size_t)(rb * 32 + r) * ng + g] = rs[g * 32 + r];
                }
        }
        llay[k].wq = q; llay[k].ws = sc;
    }
}
static void local_mlp(uint8_t *blk, float *logit, uint64_t *t_layer) {
    const int B = (int)H->batch, NT = (int)H->n_top;
    static int8_t aq[2][DLRM_MAX_B * 4096]; static float as[2][DLRM_MAX_B * 128]; static float af[DLRM_MAX_B * 1024];
    int8_t *tq = (int8_t *)(blk + BL.tq); float *ts = (float *)(blk + BL.ts);
    int cur = 0;
    for (int k = 0; k < lnl; k++) {
        const uint64_t t0 = cycles();
        const DliLayer *L = llay[k].L;
        const int n = (int)L->n_in, rows = (int)L->rows, rp = (int)L->rows_pad;
        QBuf x;
        if (k == 0) x = (QBuf){ (int8_t *)(blk + BL.dq), (float *)(blk + BL.ds) };
        else if (k == lnbot) x = (QBuf){ tq, ts };
        else x = (QBuf){ aq[cur], as[cur] };
        k_matmul_q8(af, rp, x, (QView){ llay[k].wq, llay[k].ws }, n, 0, rp, B, 32);   // same fp order as packed
        for (int b = 0; b < B; b++)
            for (int i = 0; i < rows; i++) {
                float v = af[(size_t)b * rp + i] + llay[k].bias[i];
                if (L->relu && v < 0.0f) v = 0.0f;
                af[(size_t)b * rp + i] = v;
            }
        if (k == lnl - 1) for (int b = 0; b < B; b++) logit[b] = af[(size_t)b * rp];
        else if (k == lnbot - 1)
            for (int b = 0; b < B; b++) dlrm_quantize_row(tq + (size_t)b * NT, ts + (size_t)b * (NT / 32), af + (size_t)b * rp, rows);
        else {
            for (int b = 0; b < B; b++) dlrm_quantize_row(aq[cur ^ 1] + (size_t)b * rows, as[cur ^ 1] + (size_t)b * (rows / 32), af + (size_t)b * rp, rows);
            cur ^= 1;
        }
        t_layer[k] = cycles() - t0;
    }
}

// ---------------------------------------------------------------- main
typedef struct {
    uint64_t t_gather, t_quant, t_post, t_wait_before, t_send, slot;
    uint64_t t_local;                    // -l: MLP cycles
    uint64_t layer[2 * DLRM_MAX_L];
    DlrmRespHdr r;
} Rec;

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    uint64_t img_pa = DLRM_BOOM_IMG, gate = 0;
    const char *img_file = 0, *shm_carve = 0, *shm_mbox = 0, *local = 0, *local_dir = 0;
    static char local_path[512];
    int pings = 8, check = 0, nlocal = 4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) img_pa = strtoull(argv[++i], 0, 16);
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) img_file = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 2 < argc) { shm_carve = argv[++i]; shm_mbox = argv[++i]; }
        else if (!strcmp(argv[i], "-g") && i + 1 < argc) gate = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) pings = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-l") && i + 1 < argc) local = argv[++i];
        else if (!strcmp(argv[i], "-L") && i + 1 < argc) local_dir = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) nlocal = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c")) check = 1;
        else die("bad option %s", argv[i]);
    }
    const uint64_t t_start = cycles();
    printf("DLRM start cycles %llu gate %llu\n", (unsigned long long)t_start, (unsigned long long)gate);
    int fd = -1;
    const uint8_t *img;
    if (img_file) img = map_file(img_file, 0, 0);
    else {
        fd = open("/dev/mem", O_RDWR | O_SYNC);
        const int fdi = open("/dev/mem", O_RDONLY);      // data image: plain (cached) mapping, as imgcheck (D0b)
        if (fd < 0 || fdi < 0) die("cannot open /dev/mem");
        const uint32_t *h0 = map_phys(fdi, img_pa, 4096, PROT_READ);
        if (h0[0] != 0x444d424cu) die("no data image at %llx (magic %08x)", (unsigned long long)img_pa, h0[0]);
        const uint64_t payload = *(const uint64_t *)(h0 + 2);
        img = map_phys(fdi, img_pa, 4096 + payload, PROT_READ);
    }
    const uint64_t t_map = cycles();
    if (check) {
        const uint64_t payload = *(const uint64_t *)(img + 8), block = *(const uint64_t *)(img + 16), nb = *(const uint64_t *)(img + 24);
        const uint64_t *sums = (const uint64_t *)(img + 32);
        long bad = 0;
        for (uint64_t b = 0; b < nb; b++) {
            const uint64_t off = b * block, len = off + block <= payload ? block : payload - off;
            bad += rotxor((const uint64_t *)(img + 4096 + off), len / 8) != sums[b];
        }
        printf("DLRM checksum blocks %llu bad %ld cycles %llu\n", (unsigned long long)nb, bad, (unsigned long long)(cycles() - t_map));
        if (bad) die("image checksum mismatch");
    }
    C = img + 4096;
    H = (const DlbHdr *)C;
    if (H->magic != DLB_MAGIC) die("bad container magic %08x", H->magic);
    const uint32_t B = H->batch, NB = H->n_batches;
    BL = dlrm_block_layout(B, H->m_den, H->n_top);
    if (local_dir) {                                     // -L dir: dir/rm<cfg>-iris.img
        snprintf(local_path, sizeof local_path, "%s/rm%u-iris.img", local_dir, H->cfg);
        local = local_path;
    }
    pooled = malloc(sizeof(float) * (size_t)B * (H->n_top - H->d_bot));
    Rec *rec = calloc(NB + 1, sizeof(Rec));
    float *out = calloc((size_t)NB * B, sizeof(float));
    printf("DLRM cfg rm%u tables %u dim %u lookups %u m_den %u batch %u batches %u block %llu map %llu cycles\n",
           H->cfg, H->n_tables, H->dim, H->lookups, H->m_den, B, NB, (unsigned long long)BL.bytes,
           (unsigned long long)(t_map - t_start));

    uint64_t t_loop0, t_loop1, tw0, tw1;
    int nrun = (int)NB;
    if (local) {                                         // ---- BOOM alone
        local_setup(local);
        static uint8_t blk[DLRM_SLOT_MAX];
        nrun = nlocal < (int)NB ? nlocal : (int)NB;
        if (gate) while (cycles() < gate) ;
        t_loop0 = cycles(); tw0 = rdtime_now();
        for (int j = 0; j < nrun; j++) {
            uint64_t a = cycles(); gather((uint32_t)j);
            uint64_t b = cycles(); quantize((uint32_t)j, blk);
            uint64_t c = cycles(); local_mlp(blk, out + (size_t)j * B, rec[j].layer);
            uint64_t d = cycles();
            rec[j].t_gather = b - a; rec[j].t_quant = c - b; rec[j].t_local = d - c;
        }
        t_loop1 = cycles(); tw1 = rdtime_now();
    } else {                                             // ---- with Iris
        volatile uint8_t *carve; volatile DlrmCmd *cmd;
        if (shm_carve) {
            carve = map_file(shm_carve, DLRM_CARVE_BYTES, 1);
            cmd = map_file(shm_mbox, 4096, 1);
        } else {
            volatile uint8_t *mmio = map_phys(fd, 0x4000, 4096, PROT_READ | PROT_WRITE);
            carve = map_phys(fd, DLRM_BOOM_CARVE, DLRM_CARVE_BYTES, PROT_READ | PROT_WRITE);
            cmd = map_phys(fd, DLRM_IRIS_MBOX + DLRM_WINDOW * DLRM_IRIS_CHIP, 4096, PROT_READ | PROT_WRITE);
            for (int k = 0; k < DLRM_NSLOT; k++) ((volatile DlrmResp *)(carve + DLRM_RESP_OFF(k)))->seq.v = 0;
            FENCE();
            router_init(mmio);                       // local MMIO only; no link traffic
        }
        for (int k = 0; k < DLRM_NSLOT; k++) ((volatile DlrmResp *)(carve + DLRM_RESP_OFF(k)))->seq.v = 0;
        FENCE();
        printf("DLRM ready cycles %llu\n", (unsigned long long)cycles());
        if (gate) {                                  // busy-spin (WFI would freeze mcycle)
            while (cycles() < gate) ;
            printf("DLRM gate passed at %llu rdtime %llu\n", (unsigned long long)cycles(), (unsigned long long)rdtime_now());
        }
        fflush(stdout);
        uint64_t seq = 0;                            // command counter; command c uses slot c % 2
        uint64_t pend[DLRM_NSLOT] = { 0 };           // seq outstanding on each slot (0 = none)
        int64_t pend_batch[DLRM_NSLOT] = { -1, -1 };
        static uint64_t ping_rtt[64];
        // post command (payload already in the slot): words 1.., fence, seq
        #define POST(OP, BATCH, BYTES) do { \
            const int k_ = (int)(seq % DLRM_NSLOT); volatile DlrmCmd *c_ = &cmd[k_]; \
            c_->op = (OP); c_->batch = (BATCH); c_->slot = (uint64_t)k_; c_->block_bytes = (BYTES); \
            c_->boom_t_send = cycles(); FENCE(); c_->seq = ++seq; FENCE(); pend[k_] = seq; } while (0)
        #define WAIT(K) ({ volatile DlrmResp *r_ = (volatile DlrmResp *)(carve + DLRM_RESP_OFF(K)); \
            const uint64_t w0_ = cycles(); while (r_->seq.v != pend[K]) ; FENCE(); cycles() - w0_; })
        for (int i = 0; i < pings && i < 64; i++) {
            const int k = (int)(seq % DLRM_NSLOT);
            const uint64_t t0 = cycles();
            POST(DLRM_OP_PING, 0, 0);
            WAIT(k);
            ping_rtt[i] = cycles() - t0;
            pend[k] = 0;
        }
        t_loop0 = cycles(); tw0 = rdtime_now();
        for (uint32_t j = 0; j < NB; j++) {
            const int k = (int)(seq % DLRM_NSLOT);
            uint64_t a = cycles();
            gather(j);
            uint64_t b = cycles();
            if (pend[k]) {                           // the slot's previous batch must be done (Iris pulled it)
                rec[j].t_wait_before = WAIT(k);
                const volatile DlrmResp *r = (const volatile DlrmResp *)(carve + DLRM_RESP_OFF(k));
                const int64_t pb = pend_batch[k];
                memcpy(&rec[pb].r, (const void *)&r->h, sizeof(DlrmRespHdr));
                memcpy(out + (size_t)pb * B, (const void *)r->logit, B * sizeof(float));
                pend[k] = 0;
            }
            uint64_t c = cycles();
            quantize(j, (uint8_t *)(carve + DLRM_SLOT_OFF(k)));
            uint64_t d = cycles();
            FENCE();
            rec[j].t_send = cycles();
            POST(DLRM_OP_BATCH, j, BL.bytes);
            pend_batch[k] = j;
            uint64_t e = cycles();
            rec[j].t_gather = b - a; rec[j].t_quant = d - c; rec[j].t_post = e - d; rec[j].slot = (uint64_t)k;
        }
        for (int k = 0; k < DLRM_NSLOT; k++)         // drain
            if (pend[k]) {
                const uint64_t w = WAIT(k);
                const int64_t pb = pend_batch[k];
                const volatile DlrmResp *r = (const volatile DlrmResp *)(carve + DLRM_RESP_OFF(k));
                memcpy(&rec[pb].r, (const void *)&r->h, sizeof(DlrmRespHdr));
                memcpy(out + (size_t)pb * B, (const void *)r->logit, B * sizeof(float));
                rec[NB].t_wait_before += w;
                pend[k] = 0;
            }
        t_loop1 = cycles(); tw1 = rdtime_now();
        {
            const int k = (int)(seq % DLRM_NSLOT);
            POST(DLRM_OP_EXIT, 0, 0);
            WAIT(k);
        }
        for (int i = 0; i < pings && i < 64; i++) printf("PING %d rtt %llu\n", i, (unsigned long long)ping_rtt[i]);
    }

    // ---- report (outside the timed loop)
    const float *refl = (const float *)(C + H->ref_off);
    int exact = 0; float maxd = 0;
    uint64_t sg = 0, sq = 0, sp = 0, sw = 0, sl = 0, siw = 0, sii = 0, sip = 0;
    for (int j = 0; j < nrun; j++) {
        const Rec *r = &rec[j];
        int ex = !memcmp(out + (size_t)j * B, refl + (size_t)j * B, B * sizeof(float));
        for (uint32_t b = 0; b < B; b++) { float dd = fabsf(out[(size_t)j * B + b] - refl[(size_t)j * B + b]); if (dd > maxd) maxd = dd; }
        exact += ex;
        sg += r->t_gather; sq += r->t_quant; sp += r->t_post; sw += r->t_wait_before; sl += r->t_local;
        siw += r->r.t_work; sii += r->r.t_idle; sip += r->r.t_pull;
        printf("REC %d slot %llu gather %llu quant %llu post %llu wait %llu local %llu iris_work %llu iris_pull %llu iris_pull_hw %llu "
               "iris_bot %llu iris_top %llu iris_idle %llu iris_status %llu exact %d layers",
               j, (unsigned long long)r->slot, (unsigned long long)r->t_gather, (unsigned long long)r->t_quant,
               (unsigned long long)r->t_post, (unsigned long long)r->t_wait_before, (unsigned long long)r->t_local,
               (unsigned long long)r->r.t_work, (unsigned long long)r->r.t_pull, (unsigned long long)r->r.t_pull_hw, (unsigned long long)r->r.t_bot,
               (unsigned long long)r->r.t_top, (unsigned long long)r->r.t_idle, (unsigned long long)r->r.status, ex);
        for (int k = 0; k < 2 * DLRM_MAX_L; k++) {
            const uint64_t v = local ? r->layer[k] : r->r.layer[k];
            if (v) printf(" %llu", (unsigned long long)v);
        }
        printf("\n");
    }
    for (int j = 0; j < nrun; j++) {
        printf("OUT %d", j);
        for (uint32_t b = 0; b < B; b++) { uint32_t u; memcpy(&u, out + (size_t)j * B + b, 4); printf(" %08x", u); }
        printf("\n");
    }
    printf("SUMMARY mode %s batches %d loop %llu rdtime %llu gather %llu quant %llu post %llu wait %llu drain %llu "
           "local %llu iris_work %llu iris_pull %llu iris_idle %llu exact %d maxdiff %g\n",
           local ? "local" : "iris", nrun, (unsigned long long)(t_loop1 - t_loop0), (unsigned long long)(tw1 - tw0),
           (unsigned long long)sg, (unsigned long long)sq, (unsigned long long)sp, (unsigned long long)sw,
           (unsigned long long)rec[NB].t_wait_before, (unsigned long long)sl, (unsigned long long)siw,
           (unsigned long long)sip, (unsigned long long)sii, exact, (double)maxd);
    printf("DONE\n");
    return 0;
}
