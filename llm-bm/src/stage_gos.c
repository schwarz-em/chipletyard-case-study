// GPT-OSS staging with a dynamic schedule. See include/stage_gos.h.
//
// Hart 1 (Rocket, no vector unit) runs __main here: nothing may be
// auto-vectorized, so this file is plain scalar C.
#pragma GCC optimize ("no-tree-vectorize")
#include <string.h>
#include "stage_gos.h"
#include "stage.h"
#include "phase.h"
#include "platform.h"
#include "bc.h"

#ifdef GOS_BC
volatile uint64_t gos_bc[8];

// Hang hunt: when the hart-1 watchdog fires it also raises a machine software
// interrupt on hart 0 (CLINT msip[0]). Hart 0's handler prints its mepc and ra,
// so a software spin shows its PC; no H0IPI line means hart 0 takes no
// interrupt at all (a wedged core or a never-retiring instruction).
#define CLINT_MSIP0 ((volatile uint32_t *)0x2000000UL)
static volatile uint64_t ipi_n;
void gos_ipi_handler(uint64_t *frame) {
    uint64_t epc, cause;
    __asm__ volatile("csrr %0, mepc" : "=r"(epc));
    __asm__ volatile("csrr %0, mcause" : "=r"(cause));
    *CLINT_MSIP0 = 0;
    ipi_n++;
    plat_printf("H0IPI %lu mepc %lx ra %lx mcause %lx pos %lu bh %lx stage %lu\n", (unsigned long)ipi_n,
                (unsigned long)epc, (unsigned long)frame[0], (unsigned long)cause,
                (unsigned long)gos_bc[0], (unsigned long)gos_bc[2], (unsigned long)gos_bc[3]);
    if (!(cause >> 63)) for (;;) ;      // an exception, not the IPI: stop here (printed)
}
__asm__(
    ".text\n.align 4\n.globl gos_trap\ngos_trap:\n"
    "addi sp, sp, -320\n"
    "sd ra, 0(sp)\n sd t0, 8(sp)\n sd t1, 16(sp)\n sd t2, 24(sp)\n sd a0, 32(sp)\n sd a1, 40(sp)\n"
    "sd a2, 48(sp)\n sd a3, 56(sp)\n sd a4, 64(sp)\n sd a5, 72(sp)\n sd a6, 80(sp)\n sd a7, 88(sp)\n"
    "sd t3, 96(sp)\n sd t4, 104(sp)\n sd t5, 112(sp)\n sd t6, 120(sp)\n"
    "fsd ft0, 128(sp)\n fsd ft1, 136(sp)\n fsd ft2, 144(sp)\n fsd ft3, 152(sp)\n fsd ft4, 160(sp)\n"
    "fsd ft5, 168(sp)\n fsd ft6, 176(sp)\n fsd ft7, 184(sp)\n fsd fa0, 192(sp)\n fsd fa1, 200(sp)\n"
    "fsd fa2, 208(sp)\n fsd fa3, 216(sp)\n fsd fa4, 224(sp)\n fsd fa5, 232(sp)\n fsd fa6, 240(sp)\n"
    "fsd fa7, 248(sp)\n fsd ft8, 256(sp)\n fsd ft9, 264(sp)\n fsd ft10, 272(sp)\n fsd ft11, 280(sp)\n"
    "csrr t0, fcsr\n sd t0, 288(sp)\n"
    "mv a0, sp\n call gos_ipi_handler\n"
    "ld t0, 288(sp)\n csrw fcsr, t0\n"
    "fld ft0, 128(sp)\n fld ft1, 136(sp)\n fld ft2, 144(sp)\n fld ft3, 152(sp)\n fld ft4, 160(sp)\n"
    "fld ft5, 168(sp)\n fld ft6, 176(sp)\n fld ft7, 184(sp)\n fld fa0, 192(sp)\n fld fa1, 200(sp)\n"
    "fld fa2, 208(sp)\n fld fa3, 216(sp)\n fld fa4, 224(sp)\n fld fa5, 232(sp)\n fld fa6, 240(sp)\n"
    "fld fa7, 248(sp)\n fld ft8, 256(sp)\n fld ft9, 264(sp)\n fld ft10, 272(sp)\n fld ft11, 280(sp)\n"
    "ld ra, 0(sp)\n ld t0, 8(sp)\n ld t1, 16(sp)\n ld t2, 24(sp)\n ld a0, 32(sp)\n ld a1, 40(sp)\n"
    "ld a2, 48(sp)\n ld a3, 56(sp)\n ld a4, 64(sp)\n ld a5, 72(sp)\n ld a6, 80(sp)\n ld a7, 88(sp)\n"
    "ld t3, 96(sp)\n ld t4, 104(sp)\n ld t5, 112(sp)\n ld t6, 120(sp)\n"
    "addi sp, sp, 320\n mret\n");
extern char gos_trap[];
// Hart 0, once at start: direct-mode mtvec, machine software interrupts only.
void gos_ipi_init(void) {
    __asm__ volatile("csrw mtvec, %0" :: "r"(gos_trap));
    __asm__ volatile("csrs mie, %0" :: "r"(1UL << 3));
    __asm__ volatile("csrs mstatus, %0" :: "r"(1UL << 3));
}
#else
void gos_ipi_init(void) {}
#endif

#ifndef LLM_STAGE
void stage_post_experts(const unsigned char *used, int E) { (void)used; (void)E; }
void gos_matmul(const GosModel *m, int id, float *out, int ldo, QBuf x, int B) {
    const GosMat *g = &m->mats[id];
    stage_matmul_direct(&g->geo, g->pk, out, ldo, x, B, 32);
}
#else

#if !defined(LLM_BARE)
#error "staging needs a bare build"
#endif

#define MAX_GCHUNKS 98304               // 120B layer: ~79k chunks
#define QN 1024                         // queue ring (matmul ids; -1 = step marker)
#define FENCE() __asm__ volatile("fence" ::: "memory")

typedef struct {
    uint64_t src;
    uint32_t bytes, from_sp;
} Chunk;

static Chunk ch[MAX_GCHUNKS];
static uint32_t mat_first[GM_EXPERT0 + 2 * GOS_MAX_E + 1];
static size_t slot_bytes;
static int prefix[8], n_prefix;

typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) Line;
typedef struct { volatile uint64_t busy, bsp, bhbm, step; uint64_t pad[4]; } __attribute__((aligned(64))) Snap;
// Epochs (sweep mode: one run, several placements): hart 0 starts epoch e with
// go = e; hart 1 copies the resident chunks, sets init_done = e, then streams
// until stop == e, sets stopped = e and waits for the next go.
static Line produced, consumed, posted, go, init_done, marks, stop, stopped;
static uint64_t epoch, dma_step;
static volatile int32_t queue[QN];
static Snap snap;
static uint64_t q_head;                 // hart 0: next queue slot to post
static uint64_t cons_seq;               // hart 0: next chunk to consume
static uint64_t last_busy, last_bsp, last_bhbm;
uint64_t stage_wait_cycles[PH_N];
static volatile uint64_t h1_state, h1_i;   // hart 1: 1 in copy, 2 wait posted, 3 wait slot; chunk index

static inline uint64_t cycles(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
// Hart-1 watchdog (GOS_BC): hart 1 spins in its waits while hart 0 computes;
// if hart 0 shows no progress (consumed, posted, breadcrumb seq) for
// GOS_WD_CYCLES, print where hart 0 is, then again every GOS_WD_CYCLES (8 times).
#ifdef GOS_BC
#ifndef GOS_WD_CYCLES
#define GOS_WD_CYCLES 300000000UL
#endif
extern int phase_cur;
static uint64_t wd_sig, wd_t, wd_n;
static void wd_poll(void) {
    const uint64_t sig = consumed.v * 0x9E3779B97F4A7C15ull ^ posted.v * 0xC2B2AE3D27D4EB4Full ^ gos_bc[5];
    const uint64_t now = cycles();
    if (sig != wd_sig) { wd_sig = sig; wd_t = now; return; }
    if (now - wd_t > GOS_WD_CYCLES && wd_n < 8) {
        wd_n++; wd_t = now;
        plat_printf("H1WD %lu pos %lu phase %d bh %lx stage %lu bcseq %lu consumed %lu produced %lu posted %lu marks %lu h1 %lu/%lu cyc %lu\n",
               (unsigned long)wd_n, (unsigned long)gos_bc[0], *(volatile int *)&phase_cur, (unsigned long)gos_bc[2],
               (unsigned long)gos_bc[3], (unsigned long)gos_bc[5], (unsigned long)consumed.v,
               (unsigned long)produced.v, (unsigned long)posted.v, (unsigned long)marks.v,
               (unsigned long)h1_state, (unsigned long)h1_i, (unsigned long)now);
        *CLINT_MSIP0 = 1;                       // ask hart 0 for its PC (gos_ipi_handler)
    }
}
#else
#define wd_poll() do { } while (0)
#endif

static inline uint8_t *slot(uint64_t i) { return (uint8_t *)TCM_BASE + (i % STAGE_DEPTH) * slot_bytes; }

static void copy(uint64_t dst, uint64_t src, size_t n) {
#if LLM_STAGE == 2
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    FENCE();
    (void)cyc;
#else
    volatile uint64_t *d = (volatile uint64_t *)dst;
    const volatile uint64_t *s = (const volatile uint64_t *)src;
    for (size_t k = 0; k < n / 8; k++) d[k] = s[k];
#endif
}

// Resident-chunk initial copies (untimed), done by hart 1 before the ring starts.
static const GosModel *gm;
static const Placement *gpl;

static void post(int32_t v) {
    queue[q_head % QN] = v;
    FENCE();
    posted.v = ++q_head;
}

#if LLM_STAGE == 3
#error "STAGE=sync is not supported for gptoss"
#endif

void __main(void) {
    uint64_t h;
    __asm__ volatile("csrr %0, mhartid" : "=r"(h));
    if (h != 1) for (;;) __asm__ volatile("wfi");
    for (uint64_t ep = 0;;) {
        while (go.v == ep) ;
        FENCE();
        ep = go.v;
        for (int id = 0; id < gpl->n; id++) {
            const MatPlace *mp = &gpl->mats[id];
            size_t off = 0;
            for (int c = 0; c < mp->resident; c++) {
                size_t b = place_chunk_bytes(mp, c);
                copy(SPAD_BASE + mp->spad_off + off, (uint64_t)(gm->mats[id].pk + off) + HBM_ALIAS, b);
                off += b;
            }
        }
        FENCE();
        init_done.v = ep;
        uint64_t busy = 0, bsp = 0, bhbm = 0, i = 0, nmark = 0;
        for (uint64_t qi = 0;; qi++) {
            h1_state = 2;
            while (posted.v <= qi) { if (stop.v == ep) goto stopped_; wd_poll(); }
            FENCE();
            const int32_t id = queue[qi % QN];
            if (id < 0) {                       // step marker: snapshot totals
                snap.busy = busy; snap.bsp = bsp; snap.bhbm = bhbm;
                FENCE();
                marks.v = ++nmark;
                continue;
            }
            for (uint32_t k = mat_first[id]; k < mat_first[id + 1]; k++, i++) {
                const Chunk *c = &ch[k];
                h1_state = 3; h1_i = i;
                while (consumed.v + STAGE_DEPTH <= i) { if (stop.v == ep) goto stopped_; wd_poll(); }
                FENCE();
                h1_state = 1;
                uint64_t t0 = cycles();
                copy((uint64_t)slot(i), c->src, c->bytes);
                busy += cycles() - t0;
                if (c->from_sp) bsp += c->bytes; else bhbm += c->bytes;
                FENCE();
                produced.v = i + 1;
            }
        }
stopped_:
        FENCE();
        stopped.v = ep;
    }
}

int stage_init_gos(const GosModel *m, const Placement *pl, int only) {
    if (epoch) {                        // sweep: stop the previous epoch's stream
        FENCE();
        stop.v = epoch;
        while (stopped.v != epoch) ;
        FENCE();
    }
    gm = m; gpl = pl;
    slot_bytes = pl->chunk_max_bytes;
    if (STAGE_DEPTH * slot_bytes > TCM_BYTES) {
        plat_printf("stage: %d slots of %lu bytes do not fit the TCM\n", STAGE_DEPTH, (unsigned long)slot_bytes);
        return 1;
    }
    uint32_t n = 0;
    for (int id = 0; id < pl->n; id++) {
        const MatPlace *mp = &pl->mats[id];
        mat_first[id] = n;
        size_t off = 0;
        for (int c = 0; c < mp->nchunks; c++) {
            if (n == MAX_GCHUNKS) { plat_printf("stage: too many chunks\n"); return 1; }
            size_t b = place_chunk_bytes(mp, c);
            ch[n].bytes = (uint32_t)b;
            ch[n].from_sp = c < mp->resident;
            ch[n].src = ch[n].from_sp ? SPAD_BASE + mp->spad_off + off : (uint64_t)(m->mats[id].pk + off) + HBM_ALIAS;
            off += b;
            n++;
        }
    }
    mat_first[pl->n] = n;
    n_prefix = 0;
    if (m->h->kind == GOS_CLS) prefix[n_prefix++] = 0;
    else {
        if (only != ONLY_EXPERT) for (int i = GM_WQ; i <= GM_WO; i++) prefix[n_prefix++] = i;
        if (only != ONLY_ATTN) prefix[n_prefix++] = GM_WR;
    }
    produced.v = consumed.v = posted.v = marks.v = 0;
    q_head = 0; cons_seq = 0; dma_step = 0;
    last_busy = last_bsp = last_bhbm = 0;
    for (int k = 0; k < n_prefix; k++) post(prefix[k]);
    FENCE();
    go.v = ++epoch;
    while (init_done.v != epoch) ;
    FENCE();
    return 0;
}

void stage_post_experts(const unsigned char *used, int E) {
    for (int e = 0; e < E; e++)
        if (used[e]) { post(GM_GU(e)); post(GM_DN(e)); }
    post(-1);
    for (int k = 0; k < n_prefix; k++) post(prefix[k]);
}

void gos_matmul(const GosModel *m, int id, float *out, int ldo, QBuf x, int B) {
    const GosMat *g = &m->mats[id];
    const int nch = (int)(mat_first[id + 1] - mat_first[id]);
    for (int c = 0; c < nch; c++) {
        const uint64_t i = cons_seq;
        if (produced.v <= i) {
            uint64_t t0 = cycles();
            int told = 0;
            while (produced.v <= i)
                if (!told && cycles() - t0 > 100000000UL) {     // watchdog (gate 8 N=4 hunt)
                    plat_printf("STGHANG mat %d chunk %d i %lu produced %lu consumed %lu posted %lu marks %lu epoch %lu h1 %lu/%lu src %lx bytes %u\n",
                                id, c, (unsigned long)i, (unsigned long)produced.v, (unsigned long)consumed.v,
                                (unsigned long)posted.v, (unsigned long)marks.v, (unsigned long)epoch,
                                (unsigned long)h1_state, (unsigned long)h1_i,
                                (unsigned long)ch[mat_first[id] + c].src, ch[mat_first[id] + c].bytes);
                    told = 1;
                }
            stage_wait_cycles[phase_cur] += cycles() - t0;
        }
        FENCE();
        if (g->geo.nsl == 1)
            k_matmul_q8_packed(out + place_chunk_row0(&g->geo, c), ldo, x, slot(i), g->n,
                               place_chunk_rows(&g->geo, c), B, 32);
        else
            chunk_matmul(&g->geo, c, slot(i), out, ldo, x, B, 32);
        FENCE();
        consumed.v = i + 1;
        cons_seq = i + 1;
    }
}

// The classifier binary has no router: its step ends after the matmul.
void stage_gos_step_dma(uint64_t *busy, uint64_t *bsp, uint64_t *bhbm) {
    if (gm->h->kind == GOS_CLS) stage_post_experts((const unsigned char *)"", 0);
    dma_step++;
    {
        uint64_t t0 = cycles(); int told = 0;
        while (marks.v < dma_step)
            if (!told && cycles() - t0 > 100000000UL) {
                plat_printf("MARKHANG step %lu marks %lu posted %lu produced %lu consumed %lu h1 %lu/%lu\n",
                            (unsigned long)dma_step, (unsigned long)marks.v, (unsigned long)posted.v,
                            (unsigned long)produced.v, (unsigned long)consumed.v,
                            (unsigned long)h1_state, (unsigned long)h1_i);
                told = 1;
            }
    }
    FENCE();
    *busy = snap.busy - last_busy; *bsp = snap.bsp - last_bsp; *bhbm = snap.bhbm - last_bhbm;
    last_busy = snap.busy; last_bsp = snap.bsp; last_bhbm = snap.bhbm;
}
#endif
