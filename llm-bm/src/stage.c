// Matmul dispatch and weight staging (plans/M4.md S3). See include/stage.h.
//
// Hart 1 (the Rocket tile on the study chiplet) has no vector unit, so nothing
// here may be auto-vectorized: hart-1 code is plain scalar C.
#pragma GCC optimize ("no-tree-vectorize")
#include <string.h>
#include "stage.h"
#include "par.h"
#include "phase.h"
#include "platform.h"

// Chunk c of a weight with geometry g, from records at src.
static inline void chunk_matmul(const MatPlace *g, int c, const void *src, float *out, int ldo, QBuf x, int B, int gs) {
    const int g0 = place_chunk_g0(g, c);
    k_matmul_q8_packed_sl(out + place_chunk_row0(g, c), ldo, x, src, g->n, g0, place_chunk_ngs(g, c),
                          place_chunk_rows(g, c), B, gs, g0 > 0);
}

void stage_matmul_direct(const MatPlace *g, const uint8_t *pk, float *out, int ldo, QBuf x, int B, int gs) {
    size_t off = 0;
    for (int c = 0; c < g->nchunks; c++) {
        chunk_matmul(g, c, pk + off, out, ldo, x, B, gs);
        off += place_chunk_bytes(g, c);
    }
}

void stage_chunking(const Model *m, Placement *pl) {
    pl->n = m->n_mats;
    for (int i = 0; i < m->n_mats; i++) place_chunking(&pl->mats[i], m->mats[i].d, m->mats[i].n);
}

#ifndef LLM_STAGE
void stage_post_experts(const unsigned char *used, int E) { (void)used; (void)E; }

void stage_matmul(const Model *m, int id, float *out, int ldo, QBuf x, int B) {
    const MatW *w = &m->mats[id];
    if (!w->pk) { par_matmul(out, ldo, x, w->w, w->n, 0, w->d, B, m->gs); return; }
    if (w->geo.nsl == 1) { k_matmul_q8_packed(out, ldo, x, w->pk, w->n, w->d, B, m->gs); return; }
    stage_matmul_direct(&w->geo, w->pk, out, ldo, x, B, m->gs);
}
#else

#if defined(LLM_PAR)
#error "LLM_STAGE uses hart 1 as the copy engine: not with PAR=2"
#endif
#if !defined(LLM_BARE)
#error "staging needs a bare build (TCM and scratchpad addresses)"
#endif

#define MAX_CHUNKS 8192
#define FENCE() __asm__ volatile("fence" ::: "memory")

typedef struct {
    uint64_t src;                   // source address (scratchpad, or blob [+ HBM_ALIAS])
    uint32_t bytes;
    uint32_t from_sp;
} Chunk;

static Chunk sched[MAX_CHUNKS];
static int n_sched;
static uint32_t mat_first[1024];    // first schedule index of each matmul
static size_t slot_bytes;
static uint64_t init_src[MAX_CHUNKS], init_dst[MAX_CHUNKS];
static uint32_t init_len[MAX_CHUNKS];
static int n_init;

// Ring state: each counter on its own cache line.
typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) Line;
typedef struct { volatile uint64_t busy, bsp, bhbm, step; uint64_t pad[4]; } __attribute__((aligned(64))) Snap;
#if LLM_STAGE != 3
static Line produced, consumed, go, init_done;
#ifdef STAGE_SERIAL
static Line req;                    // debug: hart 0 requests chunk i, waits (no overlap)
#endif
static Snap snap[2];
#endif
uint64_t stage_wait_cycles[PH_N];
static uint64_t cons_seq;           // hart 0: next chunk to consume

static inline uint64_t cycles(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static inline uint8_t *slot(uint64_t i) { return (uint8_t *)TCM_BASE + (i % STAGE_DEPTH) * slot_bytes; }

static void copy(uint64_t dst, uint64_t src, size_t n) {
#if LLM_STAGE == 2
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));   // blocks until done
    FENCE();
    (void)cyc;
#else
    // Scalar word copy: GCC expands a memcpy call inline with RVV, and hart 1
    // (Rocket) has no vector unit. Chunk sizes are multiples of 8.
    volatile uint64_t *d = (volatile uint64_t *)dst;
    const volatile uint64_t *s = (const volatile uint64_t *)src;
    for (size_t k = 0; k < n / 8; k++) d[k] = s[k];
#endif
}

#if LLM_STAGE != 3
// Copy engine: libgloss calls __main on every hart but 0. Hart 1 runs the
// schedule; any others park.
void __main(void) {
    uint64_t h;
    __asm__ volatile("csrr %0, mhartid" : "=r"(h));
    if (h != 1) for (;;) __asm__ volatile("wfi");
    while (!go.v) ;
    FENCE();
    for (int k = 0; k < n_init; k++) copy(init_dst[k], init_src[k], init_len[k]);
    FENCE();
    init_done.v = 1;
    uint64_t busy = 0, bsp = 0, bhbm = 0;
    for (uint64_t i = 0;; i++) {
        const Chunk *c = &sched[i % n_sched];
#ifdef STAGE_SERIAL
        while (req.v <= i) ;
#else
        while (consumed.v + STAGE_DEPTH <= i) ;
#endif
        FENCE();
        uint64_t t0 = cycles();
        copy((uint64_t)slot(i), c->src, c->bytes);
        busy += cycles() - t0;
        if (c->from_sp) bsp += c->bytes; else bhbm += c->bytes;
        if ((i + 1) % n_sched == 0) {       // last chunk of a step: snapshot totals
            Snap *s = &snap[(i / n_sched) & 1];
            s->busy = busy; s->bsp = bsp; s->bhbm = bhbm; s->step = i / n_sched;
        }
        FENCE();
        produced.v = i + 1;
    }
}
#endif

int stage_init(const Model *m, const Placement *pl) {
    n_sched = 0; n_init = 0;
    slot_bytes = pl->chunk_max_bytes;
#ifdef TP_D2D
    const size_t tcm_limit = 96u * 1024u;      // tp.c's RX area starts at TCM + 96 KiB
#else
    const size_t tcm_limit = TCM_BYTES;
#endif
    if (STAGE_DEPTH * slot_bytes > tcm_limit) {
        plat_printf("stage: %d slots of %lu bytes do not fit the TCM\n", STAGE_DEPTH, (unsigned long)slot_bytes);
        return 1;
    }
    for (int id = 0; id < pl->n; id++) {
        const MatPlace *mp = &pl->mats[id];
        const uint8_t *blob_src = m->mats[id].pk;
        if (!blob_src) { plat_printf("stage: needs a v2 (packed) blob\n"); return 1; }
        mat_first[id] = n_sched;
        size_t off = 0;
        for (int c = 0; c < mp->nchunks; c++) {
            size_t b = place_chunk_bytes(mp, c);
            if (n_sched == MAX_CHUNKS || n_init == MAX_CHUNKS) { plat_printf("stage: too many chunks\n"); return 1; }
            Chunk *ch = &sched[n_sched++];
            ch->bytes = (uint32_t)b;
            ch->from_sp = c < mp->resident;
            if (ch->from_sp) {
                ch->src = SPAD_BASE + mp->spad_off + off;
                init_src[n_init] = (uint64_t)(blob_src + off) + HBM_ALIAS;
                init_dst[n_init] = ch->src;
                init_len[n_init++] = (uint32_t)b;
            } else {
                ch->src = (uint64_t)(blob_src + off) + HBM_ALIAS;
            }
            off += b;
        }
    }
    cons_seq = 0;
#if LLM_STAGE == 3
    for (int k = 0; k < n_init; k++) copy(init_dst[k], init_src[k], init_len[k]);
#else
    produced.v = consumed.v = init_done.v = 0;
#ifdef STAGE_SERIAL
    req.v = 0;
#endif
    FENCE();
    go.v = 1;
    while (!init_done.v) ;
    FENCE();
#endif
    return 0;
}

#if LLM_STAGE == 3
static uint64_t sync_busy, sync_bsp, sync_bhbm;
static Snap sync_snap[2];
#endif

void stage_matmul(const Model *m, int id, float *out, int ldo, QBuf x, int B) {
    const MatW *w = &m->mats[id];
    const int nch = (id + 1 < m->n_mats ? (int)mat_first[id + 1] : n_sched) - (int)mat_first[id];
    for (int c = 0; c < nch; c++) {
        const uint64_t i = cons_seq;
        const Chunk *ch = &sched[i % n_sched];
#if LLM_STAGE == 3
        uint64_t t0 = cycles();
        copy((uint64_t)slot(i), ch->src, ch->bytes);
        uint64_t dt = cycles() - t0;
        stage_wait_cycles[phase_cur] += dt;
        sync_busy += dt;
        if (ch->from_sp) sync_bsp += ch->bytes; else sync_bhbm += ch->bytes;
        if ((i + 1) % n_sched == 0) {
            Snap *s = &sync_snap[(i / n_sched) & 1];
            s->busy = sync_busy; s->bsp = sync_bsp; s->bhbm = sync_bhbm; s->step = i / n_sched;
        }
#else
#ifdef STAGE_DEBUG
        if (i < STAGE_DEBUG) plat_printf("SD %lu id=%d wait prod=%lu cyc=%lu\n", (unsigned long)i, id, (unsigned long)produced.v, (unsigned long)cycles());
#endif
#ifdef STAGE_SERIAL
        FENCE();
        req.v = i + 1;
#endif
        if (produced.v <= i) {
            uint64_t t0 = cycles();
            while (produced.v <= i) ;
            stage_wait_cycles[phase_cur] += cycles() - t0;
        }
        FENCE();
#endif
#ifdef STAGE_DEBUG
        if (i < STAGE_DEBUG) plat_printf("SD %lu got slot=%lx chunk=%d n=%d B=%d cyc=%lu\n", (unsigned long)i, (unsigned long)slot(i), c, w->n, B, (unsigned long)cycles());
#endif
        if (w->geo.nsl == 1)
            k_matmul_q8_packed(out + place_chunk_row0(&w->geo, c), ldo, x, slot(i), w->n, place_chunk_rows(&w->geo, c), B, m->gs);
        else
            chunk_matmul(&w->geo, c, slot(i), out, ldo, x, B, m->gs);
#ifdef STAGE_DEBUG
        if (i < STAGE_DEBUG) plat_printf("SD %lu done cyc=%lu\n", (unsigned long)i, (unsigned long)cycles());
#endif
#if LLM_STAGE != 3
        FENCE();
        consumed.v = i + 1;
#endif
        cons_seq = i + 1;
    }
}

void stage_step_dma(int step, uint64_t *busy, uint64_t *bsp, uint64_t *bhbm) {
#if LLM_STAGE == 3
    const Snap *sn = sync_snap;
#else
    const Snap *sn = snap;
#endif
    const Snap *s = &sn[step & 1], *p = &sn[(step + 1) & 1];
    uint64_t pb = 0, ps = 0, ph = 0;
    if (step > 0) { pb = p->busy; ps = p->bsp; ph = p->bhbm; }
    *busy = s->busy - pb; *bsp = s->bsp - ps; *bhbm = s->bhbm - ph;
}
#endif
