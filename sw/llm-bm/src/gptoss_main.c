// GPT-OSS one-layer driver (plans/M6.md): decode steps of one real layer on
// real dumped inputs and KV, or the classifier on the dumped final hidden states.
//
// Hosted:  gptoss <image> [-w win] [-b B] [-n steps] [-r 0|1|2] [-o 0|1|2] [-C bytes] [-X 1]
//                 [-s seed] [-O out.f32] [-q]
// Sweep mode: -w, -b, -r and -C take comma lists; one run loops over every
// combination (capacity outermost: the copy engine restarts only when the
// placement changes), so the data image is loaded once (plans/M6.md gate 5).
// Each point starts with
//   POINT <k> C=<bytes> win=<w> pos0=<p> B=<b> route=<r> only=<o> place=<P>
// -P placement policy (list): 0 attention first, then experts hottest first, then
// the router (plans/M6.md D4); 1 experts hottest first, then attention, then the
// router (user decision 2026-11-09: both orders in gate 5).
// and ends with its PHASE / WAIT / TOTAL lines.
// Bare:    the same options from LLM_ARGS; the image is at DATA_BASE + 4096
//          (tools/mkimage.py data image; loaded separately from the ELF).
//   -w  activation window (image win_pos[w]: the first timed position)
//   -b  sequences 0..B-1 (B <= 4)
//   -n  steps (default: the image's n_tok); step i is position win_pos[w] + i
//       with the dumped input hidden state of token win_pos[w] + i
//   -r  routing: 0 model (default), 1 fixed (experts 0..3), 2 uniform (seeded)
//   -o  0 whole layer, 1 attention only, 2 router + one expert (gate 3)
//   -C  scratchpad bytes for this layer's weights (placement, D4); default all
//   -O  hosted: write each step's layer output x [B][hidden] fp32 to this file
//   -T N -R r -M <file>   hosted TP emulation (plans/M6.md D6): rank r of N, a shard
//       image from pack_gptoss.py --tp N --rank r; bare: make TP=N CHIP=k
// TP extra lines (per step): XH <pos> <fnv1a32 of x> (must agree on every chip),
//   COLL <pos> <ar_att|ar_ffn|top1|gather> <push> <wait> <reduce>; classifier: TOP1 <b> <pos> <global argmax>
// Output:
//   ROUTE <b> <pos> <e0> <e1> .. <g0 bits> ..   chosen experts and gates
//   RECX <b> <pos> <fnv1a64 of x_b> <x_b[0] bits> <sum |x_b| bits>
//   FWD <pos> <cycles>     (gos_layer only)   PHASE / WAIT / DMA / TOTAL as llm
// Classifier image: RECB lines as llm (logits stats), CLSARG <b> <i> <argmax>.
// No auto-vectorization: GCC emits vfmv.f.s for float reductions (tools/check_vfmv.py).
#pragma GCC optimize ("no-tree-vectorize")
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gptoss.h"
#include "phase.h"
#include "place.h"
#include "platform.h"
#include "stage.h"
#include "stage_gos.h"
#include "stage.h"
#ifndef GOS_KV_BYPASS
#define GOS_KV_BYPASS 0      // 1: KV through the L2-bypass alias (tried in wave 5: no help)
#endif
#include "tp.h"

const char *const phase_names[PH_N] = {
    "router", "rmsnorm", "quant", "qkv", "rope", "attn", "wo", "gate_up", "down", "eltwise", "cls", "comm"
};
uint64_t phase_cycles[PH_N];
uint64_t phase_t0;
int phase_cur;

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t fnv64(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

#define MAXL 16
typedef struct {
    const char *img, *out;
    int wins[MAXL], nw, Bs[MAXL], nb, routes[MAXL], nr;
    long long caps[MAXL];
#ifdef GOS_PREFETCH
    long long pfs[MAXL];
    int nf;
#endif
    int pols[MAXL], np;
    int nc, steps, only, place_only, quiet, tp_n, tp_rank;
    const char *tp_shm;
    unsigned long long seed;
} Args;

static int ilist(const char *v, int *o) {
    int n = 0;
    while (*v && n < MAXL) { o[n++] = atoi(v); while (*v && *v != ',') v++; if (*v) v++; }
    return n;
}

static void parse(Args *a, int argc, char **argv) {
    memset(a, 0, sizeof *a);
    a->nw = a->nb = a->nr = a->nc = a->np = 1;
    a->Bs[0] = 1; a->steps = -1; a->caps[0] = -1; a->seed = 1;
#ifdef TP_D2D
    a->tp_n = NCHIP; a->tp_rank = CHIP_ID - 1;
#else
    a->tp_n = 1; a->tp_rank = 0;
#endif
    int i = 1;
    if (i < argc && argv[i][0] != '-') a->img = argv[i++];
    for (; i < argc; i++) {
        const char *o = argv[i];
        if (!strcmp(o, "-q")) { a->quiet = 1; continue; }
        if (o[0] != '-' || i + 1 >= argc) { plat_printf("bad option %s\n", o); plat_exit(1); }
        const char *v = argv[++i];
        switch (o[1]) {
            case 'w': a->nw = ilist(v, a->wins); break;
            case 'b': a->nb = ilist(v, a->Bs); break;
            case 'n': a->steps = atoi(v); break;
            case 'r': a->nr = ilist(v, a->routes); break;
            case 'o': a->only = atoi(v); break;
            case 'C': {
                a->nc = 0;
                while (*v && a->nc < MAXL) { a->caps[a->nc++] = atoll(v); while (*v && *v != ',') v++; if (*v) v++; }
                break;
            }
#ifdef GOS_PREFETCH
            case 'F': {         // E1-2 prefetch ring bytes, one per -C or one for all
                a->nf = 0;
                while (*v && a->nf < MAXL) { a->pfs[a->nf++] = atoll(v); while (*v && *v != ',') v++; if (*v) v++; }
                break;
            }
#endif
            case 'P': a->np = ilist(v, a->pols); break;
            case 'X': a->place_only = atoi(v); break;
            case 's': a->seed = strtoull(v, 0, 0); break;
            case 'O': a->out = v; break;
            case 'T': a->tp_n = atoi(v); break;
            case 'R': a->tp_rank = atoi(v); break;
            case 'M': a->tp_shm = v; break;
            default: plat_printf("unknown option %s\n", o); plat_exit(1);
        }
    }
}

#ifdef LLM_BARE
#ifndef LLM_ARGS
#define LLM_ARGS "-n", "2"
#endif
#ifndef DATA_BASE
#define DATA_BASE 0x84000000UL
#endif
#endif

static void *carve(uint8_t **p, size_t n) {
    void *r = *p;
    *p += (n + 63) & ~(size_t)63;
    return r;
}

static void record_logits(int b, const float *lg, int n, int pos) {
    int t1 = 0;
    for (int i = 1; i < n; i++) if (lg[i] > lg[t1]) t1 = i;
    int t2 = t1 == 0 ? 1 : 0;
    for (int i = 0; i < n; i++) if (i != t1 && lg[i] > lg[t2]) t2 = i;
    uint64_t h = fnv64(lg, (size_t)n * 4);
    plat_printf("RECB %d %d %d %d %08lx %08lx %08lx%08lx\n", b, pos, t1, t1, (unsigned long)fbits(lg[t1]),
                (unsigned long)fbits(lg[t1] - lg[t2]), (unsigned long)(h >> 32), (unsigned long)(h & 0xffffffffu));
}

int main(int argc, char **argv) {
    Args a;
#ifdef LLM_BARE
    char *bare_argv[] = { "gptoss", LLM_ARGS, NULL };
    argc = (int)(sizeof bare_argv / sizeof bare_argv[0]) - 1;
    argv = bare_argv;
#endif
#ifdef TP_D2D
    tp_early_init();                    // first thing (include/tp.h)
#endif
    parse(&a, argc, argv);
#if defined(LLM_BARE) && defined(GOS_BC) && defined(LLM_STAGE)
    { extern void gos_ipi_init(void); gos_ipi_init(); }
#endif
#ifdef LLM_BARE
    const void *img = (const void *)(DATA_BASE + 4096);
#else
    if (!a.img) { plat_printf("usage: gptoss <image> [options]\n"); return 1; }
    const void *img = plat_load_blob(a.img);
#endif
    static GosModel m;
    if (gos_bind(&m, img)) return 1;
    const GosHeader *h = m.h;
    const int H = h->hidden, cls = h->kind == GOS_CLS;
    int maxB = 0, maxpos0 = 0;
    for (int k = 0; k < a.nb; k++) {
        if (a.Bs[k] < 1 || a.Bs[k] > GOS_MAX_B || a.Bs[k] > h->n_seq) { plat_printf("bad -b %d\n", a.Bs[k]); return 1; }
        if (a.Bs[k] > maxB) maxB = a.Bs[k];
    }
    for (int k = 0; k < a.nw; k++) {
        if (a.wins[k] < 0 || a.wins[k] >= (cls ? 1 : h->n_win)) { plat_printf("bad -w %d\n", a.wins[k]); return 1; }
        if (!cls && h->win_pos[a.wins[k]] > maxpos0) maxpos0 = h->win_pos[a.wins[k]];
    }
    if (cls) a.nr = 1;
    const int htp = h->tp_n < 1 ? 1 : h->tp_n, tp = htp > 1;
    if (htp != a.tp_n || h->tp_rank != a.tp_rank) {
        plat_printf("tp: image is shard %d of %d, run is rank %d of %d\n", h->tp_rank, htp, a.tp_rank, a.tp_n);
        return 1;
    }
    if (tp && tp_init(htp, h->tp_rank, (size_t)GOS_MAX_B * H, GOS_MAX_B, a.tp_shm)) return 1;
    const int steps = a.steps < 0 || a.steps > h->n_tok ? h->n_tok : a.steps;
    // KV / score row stride, padded to 64 floats: rows 256-B aligned, and attention
    // can run full-VLMAX chunks up to the padded end (M6 gate 4 F2 hang: partial
    // tails on unaligned rows at pos 2048+11).
    const int S = (maxpos0 + steps + 63) & ~63;

    static MatPlace mp[GM_EXPERT0 + 2 * GOS_MAX_E];
    static int order[GM_EXPERT0 + 2 * GOS_MAX_E];

    // state, sized for the largest B and window
    static GosState s;
    memset(&s, 0, sizeof s);
    s.S = S; s.only = a.only;
    const int QD = cls ? 0 : m.q_dim, KVD = cls ? 0 : m.kv_dim, I = h->inter, E = h->n_experts;
    const int B0 = maxB;
    size_t need = cls ? (size_t)B0 * (H * 16 + (size_t)h->vocab * 4) + 4096 : gos_state_bytes(&m, B0, S);
    uint8_t *p = plat_arena(need), *p0 = p;
    s.x = carve(&p, 4L * B0 * H); s.xb = carve(&p, 4L * B0 * H); s.xb2 = carve(&p, 4L * B0 * H);
    s.xq.q = carve(&p, (size_t)B0 * H); s.xq.s = carve(&p, 4L * B0 * H / 32);
    float *logits = 0;
    if (cls) logits = carve(&p, 4L * B0 * h->vocab);
    else {
        s.q = carve(&p, 4L * B0 * QD); s.k = carve(&p, 4L * B0 * KVD); s.v = carve(&p, 4L * B0 * KVD);
        s.att = carve(&p, 4L * B0 * h->n_heads * S);
        s.moe = carve(&p, 4L * B0 * H); s.hb = carve(&p, 8L * B0 * I); s.hact = carve(&p, 4L * B0 * I);
        s.y = carve(&p, 4L * B0 * H); s.rlog = carve(&p, 4L * B0 * E);
        s.aq.q = carve(&p, (size_t)B0 * QD); s.aq.s = carve(&p, 4L * B0 * QD / 32);
        s.hq.q = carve(&p, (size_t)B0 * I); s.hq.s = carve(&p, 4L * B0 * I / 32);
        s.kc = carve(&p, 4L * B0 * S * KVD); s.vc = carve(&p, 4L * B0 * S * KVD);
#if defined(LLM_BARE) && GOS_KV_BYPASS
        // KV through the L2-bypass alias (mempress builds): every KV access (dump copy,
        // kv_store, attention) is uncached, so the ~8 MB/step K/V stream no longer
        // thrashes the 512 KiB L2 (M6 F2 deadlock, results/m6/diag3). KV is direct
        // compute-path DRAM traffic in the model too (plans/M4.md S5).
        s.kc = (float *)((uintptr_t)s.kc + HBM_ALIAS); s.vc = (float *)((uintptr_t)s.vc + HBM_ALIAS);
#endif
    }
    if ((size_t)(p - p0) > need) { plat_printf("arena overflow %lu > %lu\n", (unsigned long)(p - p0), (unsigned long)need); return 1; }

#ifndef LLM_BARE
    FILE *fo = a.out ? fopen(a.out, "wb") : 0;
#endif
    plat_printf("gptoss: %s layer=%d %s hidden=%d heads=%d/%d experts=%d/%d steps=%d only=%d points=%d\n",
                cls ? "classifier" : "layer", h->layer, h->sliding_window ? "sliding" : "full", H, h->n_heads,
                h->n_kv_heads, h->top_k, E, steps, a.only, a.np * a.nc * a.nw * a.nb * a.nr);
    int point = 0;
    for (int ip = 0; ip < a.np; ip++)
    for (int ic = 0; ic < a.nc; ic++) {
        // placement order: -P 0 attention, experts hottest first, router (D4);
        // -P 1 experts hottest first, attention, router
        const int pol = a.pols[ip];
        int no = 0;
        if (cls) order[no++] = 0;
        else {
            if (pol == 0) for (int i = GM_WQ; i <= GM_WO; i++) order[no++] = i;
            for (int k = 0; k < h->n_experts; k++) { order[no++] = GM_GU(m.expert_order[k]); order[no++] = GM_DN(m.expert_order[k]); }
            if (pol == 1) for (int i = GM_WQ; i <= GM_WO; i++) order[no++] = i;
            order[no++] = GM_WR;
        }
        Placement pl = { .mats = mp, .n = m.n_mats };
        for (int i = 0; i < m.n_mats; i++) mp[i] = m.mats[i].geo;
        size_t cap = a.caps[ic] < 0 ? (size_t)SPAD_BYTES : (size_t)a.caps[ic];
#ifdef GOS_PREFETCH
        size_t pf = 0;
        if (a.nf) {
            if (a.nf != 1 && a.nf != a.nc) { plat_printf("-F: one value, or one per -C\n"); return 1; }
            pf = (size_t)a.pfs[a.nf == 1 ? 0 : ic];
        }
        if (pf > (size_t)SPAD_BYTES) { plat_printf("-F larger than the scratchpad\n"); return 1; }
        gos_pf_bytes = pf;
        if (cap > (size_t)SPAD_BYTES - pf) {
            if (a.caps[ic] >= 0) plat_printf("warning: -C %lu + -F %lu exceed the scratchpad, C clamped\n",
                                             (unsigned long)cap, (unsigned long)pf);
            cap = SPAD_BYTES - pf;
        }
#endif
#ifdef LLM_STAGE
#ifdef TP_SPAD_RESERVE
        if (cap > (size_t)SPAD_BYTES - TP_SPAD_RESERVE) cap = SPAD_BYTES - TP_SPAD_RESERVE;   // tp.c RX area
#endif
        if (cap > (size_t)SPAD_BYTES) {
            plat_printf("warning: -C %lu larger than the scratchpad, clamped\n", (unsigned long)cap);
            cap = SPAD_BYTES;
        }
#endif
        place_priority(&pl, cap, order);
        int nch = 0;
        for (int i = 0; i < pl.n; i++) nch += mp[i].nchunks;
        if (!a.quiet || a.place_only)
            for (int i = 0; i < pl.n; i++)
                plat_printf("PLACE_T %d %d/%d P=%d ns=%d nsl=%d bytes=%lu\n", i, mp[i].resident, mp[i].nchunks,
                            mp[i].P, mp[i].ns, mp[i].nsl, (unsigned long)mp[i].bytes);
        plat_printf("PLACE C=%lu resident=%lu spilled=%lu weights=%lu chunks=%d slot=%lu depth=%d\n",
                    (unsigned long)pl.cap, (unsigned long)pl.resident, (unsigned long)pl.spilled,
                    (unsigned long)pl.weights, nch, (unsigned long)pl.chunk_max_bytes, STAGE_DEPTH);
        if (a.place_only) continue;
#ifdef LLM_STAGE
        if (stage_init_gos(&m, &pl, a.only)) return 1;
#endif
        for (int iw = 0; iw < a.nw; iw++)
        for (int ib = 0; ib < a.nb; ib++)
        for (int ir = 0; ir < a.nr; ir++) {
            const int w = a.wins[iw], B = a.Bs[ib];
            const int pos0 = cls ? 0 : h->win_pos[w];
            s.B = B; s.route = a.routes[ir]; s.rng = a.seed ? a.seed : 1;
            if (!cls)               // dumped KV for positions 0 .. pos0 - 1 (untimed)
                for (int b = 0; b < B; b++)
                    for (int t = 0; t < pos0; t++) {
                        const size_t o = ((size_t)b * pos0 + t) * KVD;
                        k_kv_store(s.kc + (size_t)b * S * KVD, s.vc + (size_t)b * S * KVD,
                                   m.k_dump[w] + o, m.v_dump[w] + o, t, S, KVD, 1);
                    }
            memset(phase_cycles, 0, sizeof phase_cycles);
#ifdef LLM_STAGE
            memset(stage_wait_cycles, 0, sizeof(uint64_t) * PH_N);
#endif
#ifdef GOS_PREFETCH
            plat_printf("POINT %d C=%lu win=%d pos0=%d B=%d route=%d only=%d place=%d pf=%lu\n", point++,
                        (unsigned long)pl.cap, w, pos0, B, s.route, a.only, pol, (unsigned long)pf);
#else
            plat_printf("POINT %d C=%lu win=%d pos0=%d B=%d route=%d only=%d place=%d\n", point++, (unsigned long)pl.cap,
                        w, pos0, B, s.route, a.only, pol);
#endif
            uint64_t t_start = plat_cycles();
            for (int i = 0; i < steps; i++) {
                const int pos = pos0 + i;
                const float *src = cls ? m.cls_x : m.x_in[w];
                for (int b = 0; b < B; b++)
                    memcpy(s.x + (size_t)b * H, src + ((size_t)b * h->n_tok + i) * H, 4L * H);
                if (tp) tp_barrier();          // every chip starts the step together (untimed)
                int top[GOS_MAX_B];
                uint64_t t0 = plat_cycles();
                if (cls) {
                    gos_cls(&m, &s, s.x, logits);
                    if (tp) {                   // global argmax: part of the step (M5 T3)
                        PHASE_BEGIN(PH_COMM);
                        tp_argmax(logits, h->vocab, h->vocab, h->vocab_off, B, top);
                        PHASE_END(PH_COMM);
                    }
                } else gos_layer(&m, &s, pos);
                uint64_t dt = plat_cycles() - t0;
                if (tp) {
                    if (cls) for (int b = 0; b < B; b++) plat_printf("TOP1 %d %d %d\n", b, pos, top[b]);
                    else {
                        const uint8_t *xb8 = (const uint8_t *)s.x;
                        uint32_t hh = 2166136261u;
                        for (size_t k = 0; k < (size_t)B * H * 4; k++) hh = (hh ^ xb8[k]) * 16777619u;
                        plat_printf("XH %d %08lx\n", pos, (unsigned long)hh);
                    }
                    for (int k = 0; k < TC_N; k++)
                        plat_printf("COLL %d %s %lu %lu %lu\n", pos, tp_coll_names[k], (unsigned long)tp_coll[k].push,
                                    (unsigned long)tp_coll[k].wait, (unsigned long)tp_coll[k].red);
                    tp_reset_stats();
                }
                for (int b = 0; b < B; b++) {
                    if (cls) { record_logits(b, logits + (size_t)b * h->vocab, h->vocab, pos); continue; }
                    const float *xb = s.x + (size_t)b * H;
                    float sa = 0.0f;
                    for (int j = 0; j < H; j++) sa += xb[j] < 0 ? -xb[j] : xb[j];
                    uint64_t hx = fnv64(xb, 4L * H);
                    if (a.only != ONLY_ATTN) {
                        plat_printf("ROUTE %d %d", b, pos);
                        for (int j = 0; j < h->top_k; j++) plat_printf(" %d", s.ids[b][j]);
                        for (int j = 0; j < h->top_k; j++) plat_printf(" %08lx", (unsigned long)fbits(s.gates[b][j]));
                        plat_printf("\n");
                    }
                    plat_printf("RECX %d %d %08lx%08lx %08lx %08lx\n", b, pos, (unsigned long)(hx >> 32),
                                (unsigned long)(hx & 0xffffffffu), (unsigned long)fbits(xb[0]), (unsigned long)fbits(sa));
                }
#ifndef LLM_BARE
                if (fo) fwrite(cls ? logits : s.x, 4, cls ? (size_t)B * h->vocab : (size_t)B * H, fo);
#endif
                plat_printf("FWD %d %lu\n", pos, (unsigned long)dt);
#ifdef LLM_STAGE
                {
                    uint64_t busy, bsp, bhbm;
                    stage_gos_step_dma(&busy, &bsp, &bhbm);
                    plat_printf("DMA %lu %lu %lu\n", (unsigned long)busy, (unsigned long)bsp, (unsigned long)bhbm);
                }
#endif
            }
            uint64_t total = plat_cycles() - t_start;
            for (int ph = 0; ph < PH_N; ph++) plat_printf("PHASE %s %lu\n", phase_names[ph], (unsigned long)phase_cycles[ph]);
#ifdef LLM_STAGE
            for (int ph = 0; ph < PH_N; ph++) plat_printf("WAIT %s %lu\n", phase_names[ph], (unsigned long)stage_wait_cycles[ph]);
#endif
            plat_printf("TOTAL %lu %d %d\n", (unsigned long)total, steps, B);
        }
    }
#ifndef LLM_BARE
    if (fo) fclose(fo);
#endif
    plat_printf("DONE %d\n", point);
    if (tp) tp_barrier();               // print before the final barrier (M5: peers abort when one exits)
    return 0;
}
