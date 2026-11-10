// GPT-OSS one-layer driver (plans/M6.md): decode steps of one real layer on
// real dumped inputs and KV, or the classifier on the dumped final hidden states.
//
// Hosted:  gptoss <image> [-w win] [-b B] [-n steps] [-r 0|1|2] [-o 0|1|2] [-C bytes] [-X 1]
//                 [-s seed] [-O out.f32] [-q]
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

typedef struct {
    const char *img, *out;
    int win, B, steps, route, only, place_only, quiet;
    long long cap;
    unsigned long long seed;
} Args;

static void parse(Args *a, int argc, char **argv) {
    memset(a, 0, sizeof *a);
    a->B = 1; a->steps = -1; a->cap = -1; a->seed = 1;
    int i = 1;
    if (i < argc && argv[i][0] != '-') a->img = argv[i++];
    for (; i < argc; i++) {
        const char *o = argv[i];
        if (!strcmp(o, "-q")) { a->quiet = 1; continue; }
        if (o[0] != '-' || i + 1 >= argc) { plat_printf("bad option %s\n", o); plat_exit(1); }
        const char *v = argv[++i];
        switch (o[1]) {
            case 'w': a->win = atoi(v); break;
            case 'b': a->B = atoi(v); break;
            case 'n': a->steps = atoi(v); break;
            case 'r': a->route = atoi(v); break;
            case 'o': a->only = atoi(v); break;
            case 'C': a->cap = atoll(v); break;
            case 'X': a->place_only = atoi(v); break;
            case 's': a->seed = strtoull(v, 0, 0); break;
            case 'O': a->out = v; break;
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
    parse(&a, argc, argv);
#ifdef LLM_BARE
    const void *img = (const void *)(DATA_BASE + 4096);
#else
    if (!a.img) { plat_printf("usage: gptoss <image> [options]\n"); return 1; }
    const void *img = plat_load_blob(a.img);
#endif
    static GosModel m;
    if (gos_bind(&m, img)) return 1;
    const GosHeader *h = m.h;
    const int H = h->hidden, B = a.B, cls = h->kind == GOS_CLS;
    if (B < 1 || B > GOS_MAX_B || B > h->n_seq || a.win < 0 || a.win >= (cls ? 1 : h->n_win)) {
        plat_printf("bad -b/-w for this image (n_seq %d, n_win %d)\n", h->n_seq, h->n_win);
        return 1;
    }
    const int steps = a.steps < 0 || a.steps > h->n_tok ? h->n_tok : a.steps;
    const int pos0 = cls ? 0 : h->win_pos[a.win];
    const int S = pos0 + steps;

    // placement (D4): attention, experts hottest first, router
    static MatPlace mp[GM_EXPERT0 + 2 * GOS_MAX_E];
    static int order[GM_EXPERT0 + 2 * GOS_MAX_E];
    Placement pl = { .mats = mp, .n = m.n_mats };
    for (int i = 0; i < m.n_mats; i++) mp[i] = m.mats[i].geo;
    int no = 0;
    if (cls) order[no++] = 0;
    else {
        for (int i = GM_WQ; i <= GM_WO; i++) order[no++] = i;
        for (int k = 0; k < h->n_experts; k++) { order[no++] = GM_GU(m.expert_order[k]); order[no++] = GM_DN(m.expert_order[k]); }
        order[no++] = GM_WR;
    }
    size_t cap = a.cap < 0 ? (size_t)SPAD_BYTES : (size_t)a.cap;
#ifdef LLM_STAGE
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
    if (a.place_only) return 0;

    // state
    static GosState s;
    memset(&s, 0, sizeof s);
    s.B = B; s.S = S; s.route = a.route; s.only = a.only; s.rng = a.seed ? a.seed : 1;
    const int QD = cls ? 0 : m.q_dim, KVD = cls ? 0 : m.kv_dim, I = h->inter, E = h->n_experts;
    size_t need = cls ? (size_t)B * (H * 6 + (size_t)h->vocab * 4) + 4096 : gos_state_bytes(&m, B, S);
    uint8_t *p = plat_arena(need), *p0 = p;
    s.x = carve(&p, 4L * B * H); s.xb = carve(&p, 4L * B * H); s.xb2 = carve(&p, 4L * B * H);
    s.xq.q = carve(&p, (size_t)B * H); s.xq.s = carve(&p, 4L * B * H / 32);
    float *logits = 0;
    if (cls) logits = carve(&p, 4L * B * h->vocab);
    else {
        s.q = carve(&p, 4L * B * QD); s.k = carve(&p, 4L * B * KVD); s.v = carve(&p, 4L * B * KVD);
        s.att = carve(&p, 4L * B * h->n_heads * S);
        s.moe = carve(&p, 4L * B * H); s.hb = carve(&p, 8L * B * I); s.hact = carve(&p, 4L * B * I);
        s.y = carve(&p, 4L * B * H); s.rlog = carve(&p, 4L * B * E);
        s.aq.q = carve(&p, (size_t)B * QD); s.aq.s = carve(&p, 4L * B * QD / 32);
        s.hq.q = carve(&p, (size_t)B * I); s.hq.s = carve(&p, 4L * B * I / 32);
        s.kc = carve(&p, 4L * B * S * KVD); s.vc = carve(&p, 4L * B * S * KVD);
        // dumped KV for positions 0 .. pos0 - 1 (untimed)
        for (int b = 0; b < B; b++)
            for (int t = 0; t < pos0; t++) {
                const size_t o = ((size_t)b * pos0 + t) * KVD;
                k_kv_store(s.kc + (size_t)b * S * KVD, s.vc + (size_t)b * S * KVD,
                           m.k_dump[a.win] + o, m.v_dump[a.win] + o, t, S, KVD, 1);
            }
    }
    if ((size_t)(p - p0) > need) { plat_printf("arena overflow %lu > %lu\n", (unsigned long)(p - p0), (unsigned long)need); return 1; }

#ifdef LLM_STAGE
    if (stage_init_gos(&m, &pl, a.only)) return 1;
#endif
    plat_printf("gptoss: %s layer=%d %s hidden=%d heads=%d/%d experts=%d/%d B=%d win=%d pos0=%d steps=%d route=%d only=%d\n",
                cls ? "classifier" : "layer", h->layer, h->sliding_window ? "sliding" : "full", H, h->n_heads,
                h->n_kv_heads, h->top_k, E, B, a.win, pos0, steps, a.route, a.only);

#ifndef LLM_BARE
    FILE *fo = a.out ? fopen(a.out, "wb") : 0;
#endif
    uint64_t t_start = plat_cycles();
    for (int i = 0; i < steps; i++) {
        const int pos = pos0 + i;
        const float *src = cls ? m.cls_x : m.x_in[a.win];
        for (int b = 0; b < B; b++)
            memcpy(s.x + (size_t)b * H, src + ((size_t)b * h->n_tok + i) * H, 4L * H);
        uint64_t t0 = plat_cycles();
        if (cls) gos_cls(&m, &s, s.x, logits);
        else gos_layer(&m, &s, pos);
        uint64_t dt = plat_cycles() - t0;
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
#ifndef LLM_BARE
    if (fo) fclose(fo);
#endif
    for (int ph = 0; ph < PH_N; ph++) plat_printf("PHASE %s %lu\n", phase_names[ph], (unsigned long)phase_cycles[ph]);
#ifdef LLM_STAGE
    for (int ph = 0; ph < PH_N; ph++) plat_printf("WAIT %s %lu\n", phase_names[ph], (unsigned long)stage_wait_cycles[ph]);
#endif
    plat_printf("TOTAL %lu %d %d\n", (unsigned long)total, steps, B);
    return 0;
}
