// GPT-OSS whole-model decode driver (plans/M7.md W1/W3): embedding, every layer
// (src/gptoss.c gos_layer), final norm, classifier and argmax, tensor-parallel over
// the chips (src/tp.c), from a per-chip container (include/gptoss_model.h,
// tools/pack_gptoss_model.py). The KV cache of positions 0 .. pos0-1 is HF's
// (prefilled, untimed); decode runs positions pos0 .. pos0 + steps - 1.
//
// Hosted:  gptoss_model <image.gosm> [-b B] [-n steps] [-f 0|1] [-L layers] [-O out.f32] [-q]
//                       [-T N -R r -M shm]
// Bare:    the same options from LLM_ARGS; the container is at DATA_BASE + 4096.
//   -b  sequences 0..B-1 (B <= 4)
//   -n  decode steps (default: the image's n_tok)
//   -f  1 teacher-forced (default): step i feeds the real token at pos0 + i;
//       0 free-running: step 0 feeds the real token, later steps our own argmax
//   -L  run only the first L layers (debug; the tokens are then meaningless)
//   -O  hosted: per step, the final-normed hidden state [B][hidden] f32 (vs the dump's cls_x)
// Output per step:
//   XH <pos> <fnv1a32 of x after the last layer>   (TP: must agree on every chip)
//   TOK <b> <pos> <input token> <our argmax> <HF argmax> <match 0|1>
//   LCYC <pos> <cycles of layer 0> .. <layer L-1>
//   COLL <pos> <ar_att|ar_ffn|top1|gather> <push> <wait> <reduce>   (summed over the layers)
//   STEP <pos> <cycles: embedding + layers + norm + classifier + argmax> <classifier part>
// At the end: PHASE / TOTAL as gptoss, then MATCH <ours == HF> <checked> and DONE.
// No auto-vectorization: GCC emits vfmv.f.s for float reductions (tools/check_vfmv.py).
#pragma GCC optimize ("no-tree-vectorize")
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gptoss.h"
#include "gptoss_model.h"
#include "phase.h"
#include "platform.h"
#include "stage.h"
#include "stage_gos.h"
#include "tp.h"

#ifdef LLM_STAGE
#error "gptoss_model: staging (the copy engine) is not supported yet; build without STAGE"
#endif

const char *const phase_names[PH_N] = {
    "router", "rmsnorm", "quant", "qkv", "rope", "attn", "wo", "gate_up", "down", "eltwise", "cls", "comm"
};
uint64_t phase_cycles[PH_N];
uint64_t phase_t0;
int phase_cur;

#ifdef LLM_BARE
#ifndef LLM_ARGS
#define LLM_ARGS "-n", "2"
#endif
#ifndef DATA_BASE
#define DATA_BASE 0x84000000UL
#endif
#ifndef GOSM_DRAM_END
#define GOSM_DRAM_END 0x200000000UL    // 6 GiB of target DRAM from 0x8000_0000 (D1 and N8 images)
#endif
#endif

typedef struct {
    const char *img, *out;
    int B, steps, teacher, nlayers, quiet, tp_n, tp_rank;
    const char *tp_shm;
} Args;

static void parse(Args *a, int argc, char **argv) {
    memset(a, 0, sizeof *a);
    a->B = 1; a->steps = -1; a->teacher = 1; a->nlayers = -1;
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
            case 'b': a->B = atoi(v); break;
            case 'n': a->steps = atoi(v); break;
            case 'f': a->teacher = atoi(v); break;
            case 'L': a->nlayers = atoi(v); break;
            case 'O': a->out = v; break;
            case 'T': a->tp_n = atoi(v); break;
            case 'R': a->tp_rank = atoi(v); break;
            case 'M': a->tp_shm = v; break;
            default: plat_printf("unknown option %s\n", o); plat_exit(1);
        }
    }
}

static void *carve(uint8_t **p, size_t n) {
    void *r = *p;
    *p += (n + 63) & ~(size_t)63;
    return r;
}

static inline float bf16f(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f;
    memcpy(&f, &w, 4);
    return f;
}

static GosModel lm[GOSM_MAXL];
static GosModel mc;

int main(int argc, char **argv) {
    Args a;
#ifdef LLM_BARE
    char *bare_argv[] = { "gptoss_model", LLM_ARGS, NULL };
    argc = (int)(sizeof bare_argv / sizeof bare_argv[0]) - 1;
    argv = bare_argv;
#endif
#ifdef TP_D2D
    tp_early_init();                    // first thing (include/tp.h)
#endif
    parse(&a, argc, argv);
#ifdef LLM_BARE
    const uint8_t *base = (const uint8_t *)(DATA_BASE + 4096);
#else
    if (!a.img) { plat_printf("usage: gptoss_model <image.gosm> [options]\n"); return 1; }
    const uint8_t *base = plat_load_blob(a.img);
#endif
    const GosmHeader *g = (const GosmHeader *)base;
    if (g->magic != GOSM_MAGIC || g->version != GOSM_VERSION || g->n_layers < 1 || g->n_layers > GOSM_MAXL) {
        plat_printf("gosm: bad container magic/version/layers %x/%u/%d\n", g->magic, g->version, g->n_layers);
        return 1;
    }
    const int htp = g->tp_n < 1 ? 1 : g->tp_n, tp = htp > 1;
    if (htp != a.tp_n || g->tp_rank != a.tp_rank) {
        plat_printf("tp: image is shard %d of %d, run is rank %d of %d\n", g->tp_rank, htp, a.tp_rank, a.tp_n);
        return 1;
    }
    const int NL = a.nlayers < 0 || a.nlayers > g->n_layers ? g->n_layers : a.nlayers;
    const int H = g->hidden, B = a.B;
    if (B < 1 || B > GOS_MAX_B || B > g->n_seq) { plat_printf("bad -b %d\n", B); return 1; }
    const int steps = a.steps < 0 || a.steps > g->n_tok ? g->n_tok : a.steps;
    for (int l = 0; l < NL; l++) {
        if (gos_bind(&lm[l], base + g->layer_off[l])) { plat_printf("gosm: layer %d\n", l); return 1; }
        const GosHeader *h = lm[l].h;
        if (h->kind != GOS_LAYER || h->layer != l || h->hidden != H || h->n_win != 1 || h->win_pos[0] != g->pos0 ||
            h->tp_n != g->tp_n || h->tp_rank != g->tp_rank) {
            plat_printf("gosm: layer image %d inconsistent\n", l);
            return 1;
        }
    }
    if (gos_bind(&mc, base + g->cls_off) || mc.h->kind != GOS_CLS) { plat_printf("gosm: classifier\n"); return 1; }
    const uint16_t *emb = (const uint16_t *)(base + g->emb_off);
    const float *norm = (const float *)(base + g->norm_off);
    const int32_t *tok = (const int32_t *)(base + g->tok_off), *hf = (const int32_t *)(base + g->hf_off);
    const int VL = mc.h->vocab, voff = mc.h->vocab_off;

    if (tp && tp_init(htp, g->tp_rank, (size_t)GOS_MAX_B * H, GOS_MAX_B, a.tp_shm)) return 1;

    // KV / score row stride padded to 64 floats (as gptoss_main.c)
    const int S = (g->pos0 + steps + 63) & ~63;
    const GosModel *m0 = &lm[0];
    const int QD = m0->q_dim, KVD = m0->kv_dim, I = m0->h->inter, E = m0->h->n_experts;
    const size_t kvb = 4L * B * S * KVD;
    size_t need = gos_state_bytes(m0, B, S) + 2 * kvb * (size_t)NL + 4L * B * VL + 4L * B * H + 64 * 64;
#ifdef LLM_BARE
    uint8_t *p = (uint8_t *)(((uintptr_t)base + g->total + 4095) & ~(uintptr_t)4095);
    if ((uintptr_t)p + need > GOSM_DRAM_END) {
        plat_printf("gosm: state (%lu B at %lx) runs past target DRAM\n", (unsigned long)need, (unsigned long)(uintptr_t)p);
        return 1;
    }
#else
    uint8_t *p = plat_arena(need);
#endif
    uint8_t *p0 = p;
    static GosState s;
    memset(&s, 0, sizeof s);
    s.S = S; s.B = B; s.route = ROUTE_MODEL; s.only = ONLY_ALL; s.rng = 1;
    s.x = carve(&p, 4L * B * H); s.xb = carve(&p, 4L * B * H); s.xb2 = carve(&p, 4L * B * H);
    s.xq.q = carve(&p, (size_t)B * H); s.xq.s = carve(&p, 4L * B * H / 32);
    s.q = carve(&p, 4L * B * QD); s.k = carve(&p, 4L * B * KVD); s.v = carve(&p, 4L * B * KVD);
    s.att = carve(&p, 4L * B * m0->h->n_heads * S);
    s.moe = carve(&p, 4L * B * H); s.hb = carve(&p, 8L * B * I); s.hact = carve(&p, 4L * B * I);
    s.y = carve(&p, 4L * B * H); s.rlog = carve(&p, 4L * B * E);
    s.aq.q = carve(&p, (size_t)B * QD); s.aq.s = carve(&p, 4L * B * QD / 32);
    s.hq.q = carve(&p, (size_t)B * I); s.hq.s = carve(&p, 4L * B * I / 32);
    float *logits = carve(&p, 4L * B * VL);
    float *kc[GOSM_MAXL], *vc[GOSM_MAXL];
    for (int l = 0; l < NL; l++) { kc[l] = carve(&p, kvb); vc[l] = carve(&p, kvb); }
    if ((size_t)(p - p0) > need) { plat_printf("arena overflow %lu > %lu\n", (unsigned long)(p - p0), (unsigned long)need); return 1; }

    plat_printf("gptoss_model: layers=%d/%d tp=%d/%d pos0=%d B=%d steps=%d %s hidden=%d vocab=%d (local %d at %d) S=%d state=%lu\n",
                NL, g->n_layers, g->tp_rank, htp, g->pos0, B, steps, a.teacher ? "teacher-forced" : "free-running",
                H, g->vocab, VL, voff, S, (unsigned long)need);

    // prefill: HF's K/V of positions 0 .. pos0 - 1 for every layer (untimed)
    for (int l = 0; l < NL; l++) {
        const int kd = lm[l].kv_dim;
        for (int b = 0; b < B; b++)
            for (int t = 0; t < g->pos0; t++) {
                const size_t o = ((size_t)b * g->pos0 + t) * kd;
                k_kv_store(kc[l] + (size_t)b * S * kd, vc[l] + (size_t)b * S * kd,
                           lm[l].k_dump[0] + o, lm[l].v_dump[0] + o, t, S, kd, 1);
            }
    }
    plat_printf("prefill done\n");

#ifndef LLM_BARE
    FILE *fo = a.out ? fopen(a.out, "wb") : 0;
#endif
    memset(phase_cycles, 0, sizeof phase_cycles);
    if (tp) tp_reset_stats();
    int cur[GOS_MAX_B], top[GOS_MAX_B], follow[GOS_MAX_B], match = 0, checked = 0;
    for (int b = 0; b < B; b++) follow[b] = 1;   // free-running: still on the real text
    uint64_t lcyc[GOSM_MAXL];
    uint64_t t_start = plat_cycles();
    for (int i = 0; i < steps; i++) {
        const int pos = g->pos0 + i;
        for (int b = 0; b < B; b++) {
            const int real = tok[(size_t)b * (g->n_tok + 1) + i];
            cur[b] = (a.teacher || i == 0) ? real : top[b];
            if (cur[b] != real) follow[b] = 0;
            const uint16_t *row = emb + (size_t)cur[b] * H;
            for (int j = 0; j < H; j++) s.x[(size_t)b * H + j] = bf16f(row[j]);
        }
        if (tp) tp_barrier();              // every chip starts the step together (untimed)
        const uint64_t t0 = plat_cycles();
        for (int l = 0; l < NL; l++) {
            const uint64_t tl = plat_cycles();
            s.kc = kc[l]; s.vc = vc[l];
            gos_layer(&lm[l], &s, pos);
            lcyc[l] = plat_cycles() - tl;
        }
        uint32_t xh = 2166136261u;
        {
            const uint8_t *x8 = (const uint8_t *)s.x;
            for (size_t k = 0; k < (size_t)B * H * 4; k++) xh = (xh ^ x8[k]) * 16777619u;
        }
        const uint64_t tc = plat_cycles();
        PHASE_BEGIN(PH_RMSNORM);
        k_rmsnorm(s.xb, s.x, norm, H, H, B);
        PHASE_END(PH_RMSNORM);
        gos_cls(&mc, &s, s.xb, logits);
        PHASE_BEGIN(PH_COMM);
        if (tp) tp_argmax(logits, VL, VL, voff, B, top);
        else for (int b = 0; b < B; b++) top[b] = k_argmax(logits + (size_t)b * VL, VL);
        PHASE_END(PH_COMM);
        const uint64_t t1 = plat_cycles();

        plat_printf("XH %d %08lx\n", pos, (unsigned long)xh);
        for (int b = 0; b < B; b++) {
            const int want = hf[(size_t)b * g->n_tok + i];
            const int ok = NL == g->n_layers && top[b] == want;
            // free-running: HF's argmax is only comparable while we still follow the real text
            if (follow[b]) { checked++; match += ok; }
            plat_printf("TOK %d %d %d %d %d %d\n", b, pos, cur[b], top[b], want, ok);
        }
        if (!a.quiet) {
            plat_printf("LCYC %d", pos);
            for (int l = 0; l < NL; l++) plat_printf(" %lu", (unsigned long)lcyc[l]);
            plat_printf("\n");
        }
        if (tp) {
            for (int k = 0; k < TC_N; k++)
                plat_printf("COLL %d %s %lu %lu %lu\n", pos, tp_coll_names[k], (unsigned long)tp_coll[k].push,
                            (unsigned long)tp_coll[k].wait, (unsigned long)tp_coll[k].red);
            tp_reset_stats();
        }
        plat_printf("STEP %d %lu %lu\n", pos, (unsigned long)(t1 - t0), (unsigned long)(t1 - tc));
#ifndef LLM_BARE
        if (fo) fwrite(s.xb, 4, (size_t)B * H, fo);
#endif
    }
    const uint64_t total = plat_cycles() - t_start;
    for (int ph = 0; ph < PH_N; ph++) plat_printf("PHASE %s %lu\n", phase_names[ph], (unsigned long)phase_cycles[ph]);
    plat_printf("TOTAL %lu %d %d\n", (unsigned long)total, steps, B);
    plat_printf("MATCH %d %d\n", match, checked);
#ifndef LLM_BARE
    if (fo) fclose(fo);
#endif
    plat_printf("DONE 1\n");
    if (tp) tp_barrier();               // print before the final barrier (M5: peers abort when one exits)
    return 0;
}
