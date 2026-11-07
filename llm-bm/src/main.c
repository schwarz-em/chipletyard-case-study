// llm-bm driver: greedy decoding of B prompts in lockstep, mirroring upstream
// runq.c generate() per sequence.
//
// Hosted (x86, Spike+pk):  llm <blob> [-n steps] [-p i,j,..] [-s seq_stride] [-e 0|1] [-q]
//                                 [-c <check blob>] [-f 0|1]
// Bare metal: the same options come from compile-time defines (LLM_ARGS); the
// check blob is linked in when CHECK_PATH is defined (Makefile CHECK=...).
//
// --check (-c, plans/M3.md K1): print a CHK line per (sequence, step) comparing
// the logits with upstream runq.c's, and teacher-force the golden tokens
// (-f 1 instead runs free and prints DIVERGE <b> <pos> <ours> <golden> at the
// first differing token, then stops checking that sequence).
//
// Output lines:
//   RECB <b> <pos> <next> <top1> <top1 logit bits> <top1-top2 bits> <fnv1a64 of logits>
//   STEP <pos> <cycles>       (forward plus sampling, RECB and --check work)
//   FWD <pos> <cycles>        (forward() only)
//   PHASE <name> <cycles>
//   TOTAL <cycles> <steps> <B>
// With a v2 (packed) blob, placement (plans/M4.md S4; -C <bytes> caps the
// scratchpad bytes placement may use, default all of it; -X 1 prints the
// placement and exits):
//   PLACE_T <id> <name> <resident chunks>/<chunks> P=<row blocks per chunk> rb=<bytes per row block> bytes=<bytes>
//   PLACE C=<bytes> resident=<bytes> spilled=<bytes> kv=<sp|hbm> kv_bytes=<bytes> spad_used=<bytes> ...
// and in staged builds (make STAGE=...), per step and at the end:
//   DMA <copy-engine busy cycles> <bytes from scratchpad> <bytes from HBM>
//   WAIT <phase> <cycles hart 0 waited for staged chunks>
// Float values are printed as raw IEEE-754 bits in hex (newlib-nano's printf
// has no %a); tools/golden/compare.py converts golden %a values to bits.
#include <stdlib.h>
#include <string.h>
#include "llm.h"
#include "phase.h"
#include "prompts.h"
#include "check.h"
#include "place.h"
#include "stage.h"

const char *const phase_names[PH_N] = {
    "embed", "rmsnorm", "quant", "qkv", "rope", "attn", "wo", "w13", "w2", "eltwise", "cls"
};
uint64_t phase_cycles[PH_N];
uint64_t phase_t0;
int phase_cur;

#define MAX_B 64

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void record(int b, const float *logits, int n, int pos, int next) {
    // Same statistics as the golden hook (tools/golden/make_rec.py).
    int t1 = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[t1]) t1 = i;
    int t2 = (t1 == 0) ? 1 : 0;
    for (int i = 0; i < n; i++) if (i != t1 && logits[i] > logits[t2]) t2 = i;
    uint64_t h = 1469598103934665603ULL;
    const unsigned char *p = (const unsigned char *)logits;
    for (size_t i = 0; i < (size_t)n * sizeof(float); i++) { h ^= p[i]; h *= 1099511628211ULL; }
    float margin = logits[t1] - logits[t2];
    plat_printf("RECB %d %d %d %d %08lx %08lx %08lx%08lx\n", b, pos, next, t1,
                (unsigned long)fbits(logits[t1]), (unsigned long)fbits(margin),
                (unsigned long)(h >> 32), (unsigned long)(h & 0xffffffffu));
}

typedef struct {
    const char *blob_path, *check_path;
    int steps, seq_stride, stop_on_bos, quiet, B, free_run, place_only;
    long long cap;                  // -C: scratchpad bytes for placement (-1: all)
    int prompts[MAX_B];
} Args;

static int parse_list(const char *s, int *out) {
    int n = 0;
    while (*s && n < MAX_B) {
        out[n++] = atoi(s);
        while (*s && *s != ',') s++;
        if (*s == ',') s++;
    }
    return n;
}

static void parse_args(Args *a, int argc, char **argv) {
    a->blob_path = NULL; a->check_path = NULL; a->free_run = 0; a->steps = 256; a->seq_stride = 0; a->stop_on_bos = 1; a->quiet = 0;
    a->B = 1; a->prompts[0] = 0; a->cap = -1; a->place_only = 0;
    int i = 1;
    if (i < argc && argv[i][0] != '-') a->blob_path = argv[i++];
    for (; i < argc; i++) {
        const char *opt = argv[i];
        if (!strcmp(opt, "-q")) { a->quiet = 1; continue; }
        if (opt[0] != '-' || i + 1 >= argc) { plat_printf("bad option %s\n", opt); plat_exit(1); }
        const char *v = argv[++i];
        switch (opt[1]) {
            case 'n': a->steps = atoi(v); break;
            case 'p': a->B = parse_list(v, a->prompts); break;
            case 's': a->seq_stride = atoi(v); break;
            case 'e': a->stop_on_bos = atoi(v); break;
            case 'c': a->check_path = v; break;
            case 'f': a->free_run = atoi(v); break;
            case 'C': a->cap = atoll(v); break;
            case 'X': a->place_only = atoi(v); break;
            default: plat_printf("unknown option %s\n", opt); plat_exit(1);
        }
    }
}

#ifdef LLM_BARE
#ifndef LLM_ARGS
#define LLM_ARGS "-n", "16", "-p", "1"
#endif
#endif

int main(int argc, char **argv) {
    Args a;
#ifdef LLM_BARE
    char *bare_argv[] = { "llm", LLM_ARGS, NULL };
    argc = (int)(sizeof(bare_argv) / sizeof(bare_argv[0])) - 1;
    argv = bare_argv;
#endif
    parse_args(&a, argc, argv);
#ifndef LLM_BARE
    if (!a.blob_path) { plat_printf("usage: llm <blob> [-n steps] [-p i,j,..] [-s stride] [-e 0|1] [-q]\n"); return 1; }
#endif
    for (int b = 0; b < a.B; b++) {
        if (a.prompts[b] < 0 || a.prompts[b] >= N_PROMPTS) { plat_printf("bad prompt id %d\n", a.prompts[b]); return 1; }
    }

    const void *blob = plat_load_blob(a.blob_path);
    const BlobHeader *hdr = (const BlobHeader *)blob;
    int seq_len = hdr->config.seq_len;
    if (a.steps > seq_len) a.steps = seq_len;  // upstream clamps steps the same way
    int S = a.seq_stride ? a.seq_stride : a.steps;
    if (S < a.steps) { plat_printf("seq_stride %d < steps %d\n", S, a.steps); return 1; }

    // The arena holds the model's layer table plus the State.
    Model m;
    Arena tmp = { 0 };
    size_t table_bytes = sizeof(LayerWeights) * hdr->config.n_layers + BLOB_ALIGN
                       + sizeof(MatW) * MAT_ID(hdr->config.n_layers, 1) + BLOB_ALIGN;
    size_t need = table_bytes + 4096;  // state size needs the bound model; bind into a probe first
    {
        static uint8_t probe[64 * 1024];
        tmp.base = probe; tmp.size = sizeof probe;
        if (model_bind(&m, blob, &tmp)) return 1;
        need += state_bytes(&m, a.B, S) + model_pack_bytes(&m);
    }
    Arena arena = { (uint8_t *)plat_arena(need), need, 0 };
    if (model_bind(&m, blob, &arena)) return 1;
    State s;
    state_init(&s, &m, &arena, a.B, S);
    model_pack(&m, &arena);

    // Placement (plans/M4.md S4): v2 blobs, or -X on any blob.
    static MatPlace mplace[1024];
    Placement pl = { .mats = mplace };
    if (m.n_mats > 1024) { plat_printf("too many matmuls\n"); return 1; }
    if (m.packed || a.place_only) {
        stage_chunking(&m, &pl);
        size_t kv_bytes = 2 * (size_t)m.c.n_layers * a.B * S * m.kv_dim * sizeof(float);
        size_t total = 0;
        for (int i = 0; i < pl.n; i++) total += pl.mats[i].bytes;
        size_t cap = a.cap < 0 ? (size_t)SPAD_BYTES : (size_t)a.cap;
#ifdef LLM_STAGE
        if (cap > (size_t)SPAD_BYTES) {
            plat_printf("warning: -C %lu larger than the scratchpad, clamped to %lu\n", (unsigned long)cap, (unsigned long)SPAD_BYTES);
            cap = SPAD_BYTES;
        }
#endif
        place_small_first(&pl, cap, kv_bytes);
        static const char *const kn[M_PER_LAYER] = { "wq", "wk", "wv", "wo", "w1", "w3", "w2" };
        if (!a.quiet || a.place_only)
            for (int i = 0; i < pl.n; i++) {
                const MatPlace *mp = &pl.mats[i];
                char nm[16];
                if (i == MAT_ID(m.c.n_layers, 0)) snprintf(nm, sizeof nm, "cls");
                else snprintf(nm, sizeof nm, "L%d.%s", i / M_PER_LAYER, kn[i % M_PER_LAYER]);
                plat_printf("PLACE_T %d %s %d/%d P=%d rb=%lu bytes=%lu\n", i, nm, mp->resident, mp->nchunks, mp->P, (unsigned long)mp->rb_bytes, (unsigned long)mp->bytes);
            }
        int nch = 0;
        for (int i = 0; i < pl.n; i++) nch += pl.mats[i].nchunks;
        plat_printf("PLACE C=%lu resident=%lu spilled=%lu kv=%s kv_bytes=%lu spad_used=%lu weights=%lu chunks=%d slot=%lu depth=%d\n",
                    (unsigned long)pl.cap, (unsigned long)pl.resident, (unsigned long)pl.spilled, pl.kv_sp ? "sp" : "hbm",
                    (unsigned long)pl.kv_bytes, (unsigned long)pl.spad_used, (unsigned long)total, nch,
                    (unsigned long)pl.chunk_max_bytes, STAGE_DEPTH);
        if (a.place_only) return 0;
    }
#ifdef LLM_STAGE
    if (!m.packed) { plat_printf("staged build needs a v2 blob (BLOBV=2)\n"); return 1; }
    if (pl.kv_sp) {     // KV cache in the scratchpad, after the resident weights
        s.key_cache = (float *)(SPAD_BASE + pl.kv_off);
        s.value_cache = s.key_cache + (size_t)m.c.n_layers * a.B * S * m.kv_dim;
    }
    if (stage_init(&m, &pl)) return 1;
#endif

    plat_printf("llm-bm: dim=%d hidden=%d layers=%d heads=%d/%d vocab=%d gs=%d B=%d steps=%d stride=%d arena=%lu\n",
                m.c.dim, m.c.hidden_dim, m.c.n_layers, m.c.n_heads, m.c.n_kv_heads, m.c.vocab_size,
                m.gs, a.B, a.steps, S, (unsigned long)arena.used);

    CheckData chk;
    int checking = 0;
#ifdef LLM_BARE
    extern const void *plat_load_check(void);
    const void *cblob = plat_load_check();
#else
    const void *cblob = a.check_path ? plat_load_blob(a.check_path) : NULL;
#endif
    if (cblob) {
        if (check_bind(&chk, cblob, a.B, m.c.vocab_size)) return 1;
        checking = 1;
        plat_printf("check: B=%d steps=%d %s\n", chk.B, chk.steps, a.free_run ? "free-running" : "teacher-forced");
    }
    int diverged[MAX_B] = { 0 };

    int tokens[MAX_B], active[MAX_B];
    for (int b = 0; b < a.B; b++) { tokens[b] = prompt_tokens[a.prompts[b]][0]; active[b] = 1; }
    int n_active = a.B;
    uint64_t t_start = plat_cycles();
    int pos = 0;
    while (pos < a.steps && n_active > 0) {
        uint64_t t0 = plat_cycles();
        forward(&m, &s, tokens, pos);
        uint64_t t_fwd = plat_cycles() - t0;
        int nexts[MAX_B];
        for (int b = 0; b < a.B; b++) {
            if (!active[b]) continue;
            const int pb = a.prompts[b];
            const float *logits = s.logits + (long)b * m.c.vocab_size;
            int next = (pos < prompt_len[pb] - 1) ? prompt_tokens[pb][pos + 1]
                                                   : k_argmax(logits, m.c.vocab_size);
            if (checking && !diverged[b]) {
                check_step(&chk, b, pos, logits);
                int g = check_next(&chk, b, pos);
                if (!a.free_run) {
                    if (g < 0) { active[b] = 0; n_active--; continue; }  // golden ended
                    next = g;
                } else if (g >= 0 && next != g) {
                    plat_printf("DIVERGE %d %d %d %d\n", b, pos, next, g);
                    diverged[b] = 1;
                }
            }
            if (!a.quiet) record(b, logits, m.c.vocab_size, pos, next);
            nexts[b] = next;
        }
        plat_printf("STEP %d %lu\n", pos, (unsigned long)(plat_cycles() - t0));
        plat_printf("FWD %d %lu\n", pos, (unsigned long)t_fwd);
#ifdef LLM_STAGE
        {
            uint64_t busy, bsp, bhbm;
            stage_step_dma(pos, &busy, &bsp, &bhbm);
            plat_printf("DMA %lu %lu %lu\n", (unsigned long)busy, (unsigned long)bsp, (unsigned long)bhbm);
        }
#endif
        pos++;
        for (int b = 0; b < a.B; b++) {
            if (!active[b]) continue;
            // the BOS (=1) token delimits sequences; finished sequences keep
            // occupying their batch slot (static batching) but are not recorded
            if (a.stop_on_bos && nexts[b] == 1) { active[b] = 0; n_active--; }
            else tokens[b] = nexts[b];
        }
    }
    uint64_t total = plat_cycles() - t_start;
    for (int p = 0; p < PH_N; p++)
        plat_printf("PHASE %s %lu\n", phase_names[p], (unsigned long)phase_cycles[p]);
#ifdef LLM_STAGE
    for (int p = 0; p < PH_N; p++)
        plat_printf("WAIT %s %lu\n", phase_names[p], (unsigned long)stage_wait_cycles[p]);
#endif
    plat_printf("TOTAL %lu %d %d\n", (unsigned long)total, pos, a.B);
    return 0;
}
