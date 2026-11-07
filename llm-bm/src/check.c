// --check: per-step logit comparison and teacher forcing (plans/M3.md K1).
#include <math.h>
#include <string.h>
#include "check.h"
#include "platform.h"

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t align64(uint64_t x) { return (x + 63) & ~(uint64_t)63; }

int check_bind(CheckData *c, const void *blob, int B, int vocab) {
    const uint8_t *p = (const uint8_t *)blob;
    if (memcmp(p, "LBMC", 4) || rd32(p + 4) != 1) { plat_printf("check: bad check blob\n"); return -1; }
    c->B = (int)rd32(p + 8);
    c->steps = (int)rd32(p + 12);
    c->vocab = (int)rd32(p + 16);
    if (c->B < B || c->vocab != vocab) {
        plat_printf("check: blob has B=%d vocab=%d, run has B=%d vocab=%d\n", c->B, c->vocab, B, vocab);
        return -1;
    }
    uint64_t off_next = align64(32 + 4ull * c->B);
    uint64_t off_logits = align64(off_next + 4ull * c->B * c->steps);
    c->count = (const uint32_t *)(p + 32);
    c->next = (const int32_t *)(p + off_next);
    c->logits = (const float *)(p + off_logits);
    return 0;
}

int check_next(const CheckData *c, int b, int pos) {
    if (pos >= (int)c->count[b] || pos >= c->steps) return -1;
    return c->next[(long)b * c->steps + pos];
}

void check_step(const CheckData *c, int b, int pos, const float *logits) {
    if (pos >= (int)c->count[b] || pos >= c->steps) return;
    const float *g = c->logits + ((long)b * c->steps + pos) * c->vocab;
    int n = c->vocab;
    float maxerr = 0.0f, maxabs = 0.0f;
    int t1 = 0, g1 = 0;
    for (int i = 0; i < n; i++) {
        float e = fabsf(logits[i] - g[i]);
        if (e > maxerr || e != e) maxerr = (e != e) ? INFINITY : e;
        float a = fabsf(g[i]);
        if (a > maxabs) maxabs = a;
        if (logits[i] > logits[t1]) t1 = i;
        if (g[i] > g[g1]) g1 = i;
    }
    int g2 = (g1 == 0) ? 1 : 0;
    for (int i = 0; i < n; i++) if (i != g1 && g[i] > g[g2]) g2 = i;
    plat_printf("CHK %d %d %.6e %.6e %d %d %.6e\n", b, pos, (double)maxerr, (double)maxabs,
                t1, g1, (double)(g[g1] - g[g2]));
}
