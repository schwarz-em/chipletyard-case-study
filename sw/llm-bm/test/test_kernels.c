// M3 gate 1 (plans/M3.md): every fast kernel (kernels_rvv.c, kernels_vme.c)
// against the scalar reference (kernels_ref.c, linked as ref_*), on Spike with VME.
// Bare metal (VME needs mstatus.MS): make test-kernels.
//
// Matmul: the integer part must be exact. With unit scales every float in both
// kernels is an integer below 2^24, so outputs must match bit for bit; random
// scales then check the fused epilogue against a rounding bound. Shapes cover
// tiny, stories15M, stories42M and an awkward dim-96 / hidden-288 config, with
// B in {1,2,3,4,16} and full, TP-aligned and unaligned row ranges. Both the VME
// path (k_matmul_q8, VME for every B) and the RVV GEMV are tested.
// Other kernels: relative tolerances; quantize may differ by 1 only at near-ties.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"
#include "kernels_pack.h"

void plat_exit(int c) { exit(c); }

// htif.ld's malloc heap is 128 KiB: use a bump arena (never freed).
static uint8_t arena[64u << 20] __attribute__((aligned(64)));
static size_t arena_top;
static void *talloc(size_t n) {
    void *p = arena + arena_top;
    arena_top += (n + 63) & ~(size_t)63;
    if (arena_top > sizeof arena) { printf("test_kernels: arena full\n"); exit(2); }
    return p;
}
#define malloc talloc
#define aligned_alloc(a, n) talloc(n)
#define free(p) ((void)(p))
int par_hart(void) { return 0; }

size_t ref_kernels_pack_bytes(int d, int n, int gs);
void ref_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs);
void ref_quantize_q8(QBuf xq, const float *x, int ldx, int n, int B, int gs);
void ref_embed(float *x, QView emb, int token, int dim, int gs);
void ref_rmsnorm(float *o, const float *x, const float *weight, int ld, int n, int B);
void ref_rope(float *q, int ldq, float *k, int ldk, int dim, int kv_dim, int head_size, int pos, int B);
void ref_kv_store(float *kcache, float *vcache, const float *k, const float *v, int pos, int seq_stride, int kv_dim, int B);
void ref_attention(float *xb, int ldx, const float *q, int ldq, const float *kcache, const float *vcache,
                   int seq_stride, float *att, int pos, int n_heads, int kv_mul, int head_size, int kv_dim,
                   int h0, int h1, int B);
void ref_swiglu(float *hb, const float *hb2, int ld, int n, int B);
void ref_residual_add(float *x, const float *y, int ld, int n, int B);
int ref_argmax(const float *x, int n);

#define GS 32
static uint32_t lcg = 1;
static uint32_t rnd32(void) { lcg = lcg * 1664525u + 1013904223u; return lcg; }
static int rndi(int lo, int hi) { return lo + (int)((rnd32() >> 8) % (uint32_t)(hi - lo + 1)); }
static float rndf(float a) { return a * ((float)(rnd32() >> 8) / 8388608.0f - 1.0f); }

static int fails, checks;
static void report(const char *what, int ok, const char *fmt, double v) {
    checks++;
    if (!ok) { fails++; printf("FAIL %-48s ", what); printf(fmt, v); printf("\n"); }
}

// ---------------------------------------------------------------------------
// matmul
typedef struct { int d, n; const char *name; } Shape;
static const Shape shapes[] = {
    { 64, 64, "tiny wq" }, { 192, 64, "tiny w1" }, { 64, 192, "tiny w2" }, { 512, 64, "tiny cls" },
    { 288, 288, "15M wq" }, { 768, 288, "15M w1" }, { 288, 768, "15M w2" },
    { 512, 512, "42M wq" }, { 1376, 512, "42M w1" }, { 512, 1376, "42M w2" },
    { 96, 96, "odd wq" }, { 288, 96, "odd w1" }, { 96, 288, "odd w2" },
};
static const int Bs[] = { 1, 2, 3, 4, 16 };

typedef void (*mm_fn)(float *, int, QBuf, QView, int, int, int, int, int);

static void test_matmul_shape(const Shape *sh, int mode) {
    // mode 0: random values, unit scales (exact); 1: random scales (tolerance);
    //      2: extreme values +-127, unit scales (exact; int16 pair-sum and sign paths)
    const int d = sh->d, n = sh->n, ng = n / GS, MB = 16;
    int8_t *wq = malloc((size_t)d * n);      // fresh pointer per call: the pack registry is keyed by it
    float *ws = malloc(sizeof(float) * d * ng);
    int8_t *xq = malloc((size_t)MB * n);
    float *xs = malloc(sizeof(float) * MB * ng);
    for (long i = 0; i < (long)d * n; i++)
        wq[i] = mode == 2 ? (rnd32() & 0x100 ? 127 : -127) : (int8_t)rndi(-127, 127);
    for (long i = 0; i < (long)MB * n; i++)
        xq[i] = mode == 2 ? (rnd32() & 0x100 ? 127 : -127) : (int8_t)rndi(-127, 127);
    if (mode == 2) {   // make some rows/sequences all one sign: largest |dot|
        for (int k = 0; k < n; k++) { wq[k] = 127; wq[(long)n + k] = -127; xq[k] = 127; xq[(long)n + k] = 127; }
        if (n > 1024) for (int k = 1024; k < n; k++) wq[k] = wq[(long)n + k] = 0;   // keep |sum| < 2^24
    }
    for (long i = 0; i < (long)d * ng; i++) ws[i] = mode == 1 ? 1e-3f * (1.0f + rndf(0.9f)) : 1.0f;
    for (long i = 0; i < (long)MB * ng; i++) xs[i] = mode == 1 ? 2e-2f * (1.0f + rndf(0.9f)) : 1.0f;
    QView w = { wq, ws };
    void *pk = aligned_alloc(64, (kernels_pack_bytes(d, n, GS) + 63) & ~(size_t)63);
    kernels_pack(w, d, n, GS, pk);
    QBuf x = { xq, xs };
    float *ref = malloc(sizeof(float) * MB * d), *out = malloc(sizeof(float) * MB * d);

    // row ranges: full, TP-like aligned middle third (or quarter), unaligned
    int third = d / 3 / 32 * 32;
    int ranges[3][2] = { { 0, d }, { third ? third : 0, third ? 2 * third : d }, { 5, d - 3 } };
    const mm_fn fns[2] = { k_matmul_q8, k_matmul_q8_rvv };
    const char *fname[2] = { "vme", "rvv" };
    for (int f = 0; f < 2; f++)
        for (unsigned bi = 0; bi < sizeof Bs / sizeof Bs[0]; bi++)
            for (int ri = 0; ri < 3; ri++) {
                int B = Bs[bi], r0 = ranges[ri][0], r1 = ranges[ri][1];
                if (f == 1 && B > 4 && ri) continue;          // GEMV is the B == 1 path; keep runtime down
                for (int i = 0; i < MB * d; i++) ref[i] = out[i] = -12345.0f;
                ref_matmul_q8(ref, d, x, w, n, r0, r1, B, GS);
                fns[f](out, d, x, w, n, r0, r1, B, GS);
                double worst = 0; int bad = 0;
                for (int b = 0; b < B; b++)
                    for (int i = 0; i < d; i++) {
                        float r = ref[b * d + i], o = out[b * d + i];
                        if (i < r0 || i >= r1) { if (o != -12345.0f) bad = 1; continue; }   // must not write outside
                        if (mode != 1) { if (r != o) bad = 1; continue; }
                        // bound: sum over groups of |ival*ws*xs|, times (ng + 3) ulps
                        double S = 0;
                        for (int g = 0; g < ng; g++) {
                            int32_t iv = 0;
                            for (int k = 0; k < GS; k++)
                                iv += (int32_t)wq[(long)i * n + g * GS + k] * xq[(long)b * n + g * GS + k];
                            S += fabs((double)iv * ws[(long)i * ng + g] * xs[(long)b * ng + g]);
                        }
                        double e = fabs((double)r - o) / (S * (ng + 3) * 1.2e-7 + 1e-30);
                        if (e > worst) worst = e;
                    }
                char what[96];
                snprintf(what, sizeof what, "matmul %s %s %dx%d B%d [%d,%d) m%d", fname[f], sh->name, d, n, B, r0, r1, mode);
                report(what, !bad && worst <= 1.0, "err/bound %.3g", worst);
            }
    // Packed pass (M4 S1): chunks of P row blocks copied out of the packed
    // records into a separate buffer (a TCM slot stand-in), then
    // k_matmul_q8_packed per chunk; must equal k_matmul_q8 bit for bit.
    {
        static uint8_t slot[64 * 1024] __attribute__((aligned(64)));
        const int nb = (d + 31) / 32;
        const size_t rbb = PK_RB_BYTES(ng);
        for (unsigned bi = 0; bi < sizeof Bs / sizeof Bs[0]; bi++)
            for (int P = 1; P <= 4; P++) {
                int B = Bs[bi], bad = 0;
                if (P * rbb > sizeof slot) continue;
                for (int i = 0; i < MB * d; i++) ref[i] = out[i] = -12345.0f;
                k_matmul_q8(ref, d, x, w, n, 0, d, B, GS);
                for (int rb0 = 0; rb0 < nb; rb0 += P) {
                    int nbc = nb - rb0 < P ? nb - rb0 : P;
                    int rows = d - rb0 * 32 < nbc * 32 ? d - rb0 * 32 : nbc * 32;
                    memcpy(slot, (const uint8_t *)pk + rb0 * rbb, nbc * rbb);
                    k_matmul_q8_packed(out + rb0 * 32, d, x, slot, n, rows, B, GS);
                }
                for (int i = 0; i < B * d; i++) if (memcmp(&ref[i], &out[i], 4)) bad = 1;
                for (int i = B * d; i < MB * d; i++) if (out[i] != -12345.0f) bad = 1;
                char what[96];
                snprintf(what, sizeof what, "matmul packed pass %s %dx%d B%d P%d m%d", sh->name, d, n, B, P, mode);
                report(what, !bad, "%g", 0);
            }
    }
    free(ref); free(out);
    // pk, wq stay allocated: the pack registry keeps pointers to them
}

// ---------------------------------------------------------------------------
static double relerr(const float *a, const float *b, int n) {
    double mx = 0, e = 0;
    for (int i = 0; i < n; i++) { if (fabs(a[i]) > mx) mx = fabs(a[i]); }
    for (int i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]); if (d > e) e = d; }
    if (mx == 0) return e;
    return e / mx;
}

static void test_quantize(void) {
    const int ns[] = { 64, 96, 192, 288, 512, 768, 1376 };
    static float x[16 * 1376];
    static int8_t q0[16 * 1376], q1[16 * 1376];
    static float s0[16 * 43], s1[16 * 43];
    for (unsigned ni = 0; ni < sizeof ns / sizeof ns[0]; ni++)
        for (unsigned bi = 0; bi < sizeof Bs / sizeof Bs[0]; bi++) {
            int n = ns[ni], B = Bs[bi], ld = 1376, ng = n / GS;
            for (int i = 0; i < B * ld; i++) x[i] = rndf(3.0f) * (rnd32() & 0x10000 ? 1.0f : 0.01f);
            for (int k = 0; k < GS; k++) x[k] = 0.0f;                         // an all-zero group
            for (int k = 0; k < GS; k++) x[GS + k] = (float)(k - 16) * 0.5f;  // exact .5 ties
            QBuf a = { q0, s0 }, b = { q1, s1 };
            ref_quantize_q8(a, x, ld, n, B, GS);
            k_quantize_q8(b, x, ld, n, B, GS);
            int bad = 0, diffs = 0;
            for (int i = 0; i < B * ng; i++) if (s0[i] != s1[i]) bad = 1;
            for (int bb = 0; bb < B; bb++)
                for (int i = 0; i < n; i++) {
                    int d = q0[bb * n + i] - q1[bb * n + i];
                    if (!d) continue;
                    diffs++;
                    float sc = s0[bb * ng + i / GS], v = x[(long)bb * ld + i] / sc;
                    float frac = fabsf(v - truncf(v));
                    if (d < -1 || d > 1 || fabsf(frac - 0.5f) > 1e-3f) bad = 1;   // only near-ties may differ
                }
            char what[64]; snprintf(what, sizeof what, "quantize n%d B%d", n, B);
            report(what, !bad, "(%g near-tie diffs)", diffs);
        }
}

static void test_eltwise(void) {
    static float a[16 * 1376], b[16 * 1376], c[16 * 1376], w[1376], y[16 * 1376];
    const int ns[] = { 64, 96, 192, 288, 512, 768, 1376 };
    for (unsigned ni = 0; ni < sizeof ns / sizeof ns[0]; ni++)
        for (unsigned bi = 0; bi < sizeof Bs / sizeof Bs[0]; bi++) {
            int n = ns[ni], B = Bs[bi], ld = 1376;
            char what[64];
            for (int i = 0; i < B * ld; i++) { a[i] = rndf(4.0f); y[i] = rndf(2.0f); }
            for (int i = 0; i < n; i++) w[i] = rndf(1.5f);
            // rmsnorm (also in place)
            ref_rmsnorm(b, a, w, ld, n, B); k_rmsnorm(c, a, w, ld, n, B);
            double e = 0;
            for (int s = 0; s < B; s++) { double t = relerr(b + s * ld, c + s * ld, n); if (t > e) e = t; }
            snprintf(what, sizeof what, "rmsnorm n%d B%d", n, B); report(what, e <= 1e-5, "rel %.3g", e);
            memcpy(c, a, sizeof(float) * B * ld); k_rmsnorm(c, c, w, ld, n, B);
            e = 0;
            for (int s = 0; s < B; s++) { double t = relerr(b + s * ld, c + s * ld, n); if (t > e) e = t; }
            snprintf(what, sizeof what, "rmsnorm in-place n%d B%d", n, B); report(what, e <= 1e-5, "rel %.3g", e);
            // swiglu (wide input range: SiLU's exp tails)
            for (int i = 0; i < B * ld; i++) a[i] = rndf(30.0f);
            memcpy(b, a, sizeof(float) * B * ld); memcpy(c, a, sizeof(float) * B * ld);
            ref_swiglu(b, y, ld, n, B); k_swiglu(c, y, ld, n, B);
            e = 0;
            for (int i = 0; i < B * ld; i++) {   // per element, relative to |hb*hb2|
                if ((i % ld) >= n) continue;
                double den = fabs((double)a[i] * y[i]) + 1e-30, t = fabs((double)b[i] - c[i]) / den;
                if (t > e) e = t;
            }
            snprintf(what, sizeof what, "swiglu n%d B%d", n, B); report(what, e <= 1e-5, "rel %.3g", e);
            // residual (exact)
            memcpy(b, a, sizeof(float) * B * ld); memcpy(c, a, sizeof(float) * B * ld);
            ref_residual_add(b, y, ld, n, B); k_residual_add(c, y, ld, n, B);
            snprintf(what, sizeof what, "residual n%d B%d", n, B);
            report(what, memcmp(b, c, sizeof(float) * B * ld) == 0, "%g", 0);
        }
}

static void test_embed(void) {
    const int dims[] = { 64, 96, 288, 512 };
    for (unsigned di = 0; di < 4; di++) {
        int dim = dims[di], V = 37;
        int8_t *q = malloc((size_t)V * dim); float *s = malloc(sizeof(float) * V * dim / GS);
        for (int i = 0; i < V * dim; i++) q[i] = (int8_t)rndi(-127, 127);
        for (int i = 0; i < V * dim / GS; i++) s[i] = 1e-2f * (1.0f + rndf(0.9f));
        QView e = { q, s };
        static float a[512], b[512];
        int bad = 0;
        for (int t = 0; t < V; t++) { ref_embed(a, e, t, dim, GS); k_embed(b, e, t, dim, GS); if (memcmp(a, b, 4 * dim)) bad = 1; }
        char what[64]; snprintf(what, sizeof what, "embed dim%d", dim); report(what, !bad, "%g", 0);
        free(q); free(s);
    }
}

static void test_rope(void) {
    // (dim, kv_dim, head_size): tiny, 15M, 42M, GQA-style
    const int cf[][3] = { { 64, 64, 16 }, { 288, 288, 48 }, { 512, 512, 64 }, { 64, 32, 8 }, { 96, 96, 32 } };
    const int pos[] = { 0, 1, 7, 63, 255, 7 };   // revisits pos 7 (cos/sin cache)
    static float q0[4 * 512], k0[4 * 512], q1[4 * 512], k1[4 * 512];
    double worst = 0;
    for (unsigned c = 0; c < 5; c++)
        for (unsigned p = 0; p < 6; p++) {
            int dim = cf[c][0], kvd = cf[c][1], hs = cf[c][2], B = 3;
            for (int i = 0; i < 4 * 512; i++) { q0[i] = q1[i] = rndf(2.0f); k0[i] = k1[i] = rndf(2.0f); }
            ref_rope(q0, 512, k0, 512, dim, kvd, hs, pos[p], B);
            k_rope(q1, 512, k1, 512, dim, kvd, hs, pos[p], B);
            double e = relerr(q0, q1, 4 * 512), e2 = relerr(k0, k1, 4 * 512);
            if (e2 > e) e = e2;
            char what[64]; snprintf(what, sizeof what, "rope dim%d kv%d hs%d pos%d", dim, kvd, hs, pos[p]);
            report(what, e <= 1e-6, "rel %.3g", e);
        }
}

static void test_attention(void) {
    // (n_heads, n_kv_heads, head_size)
    const int cf[][3] = { { 4, 4, 16 }, { 6, 6, 48 }, { 8, 8, 64 }, { 8, 4, 8 }, { 3, 3, 32 } };
    const int poss[] = { 0, 1, 31, 63, 64, 127 };
    const int SS = 128, MB = 4;
    float *kc = malloc(sizeof(float) * MB * SS * 512), *vc = malloc(sizeof(float) * MB * SS * 512);
    float *q = malloc(sizeof(float) * MB * 512), *att = malloc(sizeof(float) * MB * 8 * SS);
    float *x0 = malloc(sizeof(float) * MB * 512), *x1 = malloc(sizeof(float) * MB * 512);
    float *kc0 = malloc(sizeof(float) * MB * SS * 512), *vc0 = malloc(sizeof(float) * MB * SS * 512);
    float *kc1 = malloc(sizeof(float) * MB * SS * 512), *vc1 = malloc(sizeof(float) * MB * SS * 512);
    float *kstep = malloc(sizeof(float) * MB * 512), *vstep = malloc(sizeof(float) * MB * 512);
    for (int i = 0; i < MB * SS * 512; i++) { kc[i] = rndf(1.5f); vc[i] = rndf(1.0f); }
    for (int i = 0; i < MB * 512; i++) q[i] = rndf(3.0f);
    double worst = 0;
    for (unsigned c = 0; c < 5; c++)
        for (unsigned p = 0; p < 6; p++)
            for (int hr = 0; hr < 2; hr++) {
                int nh = cf[c][0], kvh = cf[c][1], hs = cf[c][2], kvd = kvh * hs, dim = nh * hs, B = hr ? 1 : 3;
                int h0 = hr ? 1 : 0, h1 = hr ? nh - 1 : nh;
                // caches in each kernel's layout, written by its k_kv_store (one
                // batched call per position, as forward() does)
                if (p == 0 && hr == 0) {
                    for (int t = 0; t < SS; t++) {
                        for (int b = 0; b < MB; b++)
                            for (int i = 0; i < kvd; i++) {
                                kstep[b * kvd + i] = kc[((long)b * SS + t) * kvd + i];
                                vstep[b * kvd + i] = vc[((long)b * SS + t) * kvd + i];
                            }
                        ref_kv_store(kc0, vc0, kstep, vstep, t, SS, kvd, MB);
                        k_kv_store(kc1, vc1, kstep, vstep, t, SS, kvd, MB);
                    }
                    int kvbad = memcmp(kc0, kc, sizeof(float) * MB * SS * kvd) || memcmp(vc0, vc, sizeof(float) * MB * SS * kvd)
                             || memcmp(vc1, vc, sizeof(float) * MB * SS * kvd);
                    char w2[48]; snprintf(w2, sizeof w2, "kv_store kv%d hs%d (V exact)", kvh, hs);
                    report(w2, !kvbad, "%g", 0);
                }
                for (int i = 0; i < MB * 512; i++) x0[i] = x1[i] = -7.0f;
                ref_attention(x0, 512, q, 512, kc0, vc0, SS, att, poss[p], nh, nh / kvh, hs, kvd, h0, h1, B);
                k_attention(x1, 512, q, 512, kc1, vc1, SS, att, poss[p], nh, nh / kvh, hs, kvd, h0, h1, B);
                double e = 0; int bad = 0;
                for (int b = 0; b < B; b++) {
                    for (int i = 0; i < 512; i++) {
                        int in = i >= h0 * hs && i < h1 * hs;
                        if (!in && x1[b * 512 + i] != -7.0f) bad = 1;
                    }
                    double t = relerr(x0 + b * 512 + h0 * hs, x1 + b * 512 + h0 * hs, (h1 - h0) * hs);
                    if (t > e) e = t;
                }
                (void)dim;
                char what[80];
                snprintf(what, sizeof what, "attention h%d kv%d hs%d pos%d [%d,%d) B%d", nh, kvh, hs, poss[p], h0, h1, B);
                report(what, !bad && e <= 1e-4, "rel %.3g", e);
                if (e > worst) worst = e;
            }
    printf("  attention: max rel error %.3g\n", worst);
    free(kc); free(vc); free(q); free(att); free(x0); free(x1);
}

static void test_argmax(void) {
    static float x[32000];
    const int ns[] = { 1, 7, 64, 512, 32000 };
    int bad = 0;
    for (unsigned ni = 0; ni < 5; ni++)
        for (int t = 0; t < 6; t++) {
            int n = ns[ni];
            for (int i = 0; i < n; i++) x[i] = rndf(10.0f);
            if (t == 1) x[n - 1] = 100.0f;                              // max in the last lane
            if (t == 2) { x[0] = 100.0f; }                             // first
            if (t >= 3 && n > 3) { int a = rndi(0, n / 2), b = rndi(n / 2 + 1, n - 1); x[a] = x[b] = 50.0f; }   // tie
            if (t == 5) for (int i = 0; i < n; i++) x[i] = -1.0f;     // all equal
            if (ref_argmax(x, n) != k_argmax(x, n)) { bad = 1; printf("  argmax n%d t%d: ref %d got %d\n", n, t, ref_argmax(x, n), k_argmax(x, n)); }
        }
    report("argmax (ties, ends)", !bad, "%g", 0);
}

static void test_vexp(void) {
    // dense sweep of [-87, 88] vs libm expf, max error in ulps (target <= 2)
    const int N = 1 << 18;
    float *in = malloc(4 * N), *out = malloc(4 * N);
    for (int i = 0; i < N; i++) in[i] = -87.0f + 175.0f * (float)i / (float)(N - 1);
    k_vexp(out, in, N);
    long worst = 0;
    for (int i = 0; i < N; i++) {
        int32_t a, b; float e = expf(in[i]);
        memcpy(&a, &out[i], 4); memcpy(&b, &e, 4);
        long d = (long)a - b; if (d < 0) d = -d;
        if (d > worst) worst = d;
    }
    report("vexp [-87,88] max ulp", worst <= 2, "%g ulp", (double)worst);
    printf("  vexp: max error %ld ulp over %d points\n", worst, N);
    free(in); free(out);
}

int main(void) {
    printf("test_kernels: M3 gate 1\n");
    test_vexp();
    test_argmax();
    test_embed();
    test_rope();
    test_quantize();
    test_eltwise();
    test_attention();
    for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++)
        for (int mode = 0; mode < 3; mode++) test_matmul_shape(&shapes[s], mode);
    printf("test_kernels: %d checks, %d failed\n%s\n", checks, fails, fails ? "FAIL" : "PASS");
    return fails != 0;
}
