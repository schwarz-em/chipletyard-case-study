// LBA Phase 2 (plans/LBA.md): hot-expert balancing across 8 chiplets, executed for real.
//
// Each chip runs one ELF (-DCHIP_ID=<1..8> -DNCHIP=8 -DIRIS_MAP_N8) with a per-chip data image
// (tools/pack_lba.py, include/lba_img.h) at LBA_IMG_BASE: its 4 experts per studied layer in
// the split-friendly layout, the replayed decode steps (routing + Q8 MoE inputs) and host
// reference outputs. Plans come from the host planners (tools/perfmodel/lba.py export,
// -DLBA_PLANS="plans-L<L>.h", one per link latency): for every (layer, B, step) the plans
// P0, P1, P1a, P2 and the fixed options, each a list of items (expert, owner, worker,
// slices [s0, s1), tokens [t0, t1)). Every chip executes every plan of every step:
//   1. barrier; owners gather their experts' tokens (Q8 rows) and flag their helpers;
//   2. hart 1 (copy engine) walks an op list: pull activations for help items, stream every
//      item's weight chunks (local or remote HBM, L2-bypass alias) into a DEPTH-slot TCM
//      ring, then pull the helpers' partial outputs of this chip's experts;
//   3. hart 0 computes help items first (partials flagged to their owners), then its own,
//      then adds the partials and the down bias.
// Prints per (layer, B, step, plan) and chip:
//   MB <L> <B> <step> <plan> chip <c> done <cycles> bar <cycles> items <n> chunks <n>
// and per owned expert, outside the timing (after an L1 scrub):
//   MBCHK <L> <B> <step> <plan> e <e> k <k> maxerr_x1e9 <> PASS|FAIL
// maxerr = max |y - ref| / rms(ref) over the expert's k x H outputs; PASS below 2e-3.
//
// Cache rules on this image (results/lba/README.md, memory saturn-vstore-vload-hazard,
// d2d-window-l1-cached): hart 0's vector stores don't invalidate its scalar L1, and loads
// from the D2D window are cached. So every buffer is either vector-only (activations, hb,
// hact, hq, outputs; elementwise steps below are RVV, not the scalar kernels_ref ones) or
// scalar-only (activation scales, which the VME epilogue reads with scalar loads); scalar
// checks of vector data run after l1_scrub(); flags are scalar, one 64-B line per writer,
// stored remotely and polled locally; bulk remote data moves only through the copy engine.
//
// -DSPIKE: single chip on Spike (NCHIP=1): P0 own items only, memcpy instead of mempress,
//          image embedded (-DLBA_IMG_FILE=...) instead of loaded at LBA_IMG_BASE; hart 0 runs
//          the copy ops itself, lazily. -DSPIKE_H1 (spike -p2): hart 1 runs them, as on F2.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>
#include "kernels.h"
#include "kernels_pack.h"
#include "lba_img.h"
#ifndef SPIKE
#include "d2d.h"
#else
#define D2D_RANK 0
#define D2D_FENCE() __asm__ volatile("fence" ::: "memory")
#endif

void plat_exit(int c) { exit(c); }

typedef struct { uint8_t e, owner, worker, s0, s1, t0, t1; } lba_item_t;
typedef struct { uint32_t first; uint16_t n; uint32_t pred; } lba_plan_t;
#include LBA_PLANS

#define FENCE() __asm__ volatile("fence" ::: "memory")
static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }

// ---------------------------------------------------------------- memory map
#ifdef SPIKE
#define STR2(x) #x
#define STR(x) STR2(x)
__asm__(".section .rodata\n.balign 4096\nlba_img_data:\n.incbin \"" STR(LBA_IMG_FILE) "\"\n.previous");
extern const uint8_t lba_img_data[];
#define IMG ((uintptr_t)lba_img_data)
static uint8_t spike_work[24u << 20] __attribute__((aligned(4096)));
#define WORK ((uintptr_t)spike_work)
static uint8_t spike_tcm[3 * 34560] __attribute__((aligned(256)));   // DEPTH x the largest chunk
#define TCM_BASE ((uintptr_t)spike_tcm)
#define UNC_OFF 0
#define FLAGS ((uintptr_t)spike_flags)
static uint8_t spike_flags[0x20000] __attribute__((aligned(64)));
#define SCRUB_BASE ((uintptr_t)spike_work)
#else
#define IMG        0x84000000UL              // +loadmem-bin=...@0x04000000
#define WORK       0xA0000000UL
#define TCM_BASE   0x70000000UL
#define UNC_OFF    0x200000000UL
#define FLAGS      0x9F000000UL              // remote-written flags, polled locally
#define SCRUB_BASE 0xC0000000UL
#endif
#define KMAX  LBA_KMAX
#define HMAX  2880
#define GSZ   32
#define DEPTH 3
#define MAXHELP 8                             // help items per chip per step
#define XQ_BYTES  (KMAX * HMAX + KMAX * (HMAX / GSZ) * 4)
#define XQ_OWN(le)   (WORK + 0x000000UL + (uintptr_t)(le) * 0x10000UL)
#define XQ_IN(i)     (WORK + 0x100000UL + (uintptr_t)(i) * 0x20000UL)   // q, s, then the owner's bgu
#define HB           (WORK + 0x200000UL)     // [KMAX][2I] fp32
#define HACT         (WORK + 0x300000UL)     // [KMAX][I]  fp32
#define HQ           (WORK + 0x340000UL)     // q [KMAX][I] int8, s [KMAX][I/32] fp32 at +KMAX*I
#define Y_OWN(le)    (WORK + 0x400000UL + (uintptr_t)(le) * 0x40000UL)
#define PART_OUT(i)  (WORK + 0x800000UL + (uintptr_t)(i) * 0x40000UL)
#define PART_IN(le, j) (WORK + 0x1000000UL + ((uintptr_t)(le) * 4 + (uintptr_t)(j)) * 0x40000UL)
#define BAR          (FLAGS)                              // hello/barrier, 64 B per rank
#define XQRDY(o, le) (FLAGS + 0x10000UL + ((uintptr_t)(o) * 4 + (uintptr_t)(le)) * 64)   // at the helper
#define PDONE(w, le) (FLAGS + 0x18000UL + ((uintptr_t)(w) * 4 + (uintptr_t)(le)) * 64)   // at the owner
static inline uintptr_t remote(int r, uintptr_t a) {
#ifdef SPIKE
    (void)r; return a;
#else
    return r == D2D_RANK ? a : d2d_rem(r, a);
#endif
}
#define FL(a) (*(volatile uint64_t *)(a))

static const lba_hdr_t *hd;
static int H, I, NS, SU, GU_SLG, GU_NSL, GU_CPS, DN_P, DN_CPS;
static size_t GU_CH, DN_CH, SLOT;

// ---------------------------------------------------------------- RVV elementwise (vector-only buffers)
static void lv_zero(float *x, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        __riscv_vse32_v_f32m8(x + i, __riscv_vfmv_v_f_f32m8(0.0f, vl), vl);
        i += vl;
    }
}
static void lv_add(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        __riscv_vse32_v_f32m8(x + i, __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(x + i, vl),
                                                             __riscv_vle32_v_f32m8(y + i, vl), vl), vl);
        i += vl;
    }
}
static void lv_bias(float *x, int ld, const float *b, int n, int B) {
    for (int r = 0; r < B; r++) lv_add(x + (size_t)r * ld, b, (size_t)n);
}
static void lv_copy8(uint8_t *d, const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        __riscv_vse8_v_u8m8(d + i, __riscv_vle8_v_u8m8(s + i, vl), vl);
        i += vl;
    }
}
static inline vfloat32m8_t lv_exp(vfloat32m8_t x, size_t vl) {     // kernels_rvv.c vexp_f32m8
    x = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(x, -87.0f, vl), 88.0f, vl);
    vint32m8_t n = __riscv_vfcvt_x_f_v_i32m8(__riscv_vfmul_vf_f32m8(x, 1.44269504088896341f, vl), vl);
    vfloat32m8_t nf = __riscv_vfcvt_f_x_v_f32m8(n, vl);
    vfloat32m8_t r = __riscv_vfnmsac_vf_f32m8(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m8(r, -2.12194440e-4f, nf, vl);
    vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m8(p, r, __riscv_vfmv_v_f_f32m8(5.0000001201e-1f, vl), vl);
    vfloat32m8_t r2 = __riscv_vfmul_vv_f32m8(r, r, vl);
    vfloat32m8_t y = __riscv_vfmacc_vv_f32m8(__riscv_vfadd_vf_f32m8(r, 1.0f, vl), p, r2, vl);
    vint32m8_t e = __riscv_vsll_vx_i32m8(__riscv_vadd_vx_i32m8(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m8(y, __riscv_vreinterpret_v_i32m8_f32m8(e), vl);
}
// k_swiglu_clamp semantics (kernels_ref.c): gate in [0, n), up in [n, 2n) of each gu row;
// g = min(gate, limit), u = clamp(up, +-limit), out = (u + 1) * g * sigmoid(alpha * g).
static void lv_swiglu(float *out, int ldo, const float *gu, int ldg, int n, float alpha, float limit, int B) {
    for (int b = 0; b < B; b++) {
        const float *g0 = gu + (size_t)b * ldg;
        float *o = out + (size_t)b * ldo;
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vfloat32m8_t g = __riscv_vfmin_vf_f32m8(__riscv_vle32_v_f32m8(g0 + i, vl), limit, vl);
            vfloat32m8_t u = __riscv_vle32_v_f32m8(g0 + n + i, vl);
            u = __riscv_vfmax_vf_f32m8(__riscv_vfmin_vf_f32m8(u, limit, vl), -limit, vl);
            vfloat32m8_t d = __riscv_vfadd_vf_f32m8(lv_exp(__riscv_vfmul_vf_f32m8(g, -alpha, vl), vl), 1.0f, vl);
            vfloat32m8_t sg = __riscv_vfrec7_v_f32m8(d, vl);
            for (int it = 0; it < 2; it++)
                sg = __riscv_vfmul_vv_f32m8(sg, __riscv_vfnmsac_vv_f32m8(__riscv_vfmv_v_f_f32m8(2.0f, vl), d, sg, vl), vl);
            vfloat32m8_t v = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(__riscv_vfadd_vf_f32m8(u, 1.0f, vl), g, vl), sg, vl);
            __riscv_vse32_v_f32m8(o + i, v, vl);
            i += vl;
        }
    }
}
// k_quantize_q8 over groups [g0, g1) of each row (q row stride n, s row stride n/32), with a
// vector store for all-zero groups (the kernel's memset would leave dirty scalar lines in q).
// Scales: scalar stores (scalar-only buffer; the VME epilogue reads them with scalar loads).
static void lv_quantize(int8_t *q, float *s, const float *x, int ldx, int n, int g0, int g1, int B) {
    const int ng = n / GSZ;
    for (int b = 0; b < B; b++)
        for (int g = g0; g < g1; g++) {
            const float *xg = x + (size_t)b * ldx + (size_t)g * GSZ;
            size_t vl = __riscv_vsetvl_e32m8(GSZ);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(xg, vl);
            vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
            float wmax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(v, vl), z, vl));
            s[(size_t)b * ng + g] = wmax / 127.0f;
            vfloat32m8_t qf = __riscv_vfmul_vf_f32m8(v, wmax == 0.0f ? 0.0f : 127.0f / wmax, vl);
            vint16m4_t qi = __riscv_vfncvt_x_f_w_i16m4(qf, vl);
            __riscv_vse8_v_i8m2(q + (size_t)b * n + (size_t)g * GSZ, __riscv_vncvt_x_x_w_i8m2(qi, vl), vl);
        }
}

// Evict hart 0's L1 D-cache (8 KiB, 2-way, random): scalar loads over 256 KiB of unused memory.
static void l1_scrub(void) {
    uint64_t acc = 0;
    for (size_t j = 0; j < (256u << 10) / 8; j += 8) acc += ((volatile uint64_t *)SCRUB_BASE)[j];
    __asm__ volatile("" :: "r"(acc));
    FENCE();
}

// ---------------------------------------------------------------- hart 1: copy engine
typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) line_t;
static line_t go, quit, consumed;            // hart 0 writes
static line_t h1step, h1idx;                 // hart 1 writes
enum { OP_RING = 1, OP_COPY = 2, OP_WAIT = 3 };
typedef struct { uint64_t type, dst, src, n, a, v; } op_t;
#define MAXOPS 8192
static op_t ops[MAXOPS];
static int nops;

static void copy_one(uintptr_t dst, uintptr_t src, size_t n) {
#ifdef SPIKE
    memcpy((void *)dst, (const void *)src, n);
#else
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    (void)cyc;
#endif
    FENCE();
}
static inline uintptr_t slot(uint64_t r) { return TCM_BASE + (uintptr_t)(r % DEPTH) * SLOT; }

// Runs ops [from, to). On F2 hart 1 runs them all (from = 0, to = nops); on Spike hart 0
// runs them lazily from wait_op, just before it needs them, so the ring never overruns.
static uint64_t ring;
static void run_ops(uint64_t sq, int from, int to) {
    if (from == 0) {
        h1idx.v = 0;
        ring = 0;
        FENCE();
        h1step.v = sq;
    }
    for (int i = from; i < to; i++) {
        const op_t *o = &ops[i];
        if (o->type == OP_RING) {
#if !defined(SPIKE) || defined(SPIKE_H1)
            while (consumed.v + DEPTH <= ring) ;
#endif
            copy_one(slot(ring), (uintptr_t)o->src, (size_t)o->n);
            ring++;
        } else if (o->type == OP_COPY) {
            copy_one((uintptr_t)o->dst, (uintptr_t)o->src, (size_t)o->n);
        } else {
            while (FL(o->a) < o->v) ;
            FENCE();
        }
        h1idx.v = (uint64_t)i + 1;
    }
}
#if !defined(SPIKE) || defined(SPIKE_H1)
static void hart1(void) {
    uint64_t seen = 0;
    for (;;) {
        while (go.v == seen) if (quit.v) for (;;) __asm__ volatile("wfi");
        seen = go.v;
        FENCE();
        run_ops(seen, 0, nops);
    }
}
void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}
#endif
// Watchdog (hang diagnosis): a wait longer than WD_CYC prints where hart 0 waits and what
// hart 1 is doing (its current op; for a flag wait, the flag's value), then keeps waiting.
#ifndef WD_CYC
#define WD_CYC 200000000UL
#endif
static const char *wd_tag = "";
static void wd_report(const char *where, uint64_t sq, int idx) {
    const uint64_t hi = h1idx.v;
    printf("MBWD %s %s sq %lu want %d h1step %lu h1idx %lu nops %d consumed %lu", where, wd_tag,
           (unsigned long)sq, idx, (unsigned long)h1step.v, (unsigned long)hi, nops, (unsigned long)consumed.v);
    if (hi < (uint64_t)nops) {
        const op_t *o = &ops[hi];
        printf(" op %lu dst %lx src %lx n %lu", (unsigned long)o->type, (unsigned long)o->dst, (unsigned long)o->src, (unsigned long)o->n);
        if (o->type == OP_WAIT) printf(" flag %lx = %lu want %lu", (unsigned long)o->a, (unsigned long)FL(o->a), (unsigned long)o->v);
    }
    printf("\n");
}
static inline void wait_op(uint64_t sq, int idx) {    // until ops[0..idx] are done
#if defined(SPIKE) && !defined(SPIKE_H1)
    if (h1step.v != sq) run_ops(sq, 0, 0);
    if (h1idx.v <= (uint64_t)idx) run_ops(sq, (int)h1idx.v, idx + 1);
#endif
    uint64_t t0 = rdcycle(), next = WD_CYC;
    while (h1step.v != sq || h1idx.v <= (uint64_t)idx)
        if (rdcycle() - t0 > next) { next += WD_CYC; wd_report("op", sq, idx); }
    FENCE();
}
#ifndef SPIKE
// d2d_barrier with the watchdog: prints the slots it is still waiting for.
static void barrier_wd(uint64_t *epoch, uint64_t sq) {
    volatile uint64_t *my = (volatile uint64_t *)BAR;
    const uint64_t e = ++*epoch;
    D2D_FENCE();
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK) d2d_w64(d2d_rem(p, BAR + 64 * (uintptr_t)D2D_RANK), e);
    D2D_FENCE();
    uint64_t t0 = rdcycle(), next = WD_CYC;
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK)
            while (my[8 * p] < e)
                if (rdcycle() - t0 > next) {
                    next += WD_CYC;
                    printf("MBWD bar %s sq %lu epoch %lu slots", wd_tag, (unsigned long)sq, (unsigned long)e);
                    for (int q = 0; q < NCHIP; q++) printf(" %lu", (unsigned long)my[8 * q]);
                    printf(" h1step %lu h1idx %lu nops %d\n", (unsigned long)h1step.v, (unsigned long)h1idx.v, nops);
                }
    D2D_FENCE();
}
#endif

// ---------------------------------------------------------------- one step under one plan
typedef struct { const lba_item_t *it; int first_op, xq_op, part_slot; } work_t;
static uint64_t sq;                         // step sequence, the same on every chip
static uint64_t chk_fail, chk_n;

static inline uintptr_t w_addr(int li, int le) { return IMG + hd->w_off + ((uintptr_t)li * LBA_EPC + (uintptr_t)le) * hd->exp_stride; }
static inline const float *b_addr(int li, int le) { return (const float *)(IMG + hd->b_off + ((uintptr_t)li * LBA_EPC + (uintptr_t)le) * hd->b_stride); }

static int add_op(int type, uintptr_t dst, uintptr_t src, size_t n, uintptr_t a, uint64_t v) {
    if (nops >= MAXOPS) { printf("MB too many ops\n"); exit(2); }
    ops[nops] = (op_t){ (uint64_t)type, dst, src, n, a, v };
    return nops++;
}

// Index of item `it` among `w`'s help items (worker == w, owner != w) in plan order.
static int help_index(const lba_item_t *its, int n, const lba_item_t *it) {
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (&its[i] == it) return k;
        if (its[i].worker == it->worker && its[i].owner != its[i].worker) k++;
    }
    return -1;
}

static void compute_item(int li, const work_t *w, int *ring_i, const uint8_t *act) {
    const lba_item_t *it = w->it;
    const int me = D2D_RANK, kk = it->t1 - it->t0, le = hd->local[li][it->e];
    const int help = it->owner != me;
    QBuf x;
    if (help) {
        wait_op(sq, w->xq_op);
        x = (QBuf){ (int8_t *)XQ_IN(w->part_slot), (float *)(XQ_IN(w->part_slot) + KMAX * HMAX) };
    } else {
        x = (QBuf){ (int8_t *)XQ_OWN(le) + (size_t)it->t0 * H, (float *)(XQ_OWN(le) + KMAX * HMAX) + (size_t)it->t0 * (H / GSZ) };
    }
    (void)act;
    float *out = help ? (float *)PART_OUT(w->part_slot) : (float *)Y_OWN(le) + (size_t)it->t0 * H;
    // gate/up bias: the owner's image copy, or (helper) the copy pulled with the activations
    const float *bgu = help ? (const float *)(XQ_IN(w->part_slot) + XQ_BYTES) : b_addr(li, le);
    float *hb = (float *)HB, *hact = (float *)HACT;
    for (int s = it->s0; s < it->s1; s++) {
        for (int j = 0; j < GU_CPS; j++) {
            wait_op(sq, w->first_op + (s - it->s0) * GU_CPS + j);
            const int rbl = j / GU_NSL, gsl = j % GU_NSL;
            k_matmul_q8_packed_sl(hb + (size_t)s * 2 * SU + (size_t)rbl * RB, 2 * I, x, (const void *)slot((uint64_t)*ring_i),
                                  H, gsl * GU_SLG, GU_SLG, RB, kk, GSZ, gsl > 0);
            FENCE();
            consumed.v = (uint64_t)++*ring_i;
        }
        lv_bias(hb + (size_t)s * 2 * SU, 2 * I, bgu + (size_t)s * 2 * SU, 2 * SU, kk);
        lv_swiglu(hact + (size_t)s * SU, I, hb + (size_t)s * 2 * SU, 2 * I, SU, 1.702f, 7.0f, kk);
    }
    lv_quantize((int8_t *)HQ, (float *)(HQ + KMAX * HMAX), hact, I, I, it->s0 * (SU / GSZ), it->s1 * (SU / GSZ), kk);
    FENCE();
    const QBuf hq = { (int8_t *)HQ, (float *)(HQ + KMAX * HMAX) };
    const int ngu = (it->s1 - it->s0) * GU_CPS;
    for (int s = it->s0; s < it->s1; s++)
        for (int j = 0; j < DN_CPS; j++) {
            wait_op(sq, w->first_op + ngu + (s - it->s0) * DN_CPS + j);
            k_matmul_q8_packed_sl(out + (size_t)j * DN_P * RB, H, hq, (const void *)slot((uint64_t)*ring_i),
                                  I, s * (SU / GSZ), SU / GSZ, DN_P * RB, kk, GSZ, s > it->s0);
            FENCE();
            consumed.v = (uint64_t)++*ring_i;
        }
    FENCE();
}

static void run_plan(int li, int bi, int si, int pi) {
    const lba_plan_t *pl = &lba_plans[((li * hd->nb + bi) * hd->nsteps + si) * LBA_NPLAN + pi];
    const lba_item_t *its = &lba_items[pl->first];
    const int n = pl->n, me = D2D_RANK, B = (int)hd->Bs[bi];
    const uint8_t *act = (const uint8_t *)(IMG + hd->act[li][bi][si]);
    const uint8_t *kv = act + LBA_ACT_KV, *tok = act + LBA_ACT_TOK;
    const int8_t *xq = (const int8_t *)(act + LBA_ACT_XQ);
    const float *xs = (const float *)(act + LBA_ACT_XQ + (((size_t)B * H + 255) & ~(size_t)255));
    const int G = H / GSZ;
    sq++;
    wd_tag = lba_plan_names[pi];
#ifndef SPIKE
    static uint64_t bar_epoch = 2;
    barrier_wd(&bar_epoch, sq);
#ifdef MB_TRACE
    printf("MBGO %u %d %d %s\n", hd->layers[li], B, si, wd_tag);
#endif
#endif
    const uint64_t t0 = rdcycle();
    // 1. gather this chip's experts' token rows: q rows by vector copies (vector readers),
    //    scales by scalar copies (scalar readers); then flag every helper of each expert.
    for (int le = 0; le < LBA_EPC; le++) {
        const int e = hd->mine[li][le], k = kv[e];
        for (int t = 0; t < k; t++) {
            const int b = tok[e * KMAX + t];
            lv_copy8((uint8_t *)XQ_OWN(le) + (size_t)t * H, (const uint8_t *)(xq + (size_t)b * H), (size_t)H);
            volatile float *sd = (volatile float *)(XQ_OWN(le) + KMAX * HMAX) + (size_t)t * G;
            for (int g = 0; g < G; g++) sd[g] = xs[(size_t)b * G + g];
        }
        // the gate/up bias travels with the activations (helpers don't hold this expert)
    }
    FENCE();
    for (int i = 0; i < n; i++)
        if (its[i].owner == me && its[i].worker != me) {
#ifndef SPIKE
            d2d_w64(d2d_rem(its[i].worker, XQRDY(me, hd->local[li][its[i].e])), sq);
#endif
        }
    FENCE();
    // 2. hart 1's op list: help items, own items, then partials of this chip's experts.
    work_t w[2 * MAXHELP + LBA_EPC * 2];
    int nw = 0, nhelp = 0, nchunks = 0;
    nops = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < n; i++) {
            const lba_item_t *it = &its[i];
            if (it->worker != me || (pass == 0) != (it->owner != me)) continue;
            const int le_o = hd->local[li][it->e], kk = it->t1 - it->t0;
            work_t *x = &w[nw++];
            x->it = it;
            x->xq_op = -1;
            x->part_slot = -1;
            if (pass == 0) {
                if (nhelp >= MAXHELP) { printf("MB too many help items\n"); exit(2); }
                x->part_slot = nhelp++;
                const uintptr_t xo = XQ_OWN(le_o), xi = XQ_IN(x->part_slot);
                add_op(OP_WAIT, 0, 0, 0, XQRDY(it->owner, le_o), sq);
                add_op(OP_COPY, xi, remote(it->owner, xo + (uintptr_t)it->t0 * H), (size_t)kk * H, 0, 0);
                add_op(OP_COPY, xi + KMAX * HMAX, remote(it->owner, xo + KMAX * HMAX + (uintptr_t)it->t0 * G * 4),
                       (size_t)kk * G * 4, 0, 0);
                x->xq_op = add_op(OP_COPY, xi + XQ_BYTES, remote(it->owner, (uintptr_t)b_addr(li, le_o)),
                                  (size_t)2 * I * 4, 0, 0);
            }
            const uintptr_t wb = UNC_OFF + w_addr(li, le_o);
            x->first_op = nops;
            for (int s = it->s0; s < it->s1; s++)
                for (int j = 0; j < GU_CPS; j++, nchunks++)
                    add_op(OP_RING, 0, remote(it->owner, wb + ((uintptr_t)s * GU_CPS + (uintptr_t)j) * GU_CH), GU_CH, 0, 0);
            const uintptr_t dn = wb + (uintptr_t)NS * GU_CPS * GU_CH;
            for (int s = it->s0; s < it->s1; s++)
                for (int j = 0; j < DN_CPS; j++, nchunks++)
                    add_op(OP_RING, 0, remote(it->owner, dn + ((uintptr_t)s * DN_CPS + (uintptr_t)j) * DN_CH), DN_CH, 0, 0);
        }
    int part_op[LBA_EPC][4], npart[LBA_EPC] = { 0 };
    const lba_item_t *part_it[LBA_EPC][4];
    for (int i = 0; i < n; i++) {
        const lba_item_t *it = &its[i];
        if (it->owner != me || it->worker == me) continue;
        const int le = hd->local[li][it->e], j = npart[le]++;
        if (j >= 4) { printf("MB too many helpers\n"); exit(2); }
        const int hi = help_index(its, n, it);
        add_op(OP_WAIT, 0, 0, 0, PDONE(it->worker, le), sq);
        part_op[le][j] = add_op(OP_COPY, PART_IN(le, j), remote(it->worker, PART_OUT(hi)),
                                (size_t)(it->t1 - it->t0) * H * 4, 0, 0);
        part_it[le][j] = it;
    }
    consumed.v = 0;
    FENCE();
#if !defined(SPIKE) || defined(SPIKE_H1)
    go.v = sq;
#endif
#ifdef MB_TRACE
    printf("MBT %s ops %d help %d items %d\n", wd_tag, nops, nhelp, nw);
#endif
    // 3. compute: help items (then flag the owner), own items.
    int ring_i = 0;
    for (int k = 0; k < nw; k++) {
        const lba_item_t *it = w[k].it;
        const int le = hd->local[li][it->e];
        (void)le;
        compute_item(li, &w[k], &ring_i, act);
#ifdef MB_TRACE
        printf("MBT %s item %d e %d owner %d s %d-%d t %d-%d done\n", wd_tag, k, it->e, it->owner, it->s0, it->s1, it->t0, it->t1);
#endif
        if (it->owner != me) {
            FENCE();
#ifndef SPIKE
            d2d_w64(d2d_rem(it->owner, PDONE(me, le)), sq);
#endif
        }
    }
    // 4. this chip's experts: zero rows computed elsewhere (token split), add partials, bias.
    for (int le = 0; le < LBA_EPC; le++) {
        const int e = hd->mine[li][le], k = kv[e];
        if (!k) continue;
        int own_t1 = k;
        for (int i = 0; i < n; i++)
            if (its[i].e == e && its[i].worker == me) own_t1 = its[i].t1;
        if (own_t1 < k) lv_zero((float *)Y_OWN(le) + (size_t)own_t1 * H, (size_t)(k - own_t1) * H);
        for (int j = 0; j < npart[le]; j++) {
            wait_op(sq, part_op[le][j]);
            const lba_item_t *it = part_it[le][j];
            lv_add((float *)Y_OWN(le) + (size_t)it->t0 * H, (const float *)PART_IN(le, j), (size_t)(it->t1 - it->t0) * H);
        }
        lv_bias((float *)Y_OWN(le), H, b_addr(li, le) + 2 * I, H, k);
    }
    if (nops) wait_op(sq, nops - 1);
    FENCE();
    const uint64_t t_done = rdcycle() - t0;
#ifndef SPIKE
    barrier_wd(&bar_epoch, sq);
#endif
    const uint64_t t_bar = rdcycle() - t0;
    printf("MB %u %u %d %s chip %d done %lu bar %lu items %d chunks %d\n", hd->layers[li], B, si, lba_plan_names[pi],
           me + 1, (unsigned long)t_done, (unsigned long)t_bar, nw, nchunks);
    // 5. check this chip's experts against the host reference (scalar view after a scrub).
    l1_scrub();
    for (int le = 0; le < LBA_EPC; le++) {
        const int e = hd->mine[li][le], k = kv[e];
        if (!k || !hd->ref[li][bi][si][le]) continue;
        const volatile float *y = (const volatile float *)Y_OWN(le);
        const float *r = (const float *)(IMG + hd->ref[li][bi][si][le]);
        double ss = 0, mx = 0;
        for (size_t i = 0; i < (size_t)k * H; i++) ss += (double)r[i] * r[i];
        const double rms = sqrt(ss / ((double)k * H)) + 1e-12;
        for (size_t i = 0; i < (size_t)k * H; i++) { double d = fabs((double)y[i] - r[i]); if (!(d <= mx)) mx = d; }
        const double rel = mx / rms;
        const int ok = rel < 2e-3;
        chk_n++;
        if (!ok) chk_fail++;
        printf("MBCHK %u %u %d %s e %d k %d maxerr_x1e9 %lu %s\n", hd->layers[li], B, si, lba_plan_names[pi], e, k,
               (unsigned long)(rel * 1e9 < 4e18 ? rel * 1e9 : 4e18), ok ? "PASS" : "FAIL");
    }
}

#ifndef HELLO_DELAY
#define HELLO_DELAY 1000000UL
#endif
#ifndef PLAN_MASK
#define PLAN_MASK 0xFFFFFFFFu                  // which plans to run (bit = plan index)
#endif
#ifndef B_MASK
#define B_MASK 0xFu
#endif
#ifndef L_MASK
#define L_MASK 0xFu
#endif
#ifndef STEPS
#define STEPS 16
#endif

int main(void) {
    hd = (const lba_hdr_t *)IMG;
    if (hd->magic != LBA_MAGIC || hd->version != LBA_VERSION) { printf("MB bad image %x\n", hd->magic); return 1; }
    H = (int)hd->H; I = (int)hd->I; NS = (int)hd->NS; SU = (int)hd->SU;
    GU_SLG = (int)hd->gu_slg; GU_NSL = (H / GSZ) / GU_SLG; GU_CPS = (int)hd->gu_chunks_per_slice;
    DN_P = (int)hd->dn_p; DN_CPS = (int)hd->dn_chunks_per_slice;
    GU_CH = hd->chunk_bytes; DN_CH = (size_t)DN_P * PK_RB_BYTES(SU / GSZ);
    SLOT = GU_CH > DN_CH ? GU_CH : DN_CH;
    printf("MB chip %d N %d L %d image chip %u H %d I %d NS %d chunks %lu/%lu plans %d\n", D2D_RANK + 1,
#ifdef SPIKE
           1,
#else
           NCHIP,
#endif
           LBA_PLAN_L, hd->chip + 1, H, I, NS, (unsigned long)GU_CH, (unsigned long)DN_CH, LBA_NPLAN);
    if ((int)hd->chip != D2D_RANK || GU_CH > 34560 || DN_CH > 34560 || H > HMAX || hd->nsteps != LBA_NSTEP) {
        printf("MB image/ELF mismatch\n"); return 1;
    }
    lv_zero((float *)HACT, (size_t)KMAX * HMAX);   // vector-only buffers start defined
    lv_zero((float *)HB, (size_t)KMAX * 2 * HMAX);
#ifndef SPIKE
    for (int p = 0; p < 0x20000 / 8; p++) ((volatile uint64_t *)FLAGS)[p] = 0;   // F2 DRAM isn't cleared
    FENCE();
    d2d_router_init();
    for (uint64_t c0 = rdcycle(); rdcycle() - c0 < HELLO_DELAY; ) ;
    d2d_hello(BAR);
    printf("MB hello\n");
#endif
    for (int li = 0; li < (int)hd->nl; li++) {
        if (!((L_MASK >> li) & 1)) continue;
        for (int bi = 0; bi < (int)hd->nb; bi++) {
            if (!((B_MASK >> bi) & 1)) continue;
            for (int si = 0; si < (int)hd->nsteps && si < STEPS; si++)
                for (int pi = 0; pi < LBA_NPLAN; pi++) {
                    if (!((PLAN_MASK >> pi) & 1)) continue;
                    run_plan(li, bi, si, pi);
                }
        }
    }
    quit.v = 1;
    printf("MB done checks %lu fails %lu\n", (unsigned long)chk_n, (unsigned long)chk_fail);
    FENCE();
    return chk_fail != 0;
}
