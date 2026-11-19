// Hart-0 wedge hunt (results/m6/wdbg-f2, results/m6/rtl-repro): the k_quantize_q8
// absmax hand-off that wedges on F2, looped with timing sweeps.
//
//   vsetvli e32,m8 ; vle32 v8 ; vfabs v16,v8 ; vfredmax.vs v16,v16,v1
//   [delay A] vsetivli 1,e32,m1 ; vse32 v16,(slot) ; [delay B] flw fa5,(slot)
//   fdiv/feq/fsw ; then (wmax != 0) vfmul.vf v8 ; vfncvt.x.f.w ; vnsrl.wi ; vse8
//
// Same instruction sequence and registers as the compiled kernel (p2base.dis,
// 80005d84..80005d76). Each group varies delay A, delay B and vl from the group
// index, so the timing between the backend's reduction, the store data and the
// replaying scalar load sweeps across many alignments.
//
// -DTEST=1  quant loop only
// -DTEST=2  quant loop, with an attention-like block (vs8r/vl8re32 spill,
//           vfmacc, vfredusum + vse32 + flw) every ATTN_EVERY groups
// -DTEST=3  TEST=2 plus no delay sweep (back-to-back, like the kernel)
// -DTEST=4  TEST=2 plus a k_kv_store-like strided vsse32 (stride 8 KiB: one
//           element per page, so Saturn's iterative fault check issues it one
//           element at a time) and a vse32/vle32 pair every ATTN_EVERY groups
// -DGROUPS=<n> groups per pass (default 90 = GPT-OSS dim 2880 / gs 32)
// -DPASSES=<n> passes (default large; the run is bounded by +max-cycles)
// -DPRINT_EVERY=<n> print one pass line every n passes (F2 builds: 64)
// Prints "VSTALL pass <p> cyc <c> sum <x>" after every pass; a hang shows as a
// sim timeout after the last pass line.
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#ifndef TEST
#define TEST 1
#endif
#ifndef GROUPS
#define GROUPS 90
#endif
#ifndef PASSES
#define PASSES 1000000
#endif
#ifndef PRINT_EVERY
#define PRINT_EVERY 1
#endif
#ifndef ATTN_EVERY
#define ATTN_EVERY 3
#endif
#define GS 32

static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static float xin[GROUPS * GS + 64] __attribute__((aligned(64)));
static int8_t qout[GROUPS * GS + 64] __attribute__((aligned(64)));
static float sout[GROUPS + 8] __attribute__((aligned(64)));
static float attn_k[8 * 64] __attribute__((aligned(64)));
static float attn_spill[64] __attribute__((aligned(64)));
static float attn_out[64] __attribute__((aligned(64)));
#if TEST == 4
#define KV_STRIDE 2048                  // floats: 8 KiB between elements
static float kv_cache[64 * KV_STRIDE + 64] __attribute__((aligned(4096)));
static float kv_v[64 * 64] __attribute__((aligned(64)));
static inline __attribute__((always_inline)) void kv_store(const float *k, long pos, long vl) {
    __asm__ volatile(
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vle32.v v8, (%[k])\n"
        "vsse32.v v8, (%[kc]), %[st]\n"
        "vle32.v v8, (%[k])\n"
        "vse32.v v8, (%[vc])\n"
        :: [vl] "r"(vl), [k] "r"(k), [kc] "r"(kv_cache + pos), [st] "r"((long)KV_STRIDE * 4),
           [vc] "r"(kv_v + (pos & 63) * 64)
        : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}
#endif

// One quant group, as compiled. slot is a stack slot (like the kernel's
// vfirst slot). da/db: delay loop counts before the vse32 and before the flw.
static inline __attribute__((always_inline)) int quant_group(const float *x, int8_t *q, float *s,
                                                              long vl, long da, long db) {
    volatile float slot[4];
    long z;
    __asm__ volatile(
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vle32.v v8, (%[x])\n"
        "vfabs.v v16, v8\n"
        "vfredmax.vs v16, v16, v1\n"
        "mv t0, %[da]\n"
        "1: addi t0, t0, -1\n"
        "bgez t0, 1b\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vse32.v v16, (%[slot])\n"
        "mv t0, %[db]\n"
        "2: addi t0, t0, -1\n"
        "bgez t0, 2b\n"
        "flw fa5, 0(%[slot])\n"
        "fdiv.s fa4, fa5, %[c127]\n"
        "feq.s %[z], fa5, %[c0]\n"
        "fsw fa4, 0(%[s])\n"
        "bnez %[z], 3f\n"
        "fdiv.s fa5, %[c127], fa5\n"
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vfmul.vf v8, v8, fa5\n"
        "vsetvli zero, zero, e16, m4, ta, ma\n"
        "vfncvt.x.f.w v8, v8\n"
        "vsetvli zero, zero, e8, m2, ta, ma\n"
        "vnsrl.wi v8, v8, 0\n"
        "vse8.v v8, (%[q])\n"
        "3:\n"
        : [z] "=&r"(z)
        : [vl] "r"(vl), [x] "r"(x), [q] "r"(q), [s] "r"(s), [slot] "r"(slot),
          [da] "r"(da), [db] "r"(db), [c127] "f"(127.0f), [c0] "f"(0.0f)
        : "t0", "fa4", "fa5", "memory",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
    return (int)z;
}

// Attention-like vector block, from k_attention (p2base.dis 800063e8..80006544):
// a score row (vfmacc.vf over K rows), vfredmax -> vse32 -> flw, an exp-ish
// polynomial with a vs8r/vl8re32 spill, vfredusum -> vse32 -> flw.
static inline __attribute__((always_inline)) float attn_block(long vl) {
    volatile float slot[4];
    float r;
    __asm__ volatile(
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vmv.s.x v17, zero\n"
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vmv.v.i v8, 0\n"
        "li t1, 8\n"
        "mv t2, %[k]\n"
        "1: vle32.v v16, (t2)\n"
        "flw fa5, 0(t2)\n"
        "vfmacc.vf v8, fa5, v16\n"
        "addi t2, t2, 256\n"
        "addi t1, t1, -1\n"
        "bnez t1, 1b\n"
        "vfmul.vf v8, v8, %[c]\n"
        "vse32.v v8, (%[o])\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vmv1r.v v1, v17\n"
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vle32.v v8, (%[o])\n"
        "vfredmax.vs v1, v8, v1\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vse32.v v1, (%[slot])\n"
        "flw fa5, 0(%[slot])\n"
        "vmv1r.v v1, v17\n"
        "vmv1r.v v2, v17\n"
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vle32.v v8, (%[o])\n"
        "vfmv.v.f v16, %[c]\n"
        "vs8r.v v16, (%[sp])\n"
        "vfsub.vf v8, v8, fa5\n"
        "vfmul.vf v16, v8, %[c]\n"
        "vfcvt.x.f.v v16, v16\n"
        "vfcvt.f.x.v v24, v16\n"
        "vsll.vi v16, v16, 0x17\n"
        "vs8r.v v16, (%[sp])\n"
        "vfnmsac.vf v8, %[c], v24\n"
        "vfmv.v.f v16, %[c]\n"
        "vl8re32.v v24, (%[sp])\n"
        "vfmadd.vv v24, v8, v16\n"
        "vfmul.vv v16, v8, v8\n"
        "vfmacc.vv v8, v24, v16\n"
        "vl8re32.v v16, (%[sp])\n"
        "vfmul.vv v8, v8, v16\n"
        "vse32.v v8, (%[o])\n"
        "vfredusum.vs v1, v8, v1\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vse32.v v1, (%[slot])\n"
        "flw %[r], 0(%[slot])\n"
        "vsetivli zero, 0, e32, m1, ta, ma\n"
        "vmv1r.v v1, v2\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vmv.s.x v1, zero\n"
        : [r] "=&f"(r)
        : [vl] "r"(vl), [k] "r"(attn_k), [o] "r"(attn_out), [sp] "r"(attn_spill),
          [slot] "r"(slot), [c] "f"(0.125f)
        : "t1", "t2", "fa5", "memory",
          "v1", "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return r;
}

int main(void) {
    uint32_t seed = 12345;
    for (int i = 0; i < GROUPS * GS + 64; i++) {
        seed = seed * 1664525u + 1013904223u;
        xin[i] = (float)((int32_t)(seed >> 8) - (1 << 23)) / (float)(1 << 20);
    }
    // a few all-zero groups exercise the wmax == 0 path
    for (int g = 7; g < GROUPS; g += 23) memset(&xin[g * GS], 0, GS * sizeof(float));
    for (int i = 0; i < 8 * 64; i++) attn_k[i] = 0.01f * (float)(i % 97);

    printf("VSTALL test %d groups %d begin\n", TEST, GROUPS);
    __asm__ volatile("vsetivli zero, 1, e32, m1, ta, ma\n vmv.s.x v1, zero" ::: "v1");
    uint64_t t0 = cyc();
    unsigned long it = 0;
    for (long p = 0; p < PASSES; p++) {
        uint32_t sum = 0;
        for (int g = 0; g < GROUPS; g++, it++) {
#if TEST == 3
            long da = 0, db = 0;
#else
            long da = (long)((it * 5) % 11) - 1;      // -1: no delay
            long db = (long)((it / 11) % 9) - 1;
#endif
            long vl = GS;
            if ((it % 17) == 5) vl = 64;              // VLMAX at e32 m8, VLEN 256
            if ((it % 29) == 3) vl = 1 + (long)(it % 31);
            quant_group(&xin[g * GS], &qout[g * GS], &sout[g], vl, da, db);
#if TEST == 4
            if ((g % ATTN_EVERY) == 1) kv_store(&xin[g * GS], (long)(it % 61), (it % 3) ? 64 : 32);
#endif
#if TEST >= 2
            if ((g % ATTN_EVERY) == 0) {
                float r = attn_block(GS);
                union { float f; uint32_t u; } c = { r }; sum += c.u;
            }
#endif
        }
        for (int g = 0; g < GROUPS; g++) { union { float f; uint32_t u; } c = { sout[g] }; sum = sum * 31 + c.u; }
        if ((p % PRINT_EVERY) == 0)
            printf("VSTALL pass %ld cyc %lu sum %08x\n", p, (unsigned long)(cyc() - t0), sum);
    }
    printf("VSTALL done\n");
    return 0;
}
