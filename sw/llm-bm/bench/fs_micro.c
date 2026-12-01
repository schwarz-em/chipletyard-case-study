// FireSim hang micro-tests (fs_probe.c pinned the hang to k_rmsnorm). One
// pattern per binary (-DTEST=<n>) so a hang in one cannot hide another:
//   1 vfmv.s.f + vfmv.f.s         FP vector -> scalar move only
//   2 vmv.s.x + vmv.x.s           int vector -> scalar move only
//   3 vfredusum.vs, result via vse32   FP unordered reduction, no scalar move
//   4 vfredosum.vs, result via vse32   FP ordered reduction
//   5 vredsum.vs (int), result via vse32
//   6 vfredusum.vs + vfmv.f.s     the k_rmsnorm (vsum_sq) pattern
//   7 vfredmax.vs, result via vse32
//   9 one fdiv.s completed, then vfmv.s.f + vfmv.f.s   (Shuttle Core.scala:1382 bug: should pass)
//  10 one fdiv.s completed, then an independent fdiv.s in flight
//     while vfmv.f.s writes back                       (should hang: the FP write is dropped)
// Test 1 is the from-reset case (divSqrt_wdata.valid never set: should hang).
// Prints MICRO <test> begin / end <cycles> <result bits>.
#include <stdio.h>
#include <stdint.h>

#ifndef TEST
#error "-DTEST=<n>"
#endif

static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static float xs[64] __attribute__((aligned(64)));
static uint32_t out[8] __attribute__((aligned(64)));

int main(void) {
    for (int i = 0; i < 64; i++) xs[i] = 0.5f + (float)i;
    printf("MICRO %d begin\n", TEST);
    uint64_t t0 = cyc(), res = 0;
#if TEST == 1
    float f;
    __asm__ volatile("vsetivli zero, 1, e32, m1, ta, ma\n vfmv.s.f v1, %1\n vfmv.f.s %0, v1"
                     : "=f"(f) : "f"(3.25f) : "v1");
    union { float f; uint32_t u; } c = { f }; res = c.u;
#elif TEST == 2
    uint64_t r;
    __asm__ volatile("vsetivli zero, 1, e32, m1, ta, ma\n vmv.s.x v1, %1\n vmv.x.s %0, v1"
                     : "=r"(r) : "r"(12345L) : "v1");
    res = r;
#elif TEST == 3 || TEST == 4 || TEST == 7
    size_t vl;
    __asm__ volatile(
        "vsetivli zero, 1, e32, m1, ta, ma\n vmv.s.x v1, zero\n"
        "li t0, 64\n vsetvli %0, t0, e32, m8, ta, ma\n vle32.v v8, (%1)\n"
#if TEST == 3
        "vfredusum.vs v1, v8, v1\n"
#elif TEST == 4
        "vfredosum.vs v1, v8, v1\n"
#else
        "vfredmax.vs v1, v8, v1\n"
#endif
        "vsetivli zero, 1, e32, m1, ta, ma\n vse32.v v1, (%2)\n"
        : "=&r"(vl) : "r"(xs), "r"(out) : "t0", "v1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
    res = out[0];
#elif TEST == 5
    size_t vl;
    __asm__ volatile(
        "vsetivli zero, 1, e32, m1, ta, ma\n vmv.s.x v1, zero\n"
        "li t0, 64\n vsetvli %0, t0, e32, m8, ta, ma\n vle32.v v8, (%1)\n"
        "vredsum.vs v1, v8, v1\n"
        "vsetivli zero, 1, e32, m1, ta, ma\n vse32.v v1, (%2)\n"
        : "=&r"(vl) : "r"(xs), "r"(out) : "t0", "v1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
    res = out[0];
#elif TEST == 6
    float f; size_t vl;
    __asm__ volatile(
        "vsetivli zero, 1, e32, m1, ta, ma\n vmv.s.x v1, zero\n"
        "li t0, 64\n vsetvli %1, t0, e32, m8, ta, ma\n vle32.v v8, (%2)\n"
        "vfmul.vv v8, v8, v8\n vfredusum.vs v1, v8, v1\n vfmv.f.s %0, v1\n"
        : "=f"(f), "=&r"(vl) : "r"(xs) : "t0", "v1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    union { float f; uint32_t u; } c = { f }; res = c.u;
#elif TEST == 9 || TEST == 10
    float f, d;
    // complete one divide first: its use (fmv.x.w) waits for the result
    uint32_t du;
    __asm__ volatile("fdiv.s %0, %2, %3\n fmv.x.w %1, %0" : "=&f"(d), "=r"(du) : "f"(7.0f), "f"(3.0f));
    printf("MICRO %d fdiv done %08x\n", TEST, du);
#if TEST == 9
    __asm__ volatile("vsetivli zero, 1, e32, m1, ta, ma\n vfmv.s.f v1, %1\n vfmv.f.s %0, v1"
                     : "=f"(f) : "f"(3.25f) : "v1");
#else
    float g;
    __asm__ volatile("vsetivli zero, 1, e32, m1, ta, ma\n vfmv.s.f v1, %2\n"
                     "fdiv.s %1, %3, %4\n vfmv.f.s %0, v1"
                     : "=&f"(f), "=&f"(g) : "f"(3.25f), "f"(11.0f), "f"(3.0f) : "v1");
    (void)g;
#endif
    union { float f; uint32_t u; } c = { f }; res = c.u;
#endif
    uint64_t dt = cyc() - t0;
    printf("MICRO %d end %lu %08lx\n", TEST, (unsigned long)dt, (unsigned long)res);
    return 0;
}
