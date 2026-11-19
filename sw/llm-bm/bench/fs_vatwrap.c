// Hart-0 wedge, round 3 (results/m6/rtl-repro): the vps stale-VAT acc_done race.
//
// Mechanism under test (wdbg2-f2): SpecialSequencer.valid for an acc (reduction)
// instruction is cleared by `when (io.acc_done && acc)` (SpecialSequencer.scala:186),
// which follows the dispatch `when`. acc_done comes from Backend.scala:582-586,
// matched on vps.io.vat == vxs.io.vat with no vps.io.busy gate. While the vps is idle,
// vps.io.vat is the VAT of its previous instruction R0 and `acc` is still 1. VATs are
// 5-bit (32 IDs, no epoch). If an instruction X with VAT == VAT(R0) (32 dispatches
// after R0) fires its tail in a vxs on the very cycle the vps dispatches the next
// reduction R1, the vps drops R1 and R1's vxs waits forever for acc data.
//
// Each trial:
//   R0  vfredmax.vs v1, v4, v1            (e32 m1, vl 4)   -> vps (acc) , VAT V0
//   N   vadd.vi v24, v24, 0               (e32 m1, vl 4)   -> int vxs, VATs V0+1..V0+N
//   X   vfabs.v v16, v8                   (e32 m8, vl XVL) -> fp vxs,  VAT V0+N+1
//   [delay D]
//   R1  vfredmax.vs v2, v8, v1            (e32 m8, vl XVL) -> vps + fp vxs
//   vse32 v2 -> flw  (a dropped R1 wedges here, like the k_quantize_q8 site)
// N = 31 puts X on VAT V0+32 == V0. Sweeps N (28..34), XVL and D.
//
// Hang detection: a CLINT timer interrupt armed per trial (mtimecmp); the handler
// writes tohost = (code << 1) | 1 without locks or fences, so the run ends with
// "FAILED (tohost = code)" and code = 1 + trial index (decoded below / in the log).
// -DFORCE_HANG=<code>: spin forever after trial <code> (self-test of the detector).
// Prints "VATWRAP N=<n> ok" after each N, "VATWRAP done <trials>" at the end.
#include <stdio.h>
#include <stdint.h>

#define CLINT_MTIMECMP0 ((volatile uint64_t *)0x2004000UL)
#define CLINT_MTIME     ((volatile uint64_t *)0x200bff8UL)

#ifndef N_MIN
#define N_MIN 28
#endif
#ifndef N_MAX
#define N_MAX 34
#endif
#ifndef D_MAX
#define D_MAX 24
#endif
#define SLED 40
static const long xvls[] = {4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64};
#define NX (sizeof(xvls) / sizeof(xvls[0]))

extern volatile uint64_t tohost;
volatile uint64_t trial_code;
static float buf[64] __attribute__((aligned(64)));

__attribute__((naked, aligned(64))) void vw_trap(void) {
    __asm__ volatile(
        "la t0, trial_code\n ld t0, 0(t0)\n slli t0, t0, 1\n ori t0, t0, 1\n"
        "la t1, tohost\n sd t0, 0(t1)\n"
        "1: j 1b\n");
}

static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static inline __attribute__((always_inline)) void trial(long skip, long xvl, long d) {
    volatile float slot[4];
    float r;
    __asm__ volatile(
        "vsetivli zero, 4, e32, m1, ta, ma\n"
        "vfredmax.vs v1, v4, v1\n"                    // R0
        "la t0, 1f\n slli t1, %[skip], 2\n add t0, t0, t1\n jr t0\n"
        "1:\n"
        ".rept 40\n vadd.vi v24, v24, 0\n .endr\n"    // N = SLED - skip fillers
        "vsetvli zero, %[xvl], e32, m8, ta, ma\n"
        "vfabs.v v16, v8\n"                           // X
        "mv t0, %[d]\n"
        "2: addi t0, t0, -1\n bgez t0, 2b\n"
        "vfredmax.vs v2, v8, v1\n"                    // R1
        "vsetivli zero, 1, e32, m1, ta, ma\n"
        "vse32.v v2, (%[slot])\n"
        "flw %[r], 0(%[slot])\n"
        : [r] "=&f"(r)
        : [skip] "r"(skip), [xvl] "r"(xvl), [d] "r"(d - 1), [slot] "r"(slot)
        : "t0", "t1", "memory", "v1", "v2", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24");
    (void)r;
}

int main(void) {
    for (int i = 0; i < 64; i++) buf[i] = 0.25f * (float)(i - 20);
    __asm__ volatile(
        "vsetivli zero, 4, e32, m1, ta, ma\n vmv.v.i v1, 0\n vle32.v v4, (%0)\n vmv.v.i v24, 0\n"
        "li t0, 64\n vsetvli zero, t0, e32, m8, ta, ma\n vle32.v v8, (%0)\n"
        :: "r"(buf) : "t0", "v1", "v4", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "memory");

    // timer budget: measure mtime ticks per 100k cycles
    uint64_t m0 = *CLINT_MTIME, c0 = cyc();
    while (cyc() - c0 < 100000) ;
    uint64_t tpc = *CLINT_MTIME - m0;
    uint64_t budget = (tpc ? tpc : 1) * 4 + 2;         // ~400k cycles per trial
    printf("VATWRAP begin N=%d..%d nx=%d D<%d mtime/100kcyc=%lu budget=%lu ticks\n",
           N_MIN, N_MAX, (int)NX, D_MAX, (unsigned long)tpc, (unsigned long)budget);

    *CLINT_MTIMECMP0 = ~0ULL;
    __asm__ volatile("csrw mtvec, %0" :: "r"(vw_trap));
    __asm__ volatile("csrs mie, %0" :: "r"(1UL << 7));  // MTIE
    __asm__ volatile("csrs mstatus, %0" :: "r"(1UL << 3)); // MIE

    long n_trials = 0;
    for (long n = N_MIN; n <= N_MAX; n++) {
        uint64_t t0 = cyc();
        for (unsigned xi = 0; xi < NX; xi++)
            for (long d = 0; d < D_MAX; d++) {
#ifdef PRINT_TRIAL
                printf("T n=%ld xvl=%ld d=%ld\n", n, xvls[xi], d);
#endif
                trial_code = 1 + (uint64_t)(((n - N_MIN) * NX + xi) * D_MAX + d);
                *CLINT_MTIMECMP0 = *CLINT_MTIME + budget;
                trial(SLED - n, xvls[xi], d);
#ifdef FORCE_HANG
                if (trial_code == FORCE_HANG) for (;;) __asm__ volatile("");   // detector self-test
#endif
                *CLINT_MTIMECMP0 = ~0ULL;
                n_trials++;
            }
        printf("VATWRAP N=%ld ok cyc %lu\n", n, (unsigned long)(cyc() - t0));
    }
    printf("VATWRAP done %ld trials\n", n_trials);
    return 0;
}
