// Micro repro for the d2d_pull startup hang (2026-11-11). 2 chips, KiB-sized fills, sized
// for a <= ~1M-cycle FireSim metasim (llm-bm/build/m5/metasim/run2.sh, N = 2).
// One ELF per chip: -DCHIP_ID=<1|2> -DNCHIP=2 -DMODE=<m> [-DIRIS_MAP_N8].
//
// MODE (each isolates one hypothesis; chip 1 = rank 0 is always the "early" chip):
//   1 SKEW   no fills. Chip 2 spins SKEW cycles before d2d_router_init, so chip 1's hello
//            writes reach chip 2 while chip 2's chip-ID register / router table are still
//            at reset. Expected: HANG if the cause is "inbound before router init".
//   2 RACE   both chips init the router first and handshake. Then chip 2 does bypass-alias
//            stores (FILL bytes) while chip 1 stores into chip 2's DRAM (BAR) in a loop.
//            Expected: PASS unless remote-write vs bypass-store traffic deadlocks (hyp. a).
//   3 BFENCE both chips init + handshake, then each does bypass-alias stores, fence, reads
//            back the last alias word, then one remote store + fence (hyp. b).
//   4 ORIG   the hung d2d_pull order, shrunk: fills (cached, alias, spad, cached) -> fence ->
//            router init -> banner -> hello. Chip 2 also spins SKEW before its fills, to stand
//            in for the per-chip fill-time spread on F2.
//   5 ORIGFIX MODE 4 with router init moved before the fills (expected PASS).
//
// Hart 1 is a watchdog: if hart 0's progress word doesn't change for WD cycles it prints
// "WEDGE stage <s> last <addr>" once. A wedge print with no hart-0 stall print means hart 0
// is stuck on one access (store/fence never acked), not spinning in a poll loop.
#include <stdint.h>
#include <stdio.h>
#include "d2d.h"

#ifndef MODE
#define MODE 1
#endif
#ifndef SKEW
#define SKEW 20000UL               // cycles; > link RTT (~200) + router init, << max-cycles
#endif
#ifndef FILL
#define FILL 8192u                 // bytes per fill region
#endif
#ifndef WD
#define WD 150000UL                // watchdog quiet period (cycles)
#endif
#ifndef STALL
#define STALL 200000UL             // hart-0 poll-loop stall report period (cycles)
#endif

#define BAR     0x8A000000UL
#define SRC_D   0x8C000000UL
#define SRC_U   0x8D000000UL
#define UNC_OFF 0x200000000UL
#define SRC_C   0x90000000UL
#define SRC_S   (IRIS_SPAD_BASE + 0x100000UL)

static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }

typedef struct {
    volatile uint64_t prog;        // hart 0 bumps on every step
    volatile uint64_t stage;       // hart 0's current stage
    volatile uint64_t last;        // address of the access hart 0 is about to make
    volatile uint64_t quit;
    uint64_t pad[4];
} wd_t;
static wd_t wd __attribute__((aligned(64)));
static inline void step(uint64_t stage, uint64_t addr) { wd.stage = stage; wd.last = addr; wd.prog++; }

static void hart1(void) {
    uint64_t seen = wd.prog, t = d2d_rdcycle();
    int fired = 0;
    while (!wd.quit) {
        uint64_t p = wd.prog;
        if (p != seen) { seen = p; t = d2d_rdcycle(); fired = 0; continue; }
        if (!fired && d2d_rdcycle() - t > WD) {
            fired = 1;
            printf("WEDGE chip %d stage %lu last %lx prog %lu\n", CHIP_ID,
                   (unsigned long)wd.stage, (unsigned long)wd.last, (unsigned long)p);
        }
    }
    for (;;) __asm__ volatile("wfi");
}

void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}

static void spin(uint64_t n) { uint64_t t = d2d_rdcycle(); while (d2d_rdcycle() - t < n) ; }
static void fill(uintptr_t a, uint64_t seed, size_t n, uint64_t stage) {
    volatile uint64_t *p = (volatile uint64_t *)a;
    for (size_t w = 0; w < n / 8; w++) { if ((w & 63) == 0) step(stage, a + 8 * w); p[w] = seed ^ w; }
}

// d2d_hello with progress steps and a stall report (same protocol as include/d2d.h).
static void hello(void) {
    volatile uint64_t *my = (volatile uint64_t *)BAR;
    for (int p = 0; p < NCHIP; p++) my[8 * p] = 0;
    D2D_FENCE();
    uint64_t t0 = d2d_rdcycle(), next = STALL;
    for (int phase = 1; phase <= 2; phase++) {
        for (;;) {
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK) {
                    uintptr_t a = d2d_rem(p, BAR + 64 * (uintptr_t)D2D_RANK);
                    step(10 + phase, a);
                    d2d_w64(a, (uint64_t)phase);
                }
            step(20 + phase, 0);
            D2D_FENCE();
            step(30 + phase, 0);
            if (phase == 2) break;
            int all = 1;
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK && my[8 * p] < 1) all = 0;
            if (all) break;
            spin(500);
            if (d2d_rdcycle() - t0 > next) { next += STALL; printf("HELLO stall p1 slot %lu\n", (unsigned long)my[8 * (1 - D2D_RANK)]); }
        }
    }
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK)
            while (my[8 * p] < 2) {
                step(40, 0);
                if (d2d_rdcycle() - t0 > next) { next += STALL; printf("HELLO stall p2 slot %lu\n", (unsigned long)my[8 * p]); }
            }
    D2D_FENCE();
    printf("STAGE hello %lu\n", (unsigned long)(d2d_rdcycle() - t0));
}

static __attribute__((unused)) void fills(void) {
    fill(SRC_D, 1, FILL, 1);
    fill(UNC_OFF + SRC_U, 2, FILL, 2);
    fill(SRC_S, 3, FILL, 3);
    fill(SRC_C, 4, FILL / 4, 4);
    D2D_FENCE();
}

int main(void) {
#if NCHIP != 2
#error "d2d_hangrepro is a 2-chip repro"
#endif
    printf("REPRO chip %d mode %d skew %lu fill %u\n", CHIP_ID, MODE, (unsigned long)SKEW, FILL);
    step(0, 0);
#if MODE == 1
    if (CHIP_ID == 2) spin(SKEW);
    d2d_router_init();
    printf("STAGE router\n");
    hello();
#elif MODE == 2 || MODE == 3
    d2d_router_init();
    spin(2000);                    // both chips programmed before anything remote
    hello();
#if MODE == 2
    if (CHIP_ID == 2) {
        fill(UNC_OFF + SRC_U, 2, 2 * FILL, 50);
        D2D_FENCE();
        printf("STAGE alias-fill done\n");
    } else {
        uintptr_t a = d2d_rem(1, BAR + 64 * 7);   // a slot nobody polls
        for (uint64_t i = 0; i < FILL / 8; i++) { step(51, a); d2d_w64(a, i); D2D_FENCE(); }
        printf("STAGE remote-writes done\n");
    }
#else
    fill(UNC_OFF + SRC_U, 2, FILL, 60);
    D2D_FENCE();
    uint64_t last = *(volatile uint64_t *)(UNC_OFF + SRC_U + FILL - 8);
    printf("STAGE alias readback %s\n", last == (2 ^ (FILL / 8 - 1)) ? "ok" : "BAD");
    uintptr_t a = d2d_rem(1 - D2D_RANK, BAR + 64 * 7);
    step(61, a); d2d_w64(a, 1); D2D_FENCE();
    printf("STAGE remote store ok\n");
#endif
#elif MODE == 4
    if (CHIP_ID == 2) spin(SKEW);
    fills();
    d2d_router_init();
    printf("STAGE router (fills before)\n");
    hello();
#elif MODE == 5
    d2d_router_init();
    if (CHIP_ID == 2) spin(SKEW);
    fills();
    printf("STAGE fills (router before)\n");
    hello();
#endif
    // Final barrier so neither chip exits while the other still talks to it.
    uint64_t ep = 2;
    step(90, 0);
    d2d_barrier(BAR, &ep);
    wd.quit = 1;
    printf("REPRO done\n");
    return 0;
}
