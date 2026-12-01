// UCIe-over-D2D-bridge round-trip latency (ucie-validation request, 2026-11-11).
// One ELF per chip: -DCHIP_ID=<1..NCHIP> -DNCHIP=8 -DIRIS_MAP_N8 (ring wiring, include/d2d.h).
// Swept over +d2d_latency at runtime; the expected slope is ~2 cycles of RTT per cycle of L.
//
// Rank 0 (chip 1) measures, then rank 1 (chip 2) measures back to rank 0 (symmetry check);
// every other chip just takes part in the barriers. Each sample:
//   fence; rdcycle t0; ld x,(a); mv y,x (stalls until x returns); rdcycle t1
// so RTT = t1 - t0 includes the two rdcycles (see "LAT timer" = empty fence;rdcycle;rdcycle).
//
// Output (measuring chip's uartlog):
//   LAT <kind> <target> <hops> n <N> min <> p10 <> med <> p90 <> max <> mean <> cold <>
//     kind: timer | local-dram (cached, fresh lines) | local-unc (L2-bypass alias, fresh lines)
//           | local-tcm | rem-dram (peer DRAM, fresh lines) | rem-line (same peer line)
//           | rem-tcm | rem-st (remote store + fence)
//     target: chip id (1-based) or "-" for local; hops on the 8-ring
//   RB <target> PASS|FAIL      read-back of the remote stores
//   CYC main|hello|end <rdcycle>   phase markers for the sim-speed split (load vs bench)
//   LAT done fails <n>
#include <stdint.h>
#include <stdio.h>
#include "d2d.h"

#ifndef NS
#define NS 100                    // samples per measurement (plus one cold, discarded)
#endif
#define STRIDE   4096UL           // fresh line each sample (different DRAM pages)
#define BAR      0x8A000000UL     // barrier slots, 64 B per rank
#define DRAM_T   0x8B000000UL     // local/remote DRAM test area (NS+1 pages per use)
#define UNC_OFF  0x200000000UL    // L2-bypass alias of DRAM (include/iris_map.h)
#define TCM_T    0x70018000UL     // TCM rx area (free in this program)

static int fails;
static uint64_t bar_epoch = 2;
static void barrier(void) { d2d_barrier(BAR, &bar_epoch); }
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }

void __main(void) { for (;;) __asm__ volatile("wfi"); }   // hart 1 idles

static inline uint64_t t_load(uintptr_t a) {
    uint64_t t0, t1, x, y;
    __asm__ volatile("fence\n\trdcycle %0\n\tld %2, 0(%4)\n\tmv %3, %2\n\trdcycle %1"
                     : "=&r"(t0), "=&r"(t1), "=&r"(x), "=&r"(y) : "r"(a) : "memory");
    return t1 - t0;
}
static inline uint64_t t_store(uintptr_t a, uint64_t v) {
    uint64_t t0, t1;
    __asm__ volatile("fence\n\trdcycle %0\n\tsd %2, 0(%3)\n\tfence\n\trdcycle %1"
                     : "=&r"(t0), "=&r"(t1) : "r"(v), "r"(a) : "memory");
    return t1 - t0;
}
static inline uint64_t t_timer(void) {
    uint64_t t0, t1;
    __asm__ volatile("fence\n\trdcycle %0\n\trdcycle %1" : "=&r"(t0), "=&r"(t1) :: "memory");
    return t1 - t0;
}

static uint64_t s[NS];
static void report(const char *kind, int target, int hops, uint64_t cold) {
    uint64_t sum = 0;
    for (int i = 1; i < NS; i++) {          // insertion sort
        uint64_t v = s[i]; int j = i;
        while (j > 0 && s[j - 1] > v) { s[j] = s[j - 1]; j--; }
        s[j] = v;
    }
    for (int i = 0; i < NS; i++) sum += s[i];
    if (target) printf("LAT %s %d %d", kind, target, hops); else printf("LAT %s - 0", kind);
    printf(" n %d min %lu p10 %lu med %lu p90 %lu max %lu mean %lu cold %lu\n", NS,
           (unsigned long)s[0], (unsigned long)s[NS / 10], (unsigned long)s[NS / 2],
           (unsigned long)s[NS - 1 - NS / 10], (unsigned long)s[NS - 1], (unsigned long)(sum / NS),
           (unsigned long)cold);
}

// Strided loads: sample i reads base + i * stride (sample "-1" = cold, separate line).
static void lat_loads(const char *kind, int target, int hops, uintptr_t base, uintptr_t stride) {
    uint64_t cold = t_load(base);
    for (int i = 0; i < NS; i++) s[i] = t_load(base + (uintptr_t)(i + 1) * stride);
    report(kind, target, hops, cold);
}

static void measure(void) {
    uint64_t cold = t_timer();
    for (int i = 0; i < NS; i++) s[i] = t_timer();
    report("timer", 0, 0, cold);
    lat_loads("local-dram", 0, 0, DRAM_T, STRIDE);
    lat_loads("local-unc", 0, 0, DRAM_T + 0x200000UL + UNC_OFF, STRIDE);
    lat_loads("local-tcm", 0, 0, TCM_T, 64);

    // Rank 0: both 1-hop neighbours (ports 1 and 0), then 2 and 4 hops. Rank 1: back to rank 0.
    static const int peers0[] = { 1, 7, 2, 4 };
    static const int peers1[] = { 0 };
    const int *peers = D2D_RANK == 0 ? peers0 : peers1;
    int np = D2D_RANK == 0 ? 4 : 1;
    for (int k = 0; k < np; k++) {
        int p = peers[k], h = d2d_hops(D2D_RANK, p);
        // Each (measurer, peer) pair uses its own 1 MiB-aligned area in the peer's DRAM.
        uintptr_t area = DRAM_T + 0x800000UL + 0x100000UL * (uintptr_t)(8 * D2D_RANK + p);
        lat_loads("rem-dram", p + 1, h, d2d_rem(p, area), STRIDE);        // fresh line + page each sample
        lat_loads("rem-line", p + 1, h, d2d_rem(p, area), 0);             // same line, peer L2 hit after cold
        lat_loads("rem-tcm", p + 1, h, d2d_rem(p, TCM_T + 0x1000UL * (uintptr_t)D2D_RANK), 64);
        uintptr_t st = d2d_rem(p, area + 0x80000UL);
        uint64_t c0 = t_store(st, 0x5A5A0000ULL);
        for (int i = 0; i < NS; i++) s[i] = t_store(st + 8 * (uintptr_t)(i + 1), 0x5A5A0000ULL + i + 1);
        report("rem-st", p + 1, h, c0);
        int bad = 0;
        volatile uint64_t *r = (volatile uint64_t *)st;
        for (int i = 0; i <= NS; i++) bad += r[i] != 0x5A5A0000ULL + i;
        printf("RB %d %s\n", p + 1, bad ? "FAIL" : "PASS");
        fails += bad != 0;
    }
}

int main(void) {
    if (hartid() != 0) for (;;) __asm__ volatile("wfi");
    uint64_t c_main = d2d_rdcycle();         // target cycles spent in reset + program load
    d2d_router_init();
    printf("LAT chip %d N %d ns %d\n", CHIP_ID, NCHIP, NS);
    printf("CYC main %lu\n", (unsigned long)c_main);
    d2d_hello(BAR);
    printf("CYC hello %lu\n", (unsigned long)d2d_rdcycle());
    if (D2D_RANK == 0) measure();
    barrier();
    if (D2D_RANK == 1) measure();
    printf("CYC end %lu\n", (unsigned long)d2d_rdcycle());
    printf("LAT done fails %d\n", fails);   // before the final barrier (first exit aborts peers)
    D2D_FENCE();
    barrier();
    return fails != 0;
}
