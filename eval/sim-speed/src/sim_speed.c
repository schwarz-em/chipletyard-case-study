// 1-chip FireSim speed probe (chiplet-paper request, 2026-11-16). Compute-bound, no memory traffic:
// a register-only xorshift loop on hart 0, other harts parked in WFI. Three HTIF lines only:
//   CYC hello <c0>          at main
//   CYC mid <c1>            after a WARM-cycle warm-up spin
//   CYC end <c2> ...        after a MEAS-cycle measured spin
// Bench-phase rate = (c2 - c1) / (wall(CYC end) - wall(CYC mid)); each stamp follows one printf, so
// the printf cost appears at both ends and cancels.
#include <stdint.h>
#include <stdio.h>
#ifndef WARM
#define WARM 5000000ULL
#endif
#ifndef MEAS
#define MEAS 40000000ULL
#endif
static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
void __main(void) { for (;;) __asm__ volatile("wfi"); }
static uint64_t spin(uint64_t cycles, uint64_t *x, uint64_t *n) {
    uint64_t end = rdcycle() + cycles, acc = 0, v = *x;
    while (rdcycle() < end) {
        for (int i = 0; i < 256; i++) { v ^= v << 13; v ^= v >> 7; v ^= v << 17; acc += v; }
        (*n)++;
    }
    *x = v; return acc;
}
int main(void) {
    uint64_t x = 88172645463325252ULL, n = 0, acc;
    printf("CYC hello %lu\n", (unsigned long)rdcycle());
    acc = spin(WARM, &x, &n);
    uint64_t c1 = rdcycle();
    printf("CYC mid %lu\n", (unsigned long)c1);
    uint64_t c1b = rdcycle();
    acc += spin(MEAS, &x, &n);
    uint64_t c2 = rdcycle();
    printf("CYC end %lu mid %lu after_mid_printf %lu iters %lu acc %lx\n",
           (unsigned long)c2, (unsigned long)c1, (unsigned long)c1b, (unsigned long)n, (unsigned long)acc);
    return 0;
}
