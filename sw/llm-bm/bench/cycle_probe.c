// Splits a FireSim run's total target cycles into: before main (boot + TSI load),
// main itself, and after main returns (tohost exit detection). mcycle counts from
// reset, so the first value is the pre-main time. Pads the image with PAD_KB of
// initialized data to show how load time scales with image size.
#include <stdint.h>
#include <stdio.h>
#ifndef PAD_KB
#define PAD_KB 0
#endif
static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c; }
#if PAD_KB
volatile uint8_t pad[PAD_KB * 1024] = { 1 };
#endif
void __main(void) { for (;;) __asm__ volatile("wfi"); }   // park secondary harts
int main(void) {
    uint64_t t0 = rdcycle();
    printf("cycle_probe: main entry at cycle %lu (pad %d KiB)\n", (unsigned long)t0, PAD_KB);
    uint64_t t1 = rdcycle();
    printf("cycle_probe: main exit at cycle %lu (printf took %lu)\n", (unsigned long)t1, (unsigned long)(t1 - t0));
    return 0;
}
