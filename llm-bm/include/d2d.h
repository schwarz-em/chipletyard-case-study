// Chip-to-chip transport over the UCIe chiplet router (plans/M5.md T2, gate 0).
// Bare builds only. One ELF per chip: -DCHIP_ID=<1..NCHIP> -DNCHIP=<2|3|4> (4: ring, TP_RING).
//
// Addressing: peer chip `c` sees our local address `a` at a + D2D_WINDOW * c
// (WithOffchipAddressRange, chipyard-study-iris tests/d2d-test.c). The receiver
// sees its own local address.
//
// Wiring (PLAN.md 4.3b, node = chip id - 1):
//   N=2: 0_0=1:0 1_0=0:0
//   N=3: 0_1=1:0 1_0=0:1 1_1=2:0 2_0=1:1 2_1=0:0 0_0=2:1   (ring of 3: every pair direct)
#ifndef D2D_H
#define D2D_H
#include <stdint.h>
#include <stddef.h>

#ifndef CHIP_ID
#error "d2d.h needs -DCHIP_ID=<1..NCHIP>"
#endif
#ifndef NCHIP
#error "d2d.h needs -DNCHIP=<2|3>"
#endif
#if NCHIP < 2 || NCHIP > 4 || CHIP_ID < 1 || CHIP_ID > NCHIP
#error "d2d.h supports NCHIP 2..4 and CHIP_ID 1..NCHIP"
#endif
#if NCHIP == 4 && !defined(TP_RING)
#error "NCHIP 4 is a ring (neighbour links only): build with TP_RING (d2d_hello/d2d_barrier below write to every peer)"
#endif

#define D2D_WINDOW        0x800000000UL
#define D2D_ROUTER_MMIO   0x4000UL
#define D2D_CHIP_ID_ADDR  0x4080UL
#define D2D_RANK          (CHIP_ID - 1)           // 0-based rank = FireSim node id

#define D2D_FENCE() __asm__ volatile("fence" ::: "memory")

static inline uint64_t d2d_rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

// Remote alias of local address `a` on rank `r`.
static inline uintptr_t d2d_rem(int r, uintptr_t a) { return a + D2D_WINDOW * (uintptr_t)(r + 1); }

// Port (0/1) that reaches rank `peer` from rank `me`, per the wiring above.
static inline int d2d_port(int me, int peer) {
#if NCHIP == 2
    (void)me; (void)peer; return 0;
#elif NCHIP == 4
    // ring of 4 (plans/M6.md D6): port 1 -> right neighbour (rank + 1), port 0 -> left;
    // the opposite chip (rank + 2) has no link and no route (TP_RING never writes to it)
    if (peer == (me + 1) % 4) return 1;
    if (peer == (me + 3) % 4) return 0;
    return -1;
#else
    // node0: port1->1, port0->2; node1: port0->0, port1->2; node2: port0->1, port1->0
    static const int8_t tab[3][3] = { { -1, 1, 0 }, { 0, -1, 1 }, { 1, 0, -1 } };
    return tab[me][peer];
#endif
}

static inline void d2d_w64(uintptr_t a, uint64_t v) { *(volatile uint64_t *)a = v; }

// Program our chip id and one router entry per peer (entry i = i-th peer).
static inline void d2d_router_init(void) {
    d2d_w64(D2D_CHIP_ID_ADDR, CHIP_ID);
    int e = 0;
    for (int p = 0; p < NCHIP; p++) {
        if (p == D2D_RANK || d2d_port(D2D_RANK, p) < 0) continue;
        uintptr_t base = D2D_ROUTER_MMIO + (uintptr_t)e * 32;
        d2d_w64(base + 8, (uint64_t)(p + 1));                 // chip id
        d2d_w64(base + 16, (uint64_t)d2d_port(D2D_RANK, p));  // port
        d2d_w64(base + 0, 1);                                 // valid
        e++;
    }
    D2D_FENCE();
}

// Startup handshake, safe against peers that start (finish loading) at different
// times and against stale values left in memory by an earlier run. `slots` is the
// local address of NCHIP u64 flags at 64-B stride; slot p is written only by rank p.
// Phase 1: clear our slots, then keep re-sending 1 to every peer until every peer's
// 1 (or 2) has arrived: a peer's value arriving means it has already cleared, so
// nothing we send afterwards is lost. Phase 2: send 2 once, wait for every peer's 2.
// Afterwards the slots hold 2; d2d_barrier() continues the count from there.
static inline void d2d_hello(uintptr_t slots) {
    volatile uint64_t *my = (volatile uint64_t *)slots;
    for (int p = 0; p < NCHIP; p++) my[8 * p] = 0;
    D2D_FENCE();
    for (int phase = 1; phase <= 2; phase++) {
        for (;;) {
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK) d2d_w64(d2d_rem(p, slots + 64 * (uintptr_t)D2D_RANK), (uint64_t)phase);
            D2D_FENCE();
            if (phase == 2) break;                      // phase 2: send once
            int all = 1;
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK && my[8 * p] < 1) all = 0;
            if (all) break;
            for (volatile int i = 0; i < 2000; i++) ;   // don't flood the link while waiting
        }
    }
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK) while (my[8 * p] < 2) ;
    D2D_FENCE();
}

// Barrier on the same slots (after d2d_hello): epoch counts up from 2.
static inline void d2d_barrier(uintptr_t slots, uint64_t *epoch) {
    volatile uint64_t *my = (volatile uint64_t *)slots;
    uint64_t e = ++*epoch;
    D2D_FENCE();
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK) d2d_w64(d2d_rem(p, slots + 64 * (uintptr_t)D2D_RANK), e);
    D2D_FENCE();
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK) while (my[8 * p] < e) ;
    D2D_FENCE();
}

// Copy n bytes (multiple of 4) with RVV loads/stores, inline asm only (the M3 rule:
// no compiler vector code after the VME config). Clobbers v0-v7.
static inline void d2d_vcopy(uintptr_t dst, uintptr_t src, size_t n) {
    size_t w = n / 4;
    while (w) {
        size_t vl;
        __asm__ volatile(
            "vsetvli %0, %1, e32, m8, ta, ma\n\t"
            "vle32.v v0, (%2)\n\t"
            "vse32.v v0, (%3)\n\t"
            : "=&r"(vl) : "r"(w), "r"(src), "r"(dst)
            : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
        w -= vl; src += vl * 4; dst += vl * 4;
    }
}

// Scalar 8-byte stores (n multiple of 8).
static inline void d2d_scopy(uintptr_t dst, uintptr_t src, size_t n) {
    volatile uint64_t *d = (volatile uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    for (size_t i = 0; i < n / 8; i++) d[i] = s[i];
}

// x[i] += p_0[i] + p_1[i] + ... in rank order (p[r] for r in 0..nr-1), n floats.
// Inline-asm RVV; identical rounding to the scalar loop with -ffp-contract=off.
static inline void d2d_vsum_into(float *x, const float *const *p, int nr, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl;
        __asm__ volatile("vsetvli %0, %1, e32, m8, ta, ma\n\t"
                         "vle32.v v8, (%2)\n\t"
                         : "=&r"(vl) : "r"(n - i), "r"(p[0] + i) : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
        for (int r = 1; r < nr; r++)
            __asm__ volatile("vle32.v v16, (%0)\n\t"
                             "vfadd.vv v8, v8, v16\n\t"
                             :: "r"(p[r] + i) : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                               "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
        __asm__ volatile("vle32.v v16, (%0)\n\t"
                         "vfadd.vv v16, v16, v8\n\t"
                         "vse32.v v16, (%0)\n\t"
                         :: "r"(x + i) : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
        i += vl;
    }
}

#endif
