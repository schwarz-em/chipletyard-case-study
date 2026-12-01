// M5 gate 0: chip-to-chip transport over UCIe (plans/M5.md T2, T5.1).
// One ELF per chip: -DCHIP_ID=<1..NCHIP> -DNCHIP=<n> (2..3; 4 or 8 with MAP=n8). Every chip runs the same
// sequence; chips meet at barriers. Hart 0 (Shuttle) drives; hart 1 (Rocket,
// mempress) serves copy and background-stream requests through a mailbox.
//
// Output (each chip, its own uartlog):
//   D2D chip <id> N <n> reps <r> rounds <R>
//   ACC <dram|spad|tcm> <peer> PASS|FAIL        remote write by the peer, checked locally
//   RRD <dram|spad|tcm> <peer> PASS|FAIL        remote read-back of what we wrote
//   RTT <dram|spad|tcm> <peer> <cycles>         remote 8-B load, mean of 32
//   PUSH <scalar|vector|mempress> <spad|tcm> <bytes> <cycles> <B/cycle x100>
//                                               all chips push to all peers at once; cycles incl. fence
//   ORDER <rounds> <errors>                     push+flag stress, payload checked every round
//   AR <vector|mempress> <idle|stream> <tcm|spad> <dim> <B> <mean> <min> <max> PASS|FAIL
//                                               direct-push all-reduce, rank-order sum, bit-checked
//   D2D done fails <n>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "d2d.h"

#ifndef REPS
#define REPS 8              // all-reduce repetitions per config (FPGA: 200)
#endif
#ifndef ROUNDS
#define ROUNDS 64           // ordering stress rounds (FPGA: 10000)
#endif

// Local memory map (same on every chip)
#define MAILBOX   0x89000000UL               // hart-1 mailbox (cached DRAM)
#define BAR       0x8A000000UL               // barrier flags, 64 B per rank
#define DRAM_T    0x8A100000UL               // access tests
#define SRC       0x8A200000UL               // push sources (cached)
#define PART      0x8A400000UL               // all-reduce partials and results
#define SPAD_T    (IRIS_SPAD_BASE + 0x100000UL) // scratchpad test / rx area (+1 MiB)
#define TCM_STREAM 0x70000000UL              // background stream target (96 KiB)
#define TCM_RX    0x70018000UL               // 32 KiB free above 2 x 48 KiB slots
#define TCM_RX_BYTES (28u * 1024u)
#define RX_FLAGS_OFF (28u * 1024u)           // flags: last 4 KiB of the rx area
#define SPAD_STREAM_SRC (IRIS_SPAD_BASE + 0x200000UL) // background stream source (+2 MiB: fits the 4 MiB build)

static int fails;
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }

// ---------------------------------------------------------------- hart 1
static void mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    D2D_FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    D2D_FENCE();
}

#if NCHIP > 4
#define MAXJ 8              // >= NCHIP - 1 (one job per peer)
#else
#define MAXJ 4
#endif
typedef struct {
    volatile uint64_t req, done;             // push request: seq; done when done == req
    volatile uint64_t nj;
    volatile uint64_t dst[MAXJ], src[MAXJ], n[MAXJ], fdst[MAXJ], fval[MAXJ];
    volatile uint64_t pad[2];
    volatile uint64_t stream;                // 1: stream spad -> TCM between requests
    volatile uint64_t chunks;                // background chunks copied
    volatile uint64_t quit;
} mailbox_t;
#define MB ((mailbox_t *)MAILBOX)

static void hart1(void) {
    uint64_t seen = 0;
    for (;;) {
        if (MB->quit) break;
        uint64_t r = MB->req;
        if (r != seen) {
            D2D_FENCE();
            for (uint64_t j = 0; j < MB->nj; j++) {
                mempress_copy(MB->dst[j], MB->src[j], MB->n[j]);
                if (MB->fdst[j]) { d2d_w64(MB->fdst[j], MB->fval[j]); D2D_FENCE(); }
            }
            seen = r;
            MB->done = r;
            D2D_FENCE();
        } else if (MB->stream) {
            mempress_copy(TCM_STREAM + (MB->chunks & 1) * 0xC000, SPAD_STREAM_SRC, 40 * 1024);
            MB->chunks++;
        }
    }
    for (;;) __asm__ volatile("wfi");
}

void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}

// ---------------------------------------------------------------- barriers
static uint64_t bar_epoch = 2;          // d2d_hello leaves the slots at 2
static void barrier(void) { d2d_barrier(BAR, &bar_epoch); }

// ---------------------------------------------------------------- patterns
static inline uint64_t pat(uint64_t seed, uint64_t w) { return (w * 0x9E3779B97F4A7C15ULL) ^ seed; }
static void fill(uintptr_t a, uint64_t seed, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)a;
    for (size_t w = 0; w < n / 8; w++) p[w] = pat(seed, w);
}
static int check(uintptr_t a, uint64_t seed, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)a;
    int bad = 0;
    for (size_t w = 0; w < n / 8; w++) bad += p[w] != pat(seed, w);
    return bad;
}

static const char *const tname[3] = { "dram", "spad", "tcm" };
static const uintptr_t tbase[3] = { DRAM_T, SPAD_T, TCM_RX };

// ---------------------------------------------------------------- 1. access, read-back, RTT
static void test_access(void) {
    const size_t n = 256;
    // Each chip writes its slot (rank * 512) in every peer's area for each target.
    for (int t = 0; t < 3; t++)
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            uintptr_t dst = d2d_rem(p, tbase[t] + 512 * (uintptr_t)D2D_RANK);
            volatile uint64_t *d = (volatile uint64_t *)dst;
            for (size_t w = 0; w < n / 8; w++) d[w] = pat(0xA0 + 16 * t + D2D_RANK, w);
            D2D_FENCE();
            int bad = 0;
            for (size_t w = 0; w < n / 8; w++) bad += d[w] != pat(0xA0 + 16 * t + D2D_RANK, w);
            printf("RRD %s %d %s\n", tname[t], p + 1, bad ? "FAIL" : "PASS");
            fails += bad != 0;
        }
    barrier();
    for (int t = 0; t < 3; t++)
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            int bad = check(tbase[t] + 512 * (uintptr_t)p, 0xA0 + 16 * t + p, n);
            printf("ACC %s %d %s\n", tname[t], p + 1, bad ? "FAIL" : "PASS");
            fails += bad != 0;
        }
    barrier();
    for (int t = 0; t < 3; t++)
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            volatile uint64_t *s = (volatile uint64_t *)d2d_rem(p, tbase[t] + 4096);
            uint64_t acc = 0, t0 = d2d_rdcycle();
            for (int i = 0; i < 32; i++) acc += s[(i * 8) & 63];
            uint64_t dt = d2d_rdcycle() - t0;
            printf("RTT %s %d %lu\n", tname[t], p + 1, (unsigned long)(dt / 32 + (acc & 0)));
        }
    barrier();
}

// ---------------------------------------------------------------- 2. push bandwidth
static uint64_t mb_req;
static void mb_push(int nj, const uintptr_t *dst, const uintptr_t *src, const size_t *n,
                    const uintptr_t *fdst, const uint64_t *fval) {
    for (int j = 0; j < nj; j++) {
        MB->dst[j] = dst[j]; MB->src[j] = src[j]; MB->n[j] = n[j];
        MB->fdst[j] = fdst ? fdst[j] : 0; MB->fval[j] = fval ? fval[j] : 0;
    }
    MB->nj = nj;
    D2D_FENCE();
    MB->req = ++mb_req;
}
static void mb_wait(void) { while (MB->done != mb_req) ; D2D_FENCE(); }

static void test_push(void) {
    static const size_t sizes[] = { 64, 256, 1024, 4096, 16384, 65536 };
    fill(SRC, 0x55, 65536);
    D2D_FENCE();
    for (int m = 0; m < 3; m++)                 // scalar, vector, mempress
        for (int t = 1; t < 3; t++)             // spad, tcm
            for (unsigned si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
                size_t n = sizes[si];
                if (t == 2 && n > 8192) continue;           // TCM rx: 8 KiB per sender (3 x 8 <= 28 KiB)
                if (m == 0 && n > 1024) continue;           // scalar remote stores: ~195 cycles each, serialized
                uintptr_t dsts[MAXJ], srcs[MAXJ]; size_t ns[MAXJ]; int nj = 0;
                for (int p = 0; p < NCHIP; p++) {
                    if (p == D2D_RANK) continue;
                    // per-sender slot so concurrent pushes don't overlap
                    uintptr_t off = t == 2 ? (uintptr_t)D2D_RANK * 0x2000 : 0x20000 + (uintptr_t)D2D_RANK * 0x10000;
                    dsts[nj] = d2d_rem(p, tbase[t] + off);
                    srcs[nj] = SRC; ns[nj] = n; nj++;
                }
                barrier();
                uint64_t t0 = d2d_rdcycle();
                if (m == 2) { mb_push(nj, dsts, srcs, ns, 0, 0); mb_wait(); }
                else for (int j = 0; j < nj; j++) {
                    if (m == 0) d2d_scopy(dsts[j], srcs[j], n); else d2d_vcopy(dsts[j], srcs[j], n);
                }
                D2D_FENCE();
                uint64_t dt = d2d_rdcycle() - t0;
                static const char *const mn[3] = { "scalar", "vector", "mempress" };
                printf("PUSH %s %s %lu %lu %lu\n", mn[m], tname[t], (unsigned long)n, (unsigned long)dt,
                       (unsigned long)(100UL * n * nj / (dt ? dt : 1)));
            }
    barrier();
}

// ---------------------------------------------------------------- 3. ordering stress
// Rounds alternate between two sets; payload 1152 B (15M dim at B=1) per sender.
#define OPAY 1152
static uintptr_t rx_data(uintptr_t rx, int set, int slot, size_t bytes) {
    return rx + ((uintptr_t)set * NCHIP + (uintptr_t)slot) * bytes;
}
static uintptr_t rx_flag(uintptr_t rx, int set, int slot) {
    uintptr_t off = rx == TCM_RX ? RX_FLAGS_OFF : 0x40000;     // spad: flags 256 KiB above the data
    return rx + off + ((uintptr_t)set * NCHIP + (uintptr_t)slot) * 64;
}

static void test_order(void) {
    int errs = 0;
    for (int i = 0; i < 2 * NCHIP; i++) *(volatile uint64_t *)rx_flag(TCM_RX, i / NCHIP, i % NCHIP) = 0;
    barrier();
    for (uint64_t r = 1; r <= ROUNDS; r++) {
        int set = r & 1;
        uint64_t *src = (uint64_t *)SRC;
        for (int w = 0; w < OPAY / 8; w++) src[w] = pat(r * 8 + D2D_RANK, w);
        D2D_FENCE();
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            d2d_vcopy(d2d_rem(p, rx_data(TCM_RX, set, D2D_RANK, OPAY)), SRC, OPAY);
        }
        D2D_FENCE();
        for (int p = 0; p < NCHIP; p++)
            if (p != D2D_RANK) d2d_w64(d2d_rem(p, rx_flag(TCM_RX, set, D2D_RANK)), r);
        D2D_FENCE();
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            while (*(volatile uint64_t *)rx_flag(TCM_RX, set, p) != r) ;
            errs += check(rx_data(TCM_RX, set, p, OPAY), r * 8 + p, OPAY) != 0;
        }
    }
    printf("ORDER %d %d\n", ROUNDS, errs);
    fails += errs != 0;
    barrier();
}

// ---------------------------------------------------------------- 4. all-reduce
static uint64_t ar_seq;

// One direct-push all-reduce of n floats at `part` into `x`: x += sum_r p_r (rank order).
static void allreduce(int mp, uintptr_t rx, float *x, const float *part, size_t n) {
    size_t bytes = n * 4;
    uint64_t seq = ++ar_seq;
    int set = seq & 1;
    if (mp) {
        uintptr_t dsts[MAXJ], srcs[MAXJ], fd[MAXJ]; size_t ns[MAXJ]; uint64_t fv[MAXJ]; int nj = 0;
        for (int p = 0; p < NCHIP; p++) {
            if (p == D2D_RANK) continue;
            dsts[nj] = d2d_rem(p, rx_data(rx, set, D2D_RANK, bytes)); srcs[nj] = (uintptr_t)part;
            ns[nj] = bytes; fd[nj] = d2d_rem(p, rx_flag(rx, set, D2D_RANK)); fv[nj] = seq; nj++;
        }
        mb_push(nj, dsts, srcs, ns, fd, fv);
        mb_wait();
    } else {
        for (int p = 0; p < NCHIP; p++)
            if (p != D2D_RANK) d2d_vcopy(d2d_rem(p, rx_data(rx, set, D2D_RANK, bytes)), (uintptr_t)part, bytes);
        D2D_FENCE();
        for (int p = 0; p < NCHIP; p++)
            if (p != D2D_RANK) d2d_w64(d2d_rem(p, rx_flag(rx, set, D2D_RANK)), seq);
        D2D_FENCE();
    }
    const float *ps[NCHIP];
    for (int p = 0; p < NCHIP; p++) {
        if (p == D2D_RANK) { ps[p] = part; continue; }
        while (*(volatile uint64_t *)rx_flag(rx, set, p) != seq) ;
        ps[p] = (const float *)rx_data(rx, set, p, bytes);
    }
    D2D_FENCE();
    d2d_vsum_into(x, ps, NCHIP, n);
}

static float partval(int r, size_t i, int rep) { return (float)((int)((i * 37 + r * 101 + rep * 13) % 97) - 48) * 0.03125f + 0.001f * r; }

static void test_allreduce(void) {
    static const int dims[] = { 64, 288, 512 }, bs[] = { 1, 4 };
    for (int mp = 0; mp < 2; mp++)
        for (int bg = 0; bg < 2; bg++)
            for (int t = 1; t < 3; t++)
                for (unsigned di = 0; di < 3; di++)
                    for (unsigned bi = 0; bi < 2; bi++) {
                        size_t n = (size_t)dims[di] * bs[bi], bytes = n * 4;
                        uintptr_t rx = t == 2 ? TCM_RX : SPAD_T;
                        if (t == 2 && 2 * NCHIP * bytes > TCM_RX_BYTES) {
                            printf("AR %s %s %s %d %d SKIP\n", mp ? "mempress" : "vector", bg ? "stream" : "idle",
                                   tname[t], dims[di], bs[bi]);
                            continue;
                        }
                        for (int i = 0; i < 2 * NCHIP; i++) *(volatile uint64_t *)rx_flag(rx, i / NCHIP, i % NCHIP) = 0;
                        ar_seq = 0;
                        float *x = (float *)PART, *part = (float *)(PART + 0x10000);
                        for (size_t i = 0; i < n; i++) x[i] = 0.5f;
                        if (bg) { MB->chunks = 0; D2D_FENCE(); MB->stream = 1; }
                        barrier();
                        uint64_t sum = 0, mn = ~0ULL, mx = 0;
                        for (int rep = 0; rep < REPS; rep++) {
                            for (size_t i = 0; i < n; i++) part[i] = partval(D2D_RANK, i, rep);
                            D2D_FENCE();
                            uint64_t t0 = d2d_rdcycle();
                            allreduce(mp, rx, x, part, n);
                            uint64_t dt = d2d_rdcycle() - t0;
                            sum += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
                        }
                        if (bg) { MB->stream = 0; D2D_FENCE(); }
                        // expected: same rank-order sums, scalar
                        int bad = 0;
                        for (size_t i = 0; i < n; i++) {
                            float e = 0.5f;
                            for (int rep = 0; rep < REPS; rep++) {
                                float s = partval(0, i, rep);
                                for (int r = 1; r < NCHIP; r++) s += partval(r, i, rep);
                                e = e + s;
                            }
                            uint32_t a, b; memcpy(&a, &x[i], 4); memcpy(&b, &e, 4);
                            bad += a != b;
                        }
                        fails += bad != 0;
                        printf("AR %s %s %s %d %d %lu %lu %lu %s\n", mp ? "mempress" : "vector", bg ? "stream" : "idle",
                               tname[t], dims[di], bs[bi], (unsigned long)(sum / REPS), (unsigned long)mn,
                               (unsigned long)mx, bad ? "FAIL" : "PASS");
                        barrier();      // nobody reuses the rx sets while a peer still reads them
                    }
}

int main(void) {
    MB->req = MB->done = MB->stream = MB->quit = MB->chunks = 0;
    D2D_FENCE();
    d2d_router_init();
    printf("D2D chip %d N %d reps %d rounds %d\n", CHIP_ID, NCHIP, REPS, ROUNDS);
    uint64_t t0 = d2d_rdcycle();
    d2d_hello(BAR);                     // tolerant of peers starting at different times
    printf("HELLO %lu\n", (unsigned long)(d2d_rdcycle() - t0));
    test_access();
    test_push();
    test_order();
    test_allreduce();
    MB->quit = 1;
    // Print before the final barrier: when the first node exits, FireSim's D2D
    // driver aborts its peers ("peer closed the link").
    printf("D2D done fails %d\n", fails);
    D2D_FENCE();
    barrier();
    return fails != 0;
}
