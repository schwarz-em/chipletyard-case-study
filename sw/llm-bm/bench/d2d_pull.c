// Remote bulk reads over UCIe (pull), for the load-balanced attention case study
// (check 2, 2026-11-11): can the copy engine (mempress, hart 1) read another chip's
// memory through the D2D window, at what rate, and how does that change with hops,
// with the owner's HBM busy, and with several chips pulling from one owner at once?
//
// One ELF per chip: -DCHIP_ID=<1..8> -DNCHIP=8 -DIRIS_MAP_N8 (ring wiring, include/d2d.h).
// Rank 0 (chip 1) measures tests 1-4; test 5 (fan-in) has ranks 1..k pull from rank 0.
// Every copy is timed on hart 1 (rdcycle around the mempress call) and checked on hart 0.
// Hart 0 waits for each copy with a timeout, so a copy that never finishes is reported
// (TIMEOUT) instead of hanging the run; after a timeout no further mempress tests run.
//
// Output (each chip's uartlog):
//   PULL chip <id> N <n> timeout <cycles>
//   LOCAL <src> <dst> <bytes> min <> mean <> Bx100 <> PASS|FAIL        local copies, reference
//   PULL <src> <dst> <owner> <hops> <bytes> min <> mean <> Bx100 <> PASS|FAIL
//        src: dram (owner's cached DRAM, through the owner's L2) | unc (owner's L2-bypass alias)
//             | spad (owner's scratchpad); dst: spad | tcm (local)
//   VPULL <src> <owner> <hops> <bytes> cycles <> Bx100 <> PASS|FAIL    hart 0 vector loads
//   BUSY <owner> <bytes> idle <cycles> busy <cycles> slowdown_x100 <>  owner streams its HBM
//   OWNER k <k> stream_Bx100 <busy-rate> wall_Bx100 <wall-rate> bytes <> window <cycles>
//        owner (rank 0) streams its HBM via the bypass alias while k peers pull its HBM
//   OWNERPULL k <k> rank <r> hops <h> bytes <> cycles <> Bx100 <> PASS|FAIL
//   Build with -DOWNER_ONLY to run only the owner-side test, -DPULL_ONLY for local + pull by hops.
//   FANIN <k> <rank> <bytes> cycles <> Bx100 <> PASS|FAIL             k chips pull from rank 0 at once
//   -DLINK_ONLY (LBA Phase 1): only tests 7-8:
//   RTT idle|load <peer> hops <h> n <> min <> mean <>     flag ping-pong rank 0 <-> peer, cycles
//   RREAD <peer> hops <h> n <> min <> mean <> PASS|FAIL   remote 8-B load from rank 0
//   RTT load stream <peer> chunks <> Bx100 <>              the peer's background pull during "load"
//   RELAY <dst> via <relay> hops <a>+<b> chunk <C> bytes <> cycles <> Bx100 <> PASS|FAIL
//   RELAYREF <dst> hops <h> chunk <C> bytes <> cycles <> Bx100 <> PASS|FAIL  direct, same chunks
//   -DCYCLE_ONLY: CYCLE d <d> dir plus|minus from <chip> cycles <> Bx100 <> PASS|FAIL (all ranks at once)
//   TIMEOUT <test> <src> <bytes>
//   PULL done fails <n> timeouts <n>
#include <stdint.h>
#include <stdio.h>
#include "d2d.h"

#ifndef REPS
#define REPS 4                     // repetitions per size (min and mean reported)
#endif
#ifndef TIMEOUT_CYC
#define TIMEOUT_CYC 200000000UL    // per copy: 1 MiB at 0.01 B/cycle is 100M cycles
#endif

// Local memory map (same on every chip; MAP=n8: spad 0x4000_0000, 16 MiB)
#define BAR         0x8A000000UL                  // barrier slots, 64 B per rank
#define SRC_D       0x8C000000UL                  // 1 MiB pattern, cached DRAM
#define SRC_U       0x8D000000UL                  // 1 MiB pattern, written only via the bypass alias
#define UNC_OFF     0x200000000UL                 // L2-bypass alias of DRAM (iris_map.h)
#define STREAM_SRC  0x90000000UL                  // owner's background HBM stream, read via the bypass alias
#define SRC_S       (IRIS_SPAD_BASE + 0x100000UL) // 1 MiB pattern, scratchpad
#define DST_S       (IRIS_SPAD_BASE + 0x400000UL) // landing area, scratchpad (1 MiB)
#define STREAM_DST  (IRIS_SPAD_BASE + 0x800000UL) // background stream landing (256 KiB)
#define TCM_DST     0x70018000UL                  // 32 KiB free in hart 0's TCM
#define PAT_BYTES   (1u << 20)
#define STREAM_CHUNK (64u * 1024u)

static int fails, timeouts, dead;
static inline uint64_t hartid(void) { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }

// ---------------------------------------------------------------- hart 1 (copy engine)
static void mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    D2D_FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    D2D_FENCE();
}

// Line 0 is written only by hart 0, line 1 only by hart 1 (the g9 rule: no line written by
// both harts; memory iris-g9-staging-stall).
typedef struct {
    volatile uint64_t req, dst, src, n;
    volatile uint64_t stream;      // 1: copy ssrc -> STREAM_DST in a loop between requests
    volatile uint64_t quit;
    volatile uint64_t ssrc;        // stream source (0: UNC_OFF + STREAM_SRC, the owner's own HBM)
    volatile uint64_t schunk;      // stream chunk bytes (0: STREAM_CHUNK)
    volatile uint64_t done, cyc;
    volatile uint64_t state;       // hart 1: 1 idle loop, 2 in a requested copy, 3 in a stream copy
    volatile uint64_t sbytes;      // stream bytes copied (whole chunks)
    volatile uint64_t scyc;        // cycles spent inside stream copies
    volatile uint64_t chunks;
    uint64_t pad[2];
} mailbox_t;
_Static_assert(sizeof(mailbox_t) == 128, "mailbox spans exactly two 64-B lines");
_Static_assert(__builtin_offsetof(mailbox_t, done) == 64, "hart-1 fields start line 1");
// In .bss, not at a fixed DRAM address: libgloss zeroes .bss before it releases hart 1, so
// hart 1 never sees a request left in DRAM by an earlier run (F2 DRAM is not cleared).
static mailbox_t mb __attribute__((aligned(64)));
#define MB (&mb)

static void hart1(void) {
    uint64_t seen = 0;
    MB->state = 1;
    for (;;) {
        if (MB->quit) break;
        uint64_t r = MB->req;
        if (r != seen) {
            D2D_FENCE();
            uint64_t t0 = d2d_rdcycle();
            MB->state = 2;
            mempress_copy(MB->dst, MB->src, MB->n);
            MB->cyc = d2d_rdcycle() - t0;
            MB->state = 1;
            seen = r;
            D2D_FENCE();
            MB->done = r;
            D2D_FENCE();
        } else if (MB->stream) {
            MB->state = 3;
            uint64_t t0 = d2d_rdcycle();
            uint64_t sc = MB->schunk ? MB->schunk : STREAM_CHUNK;
            mempress_copy(STREAM_DST, MB->ssrc ? MB->ssrc : UNC_OFF + STREAM_SRC, sc);
            uint64_t dt = d2d_rdcycle() - t0;
            MB->state = 1;
            MB->scyc += dt;
            MB->sbytes += sc;
            D2D_FENCE();
            MB->chunks++;              // last: hart 0 rereads chunks to get a consistent snapshot
        }
    }
    for (;;) __asm__ volatile("wfi");
}

void __main(void) {
    if (hartid() == 1) hart1();
    for (;;) __asm__ volatile("wfi");
}

// One copy on hart 1; returns its cycles, or 0 on timeout (and stops later copies).
static uint64_t copy(uintptr_t dst, uintptr_t src, size_t n) {
    if (dead) return 0;
    MB->dst = dst; MB->src = src; MB->n = n;
    D2D_FENCE();
    uint64_t r = MB->req + 1;
    MB->req = r;
    D2D_FENCE();
    uint64_t t0 = d2d_rdcycle();
    while (MB->done != r)
        if (d2d_rdcycle() - t0 > TIMEOUT_CYC) { dead = 1; timeouts++; return 0; }
    D2D_FENCE();
    return MB->cyc;
}

// d2d_hello with a stall report: same protocol, but every HELLO_REPORT cycles it prints
// its slots and hart 1's state, so a hang shows where it is.
#define HELLO_REPORT 100000000UL
static void hello(uintptr_t slots) {
    volatile uint64_t *my = (volatile uint64_t *)slots;
    for (int p = 0; p < NCHIP; p++) my[8 * p] = 0;
    D2D_FENCE();
    uint64_t t0 = d2d_rdcycle(), next = HELLO_REPORT;
    for (int phase = 1; phase <= 2; phase++) {
        for (;;) {
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK) d2d_w64(d2d_rem(p, slots + 64 * (uintptr_t)D2D_RANK), (uint64_t)phase);
            D2D_FENCE();
            if (phase == 2) break;
            int all = 1;
            for (int p = 0; p < NCHIP; p++)
                if (p != D2D_RANK && my[8 * p] < 1) all = 0;
            if (all) break;
            for (volatile int i = 0; i < 2000; i++) ;
            if (d2d_rdcycle() - t0 > next) {
                next += HELLO_REPORT;
                printf("HELLO stall phase 1 slots");
                for (int p = 0; p < NCHIP; p++) printf(" %lu", (unsigned long)my[8 * p]);
                printf(" h1 %lu\n", (unsigned long)MB->state);
            }
        }
    }
    for (int p = 0; p < NCHIP; p++)
        if (p != D2D_RANK)
            while (my[8 * p] < 2)
                if (d2d_rdcycle() - t0 > next) {
                    next += HELLO_REPORT;
                    printf("HELLO stall phase 2 slots");
                    for (int q = 0; q < NCHIP; q++) printf(" %lu", (unsigned long)my[8 * q]);
                    printf(" h1 %lu\n", (unsigned long)MB->state);
                }
    D2D_FENCE();
    printf("STAGE hello %lu\n", (unsigned long)(d2d_rdcycle() - t0));
}

// ---------------------------------------------------------------- barriers, patterns
static uint64_t bar_epoch = 2;          // d2d_hello leaves the slots at 2
static void barrier(void) { d2d_barrier(BAR, &bar_epoch); }

static inline uint64_t pat(uint64_t seed, uint64_t w) { return (w * 0x9E3779B97F4A7C15ULL) ^ (seed << 56) ^ seed; }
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
static void clear(uintptr_t a, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)a;
    for (size_t w = 0; w < n / 8; w++) p[w] = 0;
}
// Seeds: the pattern in a chip's SRC_D / SRC_U / SRC_S depends on the chip and the kind,
// so a copy from the wrong chip or region fails the check.
static uint64_t seed_of(int chip, int kind) { return (uint64_t)chip * 16 + (uint64_t)kind + 1; }
enum { K_DRAM, K_UNC, K_SPAD, K_N };
static const char *const kname[K_N] = { "dram", "unc", "spad" };
static uintptr_t src_local(int k) { return k == K_DRAM ? SRC_D : k == K_UNC ? UNC_OFF + SRC_U : SRC_S; }

static void pr_rate(uint64_t bytes, uint64_t cyc) {
    unsigned long bx100 = cyc ? (unsigned long)(bytes * 100 / cyc) : 0;
    printf(" Bx100 %lu", bx100);
}

// Timed copy of `n` bytes from `src` to `dst`, REPS times; prints min/mean and checks.
static void timed(const char *tag, const char *desc, uintptr_t dst, uintptr_t src, size_t n, uint64_t seed) {
    uint64_t mn = ~0ULL, sum = 0;
    int bad = 0;
    for (int r = 0; r < REPS; r++) {
        clear(dst, n);
        D2D_FENCE();
        uint64_t c = copy(dst, src, n);
        if (!c) { printf("TIMEOUT %s %s %lu\n", tag, desc, (unsigned long)n); return; }
        if (c < mn) mn = c;
        sum += c;
        bad += check(dst, seed, n);
    }
    printf("%s %s %lu min %lu mean %lu", tag, desc, (unsigned long)n, (unsigned long)mn, (unsigned long)(sum / REPS));
    pr_rate(n, mn);
    printf(" %s\n", bad ? "FAIL" : "PASS");
    if (bad) fails++;
}

#ifdef SIZES_EXT   // LBA Phase 1 G-b: 32 KiB is one KV block (include/attn_gqa.h)
static const size_t sizes[] = { 4096, 16384, 32768, 65536, 262144, 1u << 20 };
#else
static const size_t sizes[] = { 4096, 65536, 1u << 20 };
#endif
#define NSIZES (sizeof sizes / sizeof sizes[0])

// ---------------------------------------------------------------- 1. local reference
static void test_local(void) {
    if (D2D_RANK == 0)
        for (int k = 0; k < K_N; k++)
            for (unsigned s = 0; s < NSIZES; s++) {
                char d[32]; snprintf(d, sizeof d, "%s spad", kname[k]);
                timed("LOCAL", d, DST_S, src_local(k), sizes[s], seed_of(CHIP_ID, k));
            }
    barrier();
}

// ---------------------------------------------------------------- 2. remote pull, by hops
static const int owners[] = { 1, 2, 3, 4 };  // ranks at 1-4 hops on the 8-ring
static void test_pull(void) {
    if (D2D_RANK == 0)
        for (unsigned o = 0; o < sizeof owners / sizeof owners[0]; o++) {
            int r = owners[o];
            if (r >= NCHIP) continue;
            for (int k = 0; k < K_N; k++)
                for (unsigned s = 0; s < NSIZES; s++) {
                    char d[48]; snprintf(d, sizeof d, "%s spad %d %d", kname[k], r + 1, d2d_hops(0, r));
                    timed("PULL", d, DST_S, d2d_rem(r, src_local(k)), sizes[s], seed_of(r + 1, k));
                }
            // TCM landing (32 KiB fits), the place a stealing kernel would read from
            char d[48]; snprintf(d, sizeof d, "dram tcm %d %d", r + 1, d2d_hops(0, r));
            timed("PULL", d, TCM_DST, d2d_rem(r, SRC_D), 32768, seed_of(r + 1, K_DRAM));
        }
    barrier();
}

// ---------------------------------------------------------------- 3. vector pull on hart 0
static void test_vpull(void) {
    if (D2D_RANK == 0 && !dead) {
        int r = 1;
        size_t n = 65536;
        clear(DST_S, n);
        D2D_FENCE();
        uint64_t t0 = d2d_rdcycle();
        d2d_vcopy(DST_S, d2d_rem(r, SRC_D), n);
        D2D_FENCE();
        uint64_t c = d2d_rdcycle() - t0;
        int bad = check(DST_S, seed_of(r + 1, K_DRAM), n);
        printf("VPULL dram %d %d %lu cycles %lu", r + 1, d2d_hops(0, r), (unsigned long)n, (unsigned long)c);
        pr_rate(n, c);
        printf(" %s\n", bad ? "FAIL" : "PASS");
        if (bad) fails++;
    }
    barrier();
}

// ---------------------------------------------------------------- 4. owner's HBM busy
// Rank 1 streams its own HBM (dram -> spad, the weight-stream pattern) while rank 0
// pulls 1 MiB from rank 1's DRAM. Same pull with the owner idle for reference.
static void test_busy(void) {
    const size_t n = 1u << 20;
    uint64_t idle = 0, busy = 0;
    if (D2D_RANK == 0) idle = copy(DST_S, d2d_rem(1, SRC_D), n);
    barrier();
    if (D2D_RANK == 1) { MB->stream = 1; D2D_FENCE(); }
    barrier();
    if (D2D_RANK == 0) {
        for (volatile int i = 0; i < 20000; i++) ;   // let the stream get going
        clear(DST_S, n);
        D2D_FENCE();
        busy = copy(DST_S, d2d_rem(1, SRC_D), n);
        int bad = busy ? check(DST_S, seed_of(2, K_DRAM), n) : 0;
        if (idle && busy)
            printf("BUSY 2 %lu idle %lu busy %lu slowdown_x100 %lu %s\n", (unsigned long)n, (unsigned long)idle,
                   (unsigned long)busy, (unsigned long)(busy * 100 / idle), bad ? "FAIL" : "PASS");
        else
            printf("TIMEOUT BUSY dram %lu\n", (unsigned long)n);
        if (bad) fails++;
    }
    barrier();
    if (D2D_RANK == 1) { MB->stream = 0; D2D_FENCE(); printf("BUSY stream chunks %lu\n", (unsigned long)MB->chunks); }
    barrier();
}

// ---------------------------------------------------------------- 6. owner-side cost
// Rank 0 (the owner) streams its own HBM through the bypass alias on its copy engine (the
// weight-stream pattern) for the whole test. In each window, k in {0,1,2,4} peers each pull
// OWN_PULLS x 1 MiB from the owner's HBM (bypass alias, so neither side hits L2). The owner
// reports its stream rate in the window (bytes / cycles inside stream copies, and bytes /
// wall cycles); each puller reports its own rate. k = 0 is the reference (window = fixed wait).
#ifndef OWN_PULLS
#define OWN_PULLS 2
#endif
#define OWN_IDLE_WINDOW 1000000UL
static const int own_pullers[4] = { 1, 7, 2, 6 };   // ranks: 1 hop each way, then 2 hops each way
static int own_is_puller(int k) {
    for (int i = 0; i < k; i++) if (own_pullers[i] == D2D_RANK) return 1;
    return 0;
}
static void stream_snap(uint64_t *bytes, uint64_t *cyc) {
    for (;;) {
        uint64_t c0 = MB->chunks;
        D2D_FENCE();
        uint64_t b = MB->sbytes, y = MB->scyc;
        D2D_FENCE();
        if (MB->chunks == c0) { *bytes = b; *cyc = y; return; }
    }
}
static void test_owner(void) {
    static const int ks[] = { 0, 1, 2, 4, 0 };      // k = 0 again at the end: drift check
    const size_t n = 1u << 20;
    if (D2D_RANK == 0) {
        MB->stream = 1; D2D_FENCE();
        uint64_t t0 = d2d_rdcycle();
        while (MB->chunks < 4 && d2d_rdcycle() - t0 < TIMEOUT_CYC) ;   // stream running
    }
    barrier();
    for (unsigned w = 0; w < sizeof ks / sizeof ks[0]; w++) {
        int k = ks[w];
        uint64_t b0 = 0, y0 = 0, t0 = 0;
        barrier();                                   // window start
        if (D2D_RANK == 0) { stream_snap(&b0, &y0); t0 = d2d_rdcycle(); }
        if (D2D_RANK == 0 && k == 0)
            while (d2d_rdcycle() - t0 < OWN_IDLE_WINDOW) ;
        uint64_t sum = 0;
        if (own_is_puller(k)) {                      // back-to-back pulls; checked after the window
            for (int i = 0; i < OWN_PULLS; i++) {
                uint64_t c = copy(DST_S, d2d_rem(0, UNC_OFF + SRC_U), n);
                if (!c) { printf("TIMEOUT OWNERPULL k %d\n", k); sum = 0; break; }
                sum += c;
            }
        }
        barrier();                                   // window end
        if (sum) {
            int bad = check(DST_S, seed_of(1, K_UNC), n);
            printf("OWNERPULL k %d rank %d hops %d bytes %lu cycles %lu", k, D2D_RANK, d2d_hops(D2D_RANK, 0),
                   (unsigned long)(n * OWN_PULLS), (unsigned long)sum);
            pr_rate(n * OWN_PULLS, sum);
            printf(" %s\n", bad ? "FAIL" : "PASS");
            if (bad) fails++;
        }
        if (D2D_RANK == 0) {
            uint64_t b1, y1;
            stream_snap(&b1, &y1);
            uint64_t wall = d2d_rdcycle() - t0, db = b1 - b0, dy = y1 - y0;
            printf("OWNER k %d stream_Bx100 %lu wall_Bx100 %lu bytes %lu window %lu\n", k,
                   (unsigned long)(dy ? db * 100 / dy : 0), (unsigned long)(wall ? db * 100 / wall : 0),
                   (unsigned long)db, (unsigned long)wall);
        }
    }
    if (D2D_RANK == 0) { MB->stream = 0; D2D_FENCE(); }
    barrier();
}

// ---------------------------------------------------------------- 5. fan-in to one owner
// k chips (ranks 1..k) each pull 1 MiB from rank 0's DRAM at the same time.
static void test_fanin(void) {
    const size_t n = 1u << 20;
    static const int ks[] = { 1, 2, 4, 7 };
    for (unsigned i = 0; i < sizeof ks / sizeof ks[0]; i++) {
        int k = ks[i];
        if (k >= NCHIP) continue;
        int me = D2D_RANK >= 1 && D2D_RANK <= k;
        if (me) { clear(DST_S, n); D2D_FENCE(); }
        barrier();
        if (me) {
            uint64_t c = copy(DST_S, d2d_rem(0, SRC_D), n);
            if (c) {
                int bad = check(DST_S, seed_of(1, K_DRAM), n);
                printf("FANIN %d %d %lu cycles %lu", k, D2D_RANK, (unsigned long)n, (unsigned long)c);
                pr_rate(n, c);
                printf(" %s\n", bad ? "FAIL" : "PASS");
                if (bad) fails++;
            } else printf("TIMEOUT FANIN dram %lu\n", (unsigned long)n);
        }
        barrier();
    }
}

// ---------------------------------------------------------------- 7. LBA link: round trip
// (plans/LBA.md Phase 1, for P3's request/grant.) Rank 0 and rank r (1-4 hops) ping-pong
// a counter through flag slots in each other's DRAM (remote store, local poll: no remote
// AMOs, memory ucie-remote-atomics-parked). Also a remote 8-B load from rank r. "load" runs
// the ping-pong while rank r's copy engine pulls rank 0's HBM in 64 KiB chunks (helpers
// ask for work while pulling). Flags are scalar-only, one 64-B line per writer.
#define PING        0x8B000000UL                  // + 64 * sender rank
#define RWORD       0x8B001000UL                  // per-chip word for the remote-load test
#ifndef NPING
#define NPING 64
#endif
#define NWARM 4
#define POLL_TIMEOUT 50000000UL
static uint64_t ping_seq[NCHIP];                  // last value sent to / expected from each peer
static int poll_ge(uintptr_t a, uint64_t v) {
    volatile uint64_t *p = (volatile uint64_t *)a;
    uint64_t t0 = d2d_rdcycle();
    while (*p < v)
        if (d2d_rdcycle() - t0 > POLL_TIMEOUT) { timeouts++; return 0; }
    return 1;
}
static void pingpong(int r, const char *tag) {
    if (D2D_RANK == 0) {
        uint64_t mn = ~0ULL, sum = 0;
        int ok = 1;
        for (int i = 0; i < NWARM + NPING && ok; i++) {
            uint64_t v = ++ping_seq[r];
            uint64_t t0 = d2d_rdcycle();
            d2d_w64(d2d_rem(r, PING), v);         // no fence: a request needs no ordering
            ok = poll_ge(PING + 64 * (uintptr_t)r, v);
            uint64_t dt = d2d_rdcycle() - t0;
            if (i >= NWARM) { if (dt < mn) mn = dt; sum += dt; }
        }
        if (ok) printf("RTT %s %d hops %d n %d min %lu mean %lu\n", tag, r + 1, d2d_hops(0, r), NPING,
                       (unsigned long)mn, (unsigned long)(sum / NPING));
        else printf("TIMEOUT RTT %s %d\n", tag, r + 1);
    } else if (D2D_RANK == r) {
        for (int i = 0; i < NWARM + NPING; i++) {
            uint64_t v = ++ping_seq[0];
            if (!poll_ge(PING, v)) { printf("TIMEOUT RTT echo %s\n", tag); break; }
            d2d_w64(d2d_rem(0, PING + 64 * (uintptr_t)r), v);
        }
        D2D_FENCE();
    }
}
static void test_rtt(void) {
    for (int p = 0; p < NCHIP; p++) *(volatile uint64_t *)(PING + 64 * (uintptr_t)p) = 0;  // F2 DRAM isn't cleared
    *(volatile uint64_t *)RWORD = 0x5157000000000000ULL | CHIP_ID;
    D2D_FENCE();
    barrier();
    for (int r = 1; r <= 4 && r < NCHIP; r++) {
        pingpong(r, "idle");
        if (D2D_RANK == 0) {
            uint64_t mn = ~0ULL, sum = 0;
            int bad = 0;
            for (int i = 0; i < NWARM + NPING; i++) {
                uint64_t t0 = d2d_rdcycle();
                uint64_t v = *(volatile uint64_t *)d2d_rem(r, RWORD);
                uint64_t dt = d2d_rdcycle() - t0;
                bad += v != (0x5157000000000000ULL | (uint64_t)(r + 1));
                if (i >= NWARM) { if (dt < mn) mn = dt; sum += dt; }
            }
            printf("RREAD %d hops %d n %d min %lu mean %lu %s\n", r + 1, d2d_hops(0, r), NPING,
                   (unsigned long)mn, (unsigned long)(sum / NPING), bad ? "FAIL" : "PASS");
            if (bad) fails++;
        }
        barrier();
    }
    for (int r = 1; r <= 2; r++) {                  // loaded: rank r pulls rank 0's HBM meanwhile
        if (D2D_RANK == r) {
            MB->ssrc = d2d_rem(0, UNC_OFF + STREAM_SRC); MB->schunk = 65536;
            D2D_FENCE(); MB->stream = 1; D2D_FENCE();
            uint64_t t0 = d2d_rdcycle();
            while (MB->chunks < 2 && d2d_rdcycle() - t0 < TIMEOUT_CYC) ;
        }
        barrier();
        pingpong(r, "load");
        barrier();
        if (D2D_RANK == r) {
            MB->stream = 0; D2D_FENCE();
            while (MB->state == 3) ;
            printf("RTT load stream %d chunks %lu Bx100 %lu\n", r + 1, (unsigned long)MB->chunks,
                   (unsigned long)(MB->scyc ? MB->sbytes * 100 / MB->scyc : 0));
            MB->ssrc = 0; MB->schunk = 0; D2D_FENCE();
        }
        barrier();
    }
}

// ---------------------------------------------------------------- 8. LBA link: relay
// Rank R pulls 1 MiB from rank 0's HBM (bypass alias) in chunks of C into a DEPTH-slot ring
// in its scratchpad and tells rank D (RDY); D pulls each chunk from R's scratchpad and
// frees the slot (FRE). Reported at D, from a common barrier to D's last chunk. RELAYREF is
// D pulling the same chunks straight from rank 0. Flags: monotonic per run, scalar only.
#define RDY        0x8B002000UL                   // at D, written by R
#define FRE        0x8B002040UL                   // at R, written by D
#define RELAY_S    (IRIS_SPAD_BASE + 0xA00000UL)  // DEPTH x C at R
#define RDEPTH 3
static void test_relay(void) {
    static const int cfg[][2] = { { 1, 2 }, { 2, 4 } };        // (relay, destination) ranks
    static const size_t cs[] = { 32768, 65536, 262144 };
    const size_t n = 1u << 20;
    const uintptr_t src = d2d_rem(0, UNC_OFF + SRC_U);
    uint64_t base = 0;
    *(volatile uint64_t *)RDY = 0; *(volatile uint64_t *)FRE = 0;   // F2 DRAM isn't cleared
    D2D_FENCE();
    barrier();
    for (unsigned g = 0; g < 2; g++)
        for (unsigned j = 0; j < sizeof cs / sizeof cs[0]; j++) {
            int R = cfg[g][0], D = cfg[g][1];
            size_t C = cs[j], nc = n / C;
            if (D >= NCHIP || dead) continue;
            if (D2D_RANK == D) {                               // reference: direct, same chunks
                clear(DST_S, n); D2D_FENCE();
                uint64_t t0 = d2d_rdcycle();
                for (size_t c = 0; c < nc; c++) if (!copy(DST_S + c * C, src + c * C, C)) break;
                uint64_t t = d2d_rdcycle() - t0;
                int bad = check(DST_S, seed_of(1, K_UNC), n);
                printf("RELAYREF %d hops %d chunk %lu bytes %lu cycles %lu", D + 1, d2d_hops(0, D),
                       (unsigned long)C, (unsigned long)n, (unsigned long)t);
                pr_rate(n, t);
                printf(" %s\n", bad ? "FAIL" : "PASS");
                if (bad) fails++;
                clear(DST_S, n); D2D_FENCE();
            }
            barrier();
            uint64_t t0 = d2d_rdcycle();
            if (D2D_RANK == R) {
                for (size_t c = 0; c < nc; c++) {
                    if (c >= RDEPTH && !poll_ge(FRE, base + c + 1 - RDEPTH)) break;
                    if (!copy(RELAY_S + (c % RDEPTH) * C, src + c * C, C)) break;
                    d2d_w64(d2d_rem(D, RDY), base + c + 1);
                    D2D_FENCE();
                }
            } else if (D2D_RANK == D) {
                int ok = 1;
                for (size_t c = 0; c < nc && ok; c++) {
                    ok = poll_ge(RDY, base + c + 1)
                         && copy(DST_S + c * C, d2d_rem(R, RELAY_S + (c % RDEPTH) * C), C);
                    d2d_w64(d2d_rem(R, FRE), base + c + 1);
                    D2D_FENCE();
                }
                uint64_t t = d2d_rdcycle() - t0;
                int bad = check(DST_S, seed_of(1, K_UNC), n);
                if (ok) {
                    printf("RELAY %d via %d hops %d+%d chunk %lu bytes %lu cycles %lu", D + 1, R + 1,
                           d2d_hops(0, R), d2d_hops(R, D), (unsigned long)C, (unsigned long)n, (unsigned long)t);
                    pr_rate(n, t);
                    printf(" %s\n", bad ? "FAIL" : "PASS");
                    if (bad) fails++;
                } else printf("TIMEOUT RELAY %d via %d chunk %lu\n", D + 1, R + 1, (unsigned long)C);
            }
            base += nc;
            barrier();
        }
}

// ---------------------------------------------------------------- 9. LBA: concurrent ring pulls
// (LBA3 hang, 2026-11-13.) Every rank pulls 1 MiB at once from the rank d hops away (one
// direction, then the other), d = 1..4, from its HBM through the bypass alias. Safest first:
// a wedged link stops every later copy (TIMEOUT, then `dead`). CYC_DMAX caps d.
#ifndef CYC_DMAX
#define CYC_DMAX 4
#endif
static void test_cycle(void) {
    const size_t n = 1u << 20;
    for (int d = 1; d <= CYC_DMAX; d++)
        for (int dir = 0; dir < 2; dir++) {
            if (d == NCHIP / 2 && dir == 1) continue;           // the same pairs
            const int src = dir ? (D2D_RANK - d + NCHIP) % NCHIP : (D2D_RANK + d) % NCHIP;
            clear(DST_S, n); D2D_FENCE();
            barrier();
            uint64_t c = copy(DST_S, d2d_rem(src, UNC_OFF + SRC_U), n);
            if (c) {
                int bad = check(DST_S, seed_of(src + 1, K_UNC), n);
                printf("CYCLE d %d dir %s from %d cycles %lu", d, dir ? "minus" : "plus", src + 1, (unsigned long)c);
                pr_rate(n, c);
                printf(" %s\n", bad ? "FAIL" : "PASS");
                if (bad) fails++;
            } else printf("TIMEOUT CYCLE d %d dir %s from %d\n", d, dir ? "minus" : "plus", src + 1);
            barrier();
        }
}

#ifndef HELLO_DELAY
#define HELLO_DELAY 1000000UL
#endif

// Bisect probe: one remote store to each peer (into our own slot there, which only we
// write), each followed by a fence, with a print around it, so a store that never
// completes names its peer.
static void probe(const char *tag) {
    for (int p = 0; p < NCHIP; p++) {
        if (p == D2D_RANK) continue;
        printf("PROBE %s peer %d", tag, p);
        d2d_w64(d2d_rem(p, BAR + 64 * (uintptr_t)D2D_RANK), 0);
        D2D_FENCE();
        printf(" ok\n");
    }
}

int main(void) {
    printf("STAGE start h1 %lu\n", (unsigned long)MB->state);
    d2d_router_init();
    // Wait before the first remote write so every chip has programmed its router: a write
    // that reaches an unprogrammed chip wedges the link (plans/M5.md gate 7; TP_HELLO_DELAY).
    for (uint64_t t0 = d2d_rdcycle(); d2d_rdcycle() - t0 < HELLO_DELAY; ) ;
    printf("PULL chip %d N %d timeout %lu h1 %lu\n", CHIP_ID, NCHIP, (unsigned long)TIMEOUT_CYC,
           (unsigned long)MB->state);
    probe("pre");
    hello(BAR);
    // Patterns after the handshake (bisect): cached DRAM, bypass alias only, scratchpad, stream source.
    fill(SRC_D, seed_of(CHIP_ID, K_DRAM), PAT_BYTES);           D2D_FENCE(); printf("STAGE fill dram\n");
    fill(UNC_OFF + SRC_U, seed_of(CHIP_ID, K_UNC), PAT_BYTES);  D2D_FENCE(); printf("STAGE fill unc\n");
    fill(SRC_S, seed_of(CHIP_ID, K_SPAD), PAT_BYTES);           D2D_FENCE(); printf("STAGE fill spad\n");
    // After the fills: write own slot back to 2 (hello's final value) so barrier() epochs still work.
    for (int p = 0; p < NCHIP; p++) {
        if (p == D2D_RANK) continue;
        printf("PROBE post peer %d", p);
        d2d_w64(d2d_rem(p, BAR + 64 * (uintptr_t)D2D_RANK), 2);
        D2D_FENCE();
        printf(" ok\n");
    }
    barrier();
    printf("STAGE barrier\n");
#ifdef CYCLE_ONLY
    test_cycle();  printf("STAGE cycle\n");
#elif defined(LINK_ONLY)
    test_rtt();    printf("STAGE rtt\n");
    test_relay();  printf("STAGE relay\n");
#else
#ifndef OWNER_ONLY
    test_local();  printf("STAGE local\n");
    test_pull();   printf("STAGE pull\n");
#endif
#if !defined(OWNER_ONLY) && !defined(PULL_ONLY)
    test_busy();   printf("STAGE busy\n");
#endif
#ifndef PULL_ONLY
    test_owner();  printf("STAGE owner\n");
#endif
#if !defined(OWNER_ONLY) && !defined(PULL_ONLY)
    test_fanin();  printf("STAGE fanin\n");
    test_vpull();
#endif                       // last: a hart-0 vector load that never returns would hang
#endif                       // LINK_ONLY
    MB->quit = 1;
    printf("PULL done fails %d timeouts %d\n", fails, timeouts);
    D2D_FENCE();
    barrier();
    return fails != 0 || timeouts != 0;
}
