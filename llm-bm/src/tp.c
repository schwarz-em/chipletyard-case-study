// Tensor-parallel collectives (plans/M5.md T2-T4). See include/tp.h.
//
// Each rank owns an RX area of TP_RX_BYTES (layout below). Peers write into it;
// the owner only reads it (and clears its flags at startup).
//   [0, TP_DATA_BYTES)     all-reduce data: set s (0/1), slot j: (s * (N-1) + j) * slot_bytes
//   TP_FLAGS_OFF + ...     flag lines (64 B): kind k, set s, slot j
//   TP_BAR_OFF + 64 * r    barrier / handshake slot written by rank r
//   TP_TOP1_OFF + ...      top-1 payload lines: set s, slot j (8 B per sequence)
// slot j of a sender = (sender - receiver - 1) mod N, so N - 1 slots per set.
// All vector work here is inline asm (include/d2d.h), per the M3 rule; keep GCC from
// adding its own (it vectorizes loops and expands memcpy with vle8/vse8).
#pragma GCC optimize("no-tree-vectorize")
#include <string.h>
#include "tp.h"
#include "kernels.h"
#include "platform.h"

#define NMAX 4
#define TP_RX_BYTES   (32u * 1024u)
#define TP_DATA_BYTES (28u * 1024u)
#define TP_FLAGS_OFF  TP_DATA_BYTES                    // 3 kinds x 2 sets x 3 slots x 64 = 1152 B
#define TP_BAR_OFF    (TP_DATA_BYTES + 1536u)          // NMAX x 64 = 256 B
#define TP_TOP1_OFF   (TP_DATA_BYTES + 2048u)          // 2 sets x 3 slots x 256 B = 1536 B
#define TP_TOP1_LINE  256u                             // up to 32 sequences x 8 B
enum { FK_AR, FK_TOP1, FK_GATHER, FK_N };

CollStat tp_coll[TC_N];
const char *const tp_coll_names[TC_N] = { "ar_att", "ar_ffn", "top1", "gather" };
int tp_n = 1, tp_rank = 0;

static size_t slot_bytes;
static uint64_t seq[FK_N], bar_epoch;

// ------------------------------------------------------------------ backends
#if defined(LLM_BARE)
#ifdef TP_D2D
#include "d2d.h"
#ifndef TP_RX
#define TP_RX 0x70018000UL            // hart 0's TCM above the 2 x 48 KiB staging slots
#endif
#ifndef TP_GATHER
#define TP_GATHER 0x90000000UL        // rank 0's DRAM, +256 MiB (main checks the arena)
#endif
static uintptr_t rx_of(int r) { return r == tp_rank ? TP_RX : d2d_rem(r, TP_RX); }
static uintptr_t gather_of(void) { return tp_rank == 0 ? TP_GATHER : d2d_rem(0, TP_GATHER); }
static void put(uintptr_t dst, const void *src, size_t n) { d2d_vcopy(dst, (uintptr_t)src, n); }
static void fence(void) { D2D_FENCE(); }
static void wflag(uintptr_t a, uint64_t v) { *(volatile uint64_t *)a = v; }
static uint64_t rflag(uintptr_t a) { return *(volatile uint64_t *)a; }
// Startup (see tp_early_init): chips finish loading at slightly different target
// cycles. Shards are padded to one size (Makefile tpblobs) so loads end together,
// and hello() waits TP_HELLO_DELAY cycles after router init before its first remote
// write, so a peer up to that much later still has its router set when it arrives.
#ifndef TP_HELLO_DELAY
#define TP_HELLO_DELAY 1000000UL
#endif
static uint64_t t_router;
static int router_done;
static uint64_t now(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
void tp_early_init(void) {
#ifdef TP_SKEW_CYCLES       // test only: chip 2 programs its router this much later
    if (CHIP_ID == 2) { uint64_t t = now(); while (now() - t < TP_SKEW_CYCLES) ; }
#endif
    d2d_router_init();
    t_router = now();
    router_done = 1;
}
static void hello_delay(void) { while (now() - t_router < TP_HELLO_DELAY) ; }
static int backend_init(int n, int rank, const char *shm) {
    (void)shm;
    if (n != NCHIP || rank != CHIP_ID - 1) {
        plat_printf("tp: built for chip %d of %d, asked for rank %d of %d\n", CHIP_ID, NCHIP, rank, n);
        return 1;
    }
    if (!router_done) tp_early_init();
    return 0;
}
static void sum_into(float *x, const float *const *p, int nr, size_t count) { d2d_vsum_into(x, p, nr, count); }
uintptr_t tp_gather_addr(void) { return TP_GATHER; }
#else
void tp_early_init(void) {}
static void hello_delay(void) {}
static uintptr_t rx_of(int r) { (void)r; return 0; }
static uintptr_t gather_of(void) { return 0; }
static void put(uintptr_t d, const void *s, size_t n) { (void)d; (void)s; (void)n; }
static void fence(void) {}
static void wflag(uintptr_t a, uint64_t v) { (void)a; (void)v; }
static uint64_t rflag(uintptr_t a) { (void)a; return 0; }
static int backend_init(int n, int rank, const char *shm) {
    (void)rank; (void)shm;
    if (n > 1) { plat_printf("tp: this bare build has no D2D backend (build with TP_D2D)\n"); return 1; }
    return 0;
}
static void sum_into(float *x, const float *const *p, int nr, size_t count) { (void)x; (void)p; (void)nr; (void)count; }
uintptr_t tp_gather_addr(void) { return 0; }
#endif
#else   // hosted: processes sharing a file mapping
void tp_early_init(void) {}
static void hello_delay(void) {}
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#define TP_SHM_GATHER (8u << 20)
static uint8_t *shm;
static uintptr_t rx_of(int r) { return (uintptr_t)(shm + (size_t)r * TP_RX_BYTES); }
static uintptr_t gather_of(void) { return (uintptr_t)(shm + NMAX * TP_RX_BYTES); }
static void put(uintptr_t dst, const void *src, size_t n) { memcpy((void *)dst, src, n); }
static void fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static void wflag(uintptr_t a, uint64_t v) { __atomic_store_n((uint64_t *)a, v, __ATOMIC_RELEASE); }
static uint64_t rflag(uintptr_t a) { return __atomic_load_n((uint64_t *)a, __ATOMIC_ACQUIRE); }
static int backend_init(int n, int rank, const char *path) {
    (void)rank;
    if (n == 1) return 0;
    if (!path) { plat_printf("tp: -T needs -M <shared file>\n"); return 1; }
    size_t bytes = NMAX * TP_RX_BYTES + TP_SHM_GATHER;
    int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)bytes) != 0) { plat_printf("tp: cannot open %s\n", path); return 1; }
    shm = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (shm == MAP_FAILED) { plat_printf("tp: mmap %s failed\n", path); return 1; }
    return 0;
}
static void sum_into(float *x, const float *const *p, int nr, size_t count) {
    for (size_t i = 0; i < count; i++) {
        float s = p[0][i];
        for (int r = 1; r < nr; r++) s += p[r][i];
        x[i] = x[i] + s;
    }
}
uintptr_t tp_gather_addr(void) { return gather_of(); }
#endif

// ------------------------------------------------------------------ layout
static int slot_of(int sender, int receiver) { return (sender - receiver - 1 + 2 * tp_n) % tp_n; }
static uintptr_t data_off(int set, int j) { return ((uintptr_t)set * (uintptr_t)(tp_n - 1) + (uintptr_t)j) * slot_bytes; }
static uintptr_t flag_off(int kind, int set, int j) { return TP_FLAGS_OFF + (((uintptr_t)kind * 2 + (uintptr_t)set) * (NMAX - 1) + (uintptr_t)j) * 64; }
static uintptr_t top1_off(int set, int j) { return TP_TOP1_OFF + ((uintptr_t)set * (NMAX - 1) + (uintptr_t)j) * TP_TOP1_LINE; }
static uintptr_t bar_off(int r) { return TP_BAR_OFF + 64 * (uintptr_t)r; }

// Send `v` to every peer's flag line (kind, set, my slot there).
static void post(int kind, int set, uint64_t v) {
    fence();
    for (int p = 0; p < tp_n; p++)
        if (p != tp_rank) wflag(rx_of(p) + flag_off(kind, set, slot_of(tp_rank, p)), v);
    fence();
}
static void wait_all(int kind, int set, uint64_t v) {
    for (int p = 0; p < tp_n; p++)
        if (p != tp_rank) while (rflag(rx_of(tp_rank) + flag_off(kind, set, slot_of(p, tp_rank))) != v) ;
    fence();
}

// ------------------------------------------------------------------ handshake, barrier
// Resend-safe startup (see d2d_hello): peers may start at different times, and our
// RX area may hold stale flags from an earlier run.
static void hello(void) {
    uintptr_t me = rx_of(tp_rank);
    for (uintptr_t o = TP_FLAGS_OFF; o < TP_RX_BYTES; o += 8) wflag(me + o, 0);
    fence();
    hello_delay();
    for (;;) {
        for (int p = 0; p < tp_n; p++) if (p != tp_rank) wflag(rx_of(p) + bar_off(tp_rank), 1);
        fence();
        int all = 1;
        for (int p = 0; p < tp_n; p++) if (p != tp_rank && rflag(me + bar_off(p)) < 1) all = 0;
        if (all) break;
        for (volatile int i = 0; i < 2000; i++) ;
    }
    for (int p = 0; p < tp_n; p++) if (p != tp_rank) wflag(rx_of(p) + bar_off(tp_rank), 2);
    fence();
    for (int p = 0; p < tp_n; p++) if (p != tp_rank) while (rflag(me + bar_off(p)) < 2) ;
    fence();
    bar_epoch = 2;
}

void tp_barrier(void) {
    if (tp_n == 1) return;
    uint64_t e = ++bar_epoch;
    fence();
    for (int p = 0; p < tp_n; p++) if (p != tp_rank) wflag(rx_of(p) + bar_off(tp_rank), e);
    fence();
    for (int p = 0; p < tp_n; p++) if (p != tp_rank) while (rflag(rx_of(tp_rank) + bar_off(p)) < e) ;
    fence();
}

int tp_init(int n, int rank, size_t slot_floats, int max_b, const char *shm_path) {
    tp_n = n; tp_rank = rank;
    tp_reset_stats();
    if (n == 1) return 0;
    if (n < 2 || n > NMAX - 1 + 1 || rank < 0 || rank >= n) { plat_printf("tp: bad N=%d rank=%d\n", n, rank); return 1; }
    slot_bytes = (slot_floats * sizeof(float) + 63) & ~(size_t)63;
    if (2 * (size_t)(n - 1) * slot_bytes > TP_DATA_BYTES) {
        plat_printf("tp: all-reduce payload %lu B too large for the RX area\n", (unsigned long)slot_bytes);
        return 1;
    }
    if ((size_t)max_b * 8 > TP_TOP1_LINE) { plat_printf("tp: B=%d too large for the top-1 exchange\n", max_b); return 1; }
    if (backend_init(n, rank, shm_path)) return 1;
    for (int k = 0; k < FK_N; k++) ((volatile uint64_t *)seq)[k] = 0;
    hello();
    return 0;
}

void tp_reset_stats(void) {
    volatile uint64_t *p = (volatile uint64_t *)tp_coll;
    for (size_t i = 0; i < sizeof tp_coll / (sizeof(uint64_t)); i++) p[i] = 0;
}

// ------------------------------------------------------------------ collectives
void tp_allreduce_add(int which, float *x, const float *part, size_t count) {
    CollStat *st = &tp_coll[which];
    uint64_t t0 = plat_cycles();
    uint64_t q = ++seq[FK_AR];
    int set = (int)(q & 1);
    size_t bytes = count * sizeof(float);
    for (int p = 0; p < tp_n; p++)
        if (p != tp_rank) put(rx_of(p) + data_off(set, slot_of(tp_rank, p)), part, bytes);
    post(FK_AR, set, q);
    uint64_t t1 = plat_cycles();
    wait_all(FK_AR, set, q);
    uint64_t t2 = plat_cycles();
    const float *ps[NMAX];
    for (int r = 0; r < tp_n; r++)
        ps[r] = r == tp_rank ? part : (const float *)(rx_of(tp_rank) + data_off(set, slot_of(r, tp_rank)));
    sum_into(x, ps, tp_n, count);
    uint64_t t3 = plat_cycles();
    st->push += t1 - t0; st->wait += t2 - t1; st->red += t3 - t2; st->n++;
}

typedef struct { float v; int32_t i; } Top1;

void tp_argmax(const float *logits, int ld, int vl, int voff, int B, int *next) {
    CollStat *st = &tp_coll[TC_TOP1];
    uint64_t t0 = plat_cycles();
    Top1 mine[32];
    for (int b = 0; b < B; b++) {
        const float *l = logits + (long)b * ld;
        int t = k_argmax(l, vl);                // first maximum (vector kernel)
        mine[b].v = l[t]; mine[b].i = t + voff;
    }
    uint64_t q = ++seq[FK_TOP1];
    int set = (int)(q & 1);
    // 8 B per sequence: scalar stores (B is small)
    for (int p = 0; p < tp_n; p++) {
        if (p == tp_rank) continue;
        uintptr_t d = rx_of(p) + top1_off(set, slot_of(tp_rank, p));
        for (int b = 0; b < B; b++) { uint64_t w; memcpy(&w, &mine[b], 8); wflag(d + 8 * (uintptr_t)b, w); }
    }
    post(FK_TOP1, set, q);
    uint64_t t1 = plat_cycles();
    wait_all(FK_TOP1, set, q);
    uint64_t t2 = plat_cycles();
    for (int b = 0; b < B; b++) {
        Top1 best = { 0, -1 };
        for (int r = 0; r < tp_n; r++) {      // rank order = row order: first maximum wins
            Top1 c;
            if (r == tp_rank) c = mine[b];
            else { uint64_t w = rflag(rx_of(tp_rank) + top1_off(set, slot_of(r, tp_rank)) + 8 * (uintptr_t)b); memcpy(&c, &w, 8); }
            if (best.i < 0 || c.v > best.v) best = c;
        }
        next[b] = best.i;
    }
    uint64_t t3 = plat_cycles();
    st->push += t1 - t0; st->wait += t2 - t1; st->red += t3 - t2; st->n++;
}

float *tp_gather(const float *logits, int ld, int vl, int voff, int V, int B) {
    CollStat *st = &tp_coll[TC_GATHER];
    uint64_t t0 = plat_cycles();
    uint64_t q = ++seq[FK_GATHER];
    int set = (int)(q & 1);
    uintptr_t g = gather_of();
    if (tp_rank == 0) {
        float *full = (float *)g;
        for (int b = 0; b < B; b++) put((uintptr_t)(full + (long)b * V + voff), logits + (long)b * ld, (size_t)vl * sizeof(float));
    } else {
        for (int b = 0; b < B; b++)
            put(g + ((uintptr_t)b * V + (uintptr_t)voff) * sizeof(float), logits + (long)b * ld, (size_t)vl * sizeof(float));
        fence();
        wflag(rx_of(0) + flag_off(FK_GATHER, set, slot_of(tp_rank, 0)), q);
        fence();
    }
    uint64_t t1 = plat_cycles();
    if (tp_rank == 0) wait_all(FK_GATHER, set, q);
    uint64_t t2 = plat_cycles();
    st->push += t1 - t0; st->wait += t2 - t1; st->n++;
    return tp_rank == 0 ? (float *)g : NULL;
}
