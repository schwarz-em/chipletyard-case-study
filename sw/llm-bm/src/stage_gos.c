// GPT-OSS staging with a dynamic schedule. See include/stage_gos.h.
//
// Hart 1 (Rocket, no vector unit) runs __main here: nothing may be
// auto-vectorized, so this file is plain scalar C.
#pragma GCC optimize ("no-tree-vectorize")
#include <string.h>
#include "stage_gos.h"
#include "stage.h"
#include "phase.h"
#include "platform.h"
#include "bc.h"

#ifdef GOS_BC
volatile uint64_t gos_bc[8];

// Hang hunt: when the hart-1 watchdog fires it also raises a machine software
// interrupt on hart 0 (CLINT msip[0]). Hart 0's handler prints its mepc and ra,
// so a software spin shows its PC; no H0IPI line means hart 0 takes no
// interrupt at all (a wedged core or a never-retiring instruction).
#define CLINT_MSIP0 ((volatile uint32_t *)0x2000000UL)
static volatile uint64_t ipi_n;
#ifdef GOS_LINEWATCH
__attribute__((section(".lwtext")))     // frees .text room for the lw_check call (layout pinning)
#endif
void gos_ipi_handler(uint64_t *frame) {
    uint64_t epc, cause;
    __asm__ volatile("csrr %0, mepc" : "=r"(epc));
    __asm__ volatile("csrr %0, mcause" : "=r"(cause));
    *CLINT_MSIP0 = 0;
    ipi_n++;
    plat_printf("H0IPI %lu mepc %lx ra %lx mcause %lx pos %lu bh %lx stage %lu\n", (unsigned long)ipi_n,
                (unsigned long)epc, (unsigned long)frame[0], (unsigned long)cause,
                (unsigned long)gos_bc[0], (unsigned long)gos_bc[2], (unsigned long)gos_bc[3]);
    if (!(cause >> 63)) for (;;) ;      // an exception, not the IPI: stop here (printed)
}
__asm__(
    ".text\n.align 4\n.globl gos_trap\ngos_trap:\n"
    "addi sp, sp, -320\n"
    "sd ra, 0(sp)\n sd t0, 8(sp)\n sd t1, 16(sp)\n sd t2, 24(sp)\n sd a0, 32(sp)\n sd a1, 40(sp)\n"
    "sd a2, 48(sp)\n sd a3, 56(sp)\n sd a4, 64(sp)\n sd a5, 72(sp)\n sd a6, 80(sp)\n sd a7, 88(sp)\n"
    "sd t3, 96(sp)\n sd t4, 104(sp)\n sd t5, 112(sp)\n sd t6, 120(sp)\n"
    "fsd ft0, 128(sp)\n fsd ft1, 136(sp)\n fsd ft2, 144(sp)\n fsd ft3, 152(sp)\n fsd ft4, 160(sp)\n"
    "fsd ft5, 168(sp)\n fsd ft6, 176(sp)\n fsd ft7, 184(sp)\n fsd fa0, 192(sp)\n fsd fa1, 200(sp)\n"
    "fsd fa2, 208(sp)\n fsd fa3, 216(sp)\n fsd fa4, 224(sp)\n fsd fa5, 232(sp)\n fsd fa6, 240(sp)\n"
    "fsd fa7, 248(sp)\n fsd ft8, 256(sp)\n fsd ft9, 264(sp)\n fsd ft10, 272(sp)\n fsd ft11, 280(sp)\n"
    "csrr t0, fcsr\n sd t0, 288(sp)\n"
    "mv a0, sp\n call gos_ipi_handler\n"
    "ld t0, 288(sp)\n csrw fcsr, t0\n"
    "fld ft0, 128(sp)\n fld ft1, 136(sp)\n fld ft2, 144(sp)\n fld ft3, 152(sp)\n fld ft4, 160(sp)\n"
    "fld ft5, 168(sp)\n fld ft6, 176(sp)\n fld ft7, 184(sp)\n fld fa0, 192(sp)\n fld fa1, 200(sp)\n"
    "fld fa2, 208(sp)\n fld fa3, 216(sp)\n fld fa4, 224(sp)\n fld fa5, 232(sp)\n fld fa6, 240(sp)\n"
    "fld fa7, 248(sp)\n fld ft8, 256(sp)\n fld ft9, 264(sp)\n fld ft10, 272(sp)\n fld ft11, 280(sp)\n"
    "ld ra, 0(sp)\n ld t0, 8(sp)\n ld t1, 16(sp)\n ld t2, 24(sp)\n ld a0, 32(sp)\n ld a1, 40(sp)\n"
    "ld a2, 48(sp)\n ld a3, 56(sp)\n ld a4, 64(sp)\n ld a5, 72(sp)\n ld a6, 80(sp)\n ld a7, 88(sp)\n"
    "ld t3, 96(sp)\n ld t4, 104(sp)\n ld t5, 112(sp)\n ld t6, 120(sp)\n"
    "addi sp, sp, 320\n mret\n");
extern char gos_trap[];
// Hart 0, once at start: direct-mode mtvec, machine software interrupts only.
void gos_ipi_init(void) {
    __asm__ volatile("csrw mtvec, %0" :: "r"(gos_trap));
    __asm__ volatile("csrs mie, %0" :: "r"(1UL << 3));
    __asm__ volatile("csrs mstatus, %0" :: "r"(1UL << 3));
}
#else
void gos_ipi_init(void) {}
#endif

#ifndef LLM_STAGE
void stage_post_experts(const unsigned char *used, int E) { (void)used; (void)E; }
void gos_matmul(const GosModel *m, int id, float *out, int ldo, QBuf x, int B) {
    const GosMat *g = &m->mats[id];
    stage_matmul_direct(&g->geo, g->pk, out, ldo, x, B, 32);
}
#else

#if !defined(LLM_BARE)
#error "staging needs a bare build"
#endif

#define MAX_GCHUNKS 98304               // 120B layer: ~79k chunks
#define QN 1024                         // queue ring (matmul ids; -1 = step marker)
#define FENCE() __asm__ volatile("fence" ::: "memory")

typedef struct {
    uint64_t src;
    uint32_t bytes, from_sp;
} Chunk;

static Chunk ch[MAX_GCHUNKS];
static uint32_t mat_first[GM_EXPERT0 + 2 * GOS_MAX_E + 1];
static size_t slot_bytes;
static int prefix[8], n_prefix;

typedef struct { volatile uint64_t v; uint64_t pad[7]; } __attribute__((aligned(64))) Line;
typedef struct { volatile uint64_t busy, bsp, bhbm, step; uint64_t pad[4]; } __attribute__((aligned(64))) Snap;
// Epochs (sweep mode: one run, several placements): hart 0 starts epoch e with
// go = e; hart 1 copies the resident chunks, sets init_done = e, then streams
// until stop == e, sets stopped = e and waits for the next go.
static Line produced, consumed, posted, go, init_done, marks, stop, stopped;
static uint64_t epoch, dma_step;
#ifdef GOS_STEP_CANARY
// M7 g9n4/g9n8 hang: hart 0's dma_step read 91/46 after 2/3 steps (marks was right).
// Shadow copies in lines of their own tell a stray write / lost update of the shared
// line (dma_step sits next to hart 1's h1_state) from a logic error.
static Line step_shadow, step_inv;
#endif
static volatile int32_t queue[QN];
static Snap snap;
static uint64_t q_head;                 // hart 0: next queue slot to post
static uint64_t cons_seq;               // hart 0: next chunk to consume
static uint64_t last_busy, last_bsp, last_bhbm;
uint64_t stage_wait_cycles[PH_N];
// Everything hart 1 writes outside the Line flags lives on this 64-B line of its own.
// M7 g9n8/g9n4 stall: with h1_state sharing a line with hart 0's dma_step/q_head/cons_seq,
// hart 0 read dma_step back wrong (45, 90) in a timing-dependent, layout-sensitive way
// (results/m7/w3-1-f2/g9n8r, g9n8c, g9n8lw); keeping the harts' data on separate lines
// is the software workaround.
static struct { volatile uint64_t state, i; uint64_t wd_sig, wd_t, wd_n, pad[3]; } __attribute__((aligned(64))) h1v;
#define h1_state h1v.state      // hart 1: 1 in copy, 2 wait posted, 3 wait slot
#define h1_i     h1v.i          // hart 1: chunk index
#define wd_sig   h1v.wd_sig     // hart 1 watchdog (GOS_BC)
#define wd_t     h1v.wd_t
#define wd_n     h1v.wd_n

static inline uint64_t cycles(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
// Memory-probe hang hunt (-DGOS_PROBE): when the watchdog first fires, hart 1
// (Rocket) walks a ladder of memory accesses, safest first, printing before and
// after each, so the last line names the first access that never completes.
// Hart 0 (Shuttle) is wedged at that point and prints nothing, so the HTIF
// console is hart 1's alone. -DGOS_PROBE_SELFTEST also runs the ladder once at
// the first epoch (hart 0 then spins on init_done): baseline latencies.
// -DGOS_PROBE_NOFLUSH skips the L2 flush step (Spike has no L2 controller).
#ifdef GOS_PROBE
volatile uint64_t gos_probe_ptr[8];
#define L2_FLUSH64 ((volatile uint64_t *)0x2010200UL)   // sifive,inclusivecache0 @ 0x2010000, Flush64
#define PROBE_BYTES (256u * 1024u)      // 2x the L2's set span (512 KiB / 4 ways): every set and bank, twice
static uint8_t probe_buf[PROBE_BYTES] __attribute__((aligned(4096)));
static volatile uint64_t probe_sink;
static int probe_step;
static uint64_t pr_rd(uint64_t a) {
    const uint64_t t0 = cycles();
    const uint64_t v = *(volatile uint64_t *)a;
    probe_sink += v;                    // use the value: the in-order Rocket waits for it here
    FENCE();
    return cycles() - t0;
}
static uint64_t pr_wr(uint64_t a, uint64_t v) {
    const uint64_t t0 = cycles();
    *(volatile uint64_t *)a = v;
    FENCE();
    return cycles() - t0;
}
static void pr_one(const char *name, uint64_t a, int wr) {
    const int k = ++probe_step;
    plat_printf("PROBE %d %s %s %lx start\n", k, name, wr ? "wr" : "rd", (unsigned long)a);
    const uint64_t dt = wr ? pr_wr(a, 0x5a5a0000u + (uint64_t)k) : pr_rd(a);
    plat_printf("PROBE %d %s ok %lu\n", k, name, (unsigned long)dt);
}
// Every 64-B line of [a, a + n): print a progress line every `per` lines with the
// window's max latency, so a hang is located to one window.
static void pr_sweep(const char *name, uint64_t a, uint64_t n, int wr, int per) {
    const int k = ++probe_step;
    a &= ~63ull;
    const uint64_t nl = (n + 63) / 64;
    plat_printf("PROBE %d %s %s %lx +%lu start\n", k, name, wr ? "wr" : "rd", (unsigned long)a, (unsigned long)n);
    uint64_t tot = 0, mx = 0, mxa = 0;
    for (uint64_t i = 0; i < nl; i++) {
        if (i % (uint64_t)per == 0) plat_printf("PSW %d %lx\n", k, (unsigned long)(a + i * 64));
        const uint64_t ad = a + i * 64;
        const uint64_t dt = wr ? pr_wr(ad, ad) : pr_rd(ad);
        tot += dt;
        if (dt > mx) { mx = dt; mxa = ad; }
    }
    plat_printf("PROBE %d %s ok lines %lu mean %lu max %lu at %lx\n", k, name, (unsigned long)nl,
                (unsigned long)(nl ? tot / nl : 0), (unsigned long)mx, (unsigned long)mxa);
}
#ifndef GOS_PROBE_NOFLUSH
static void pr_flush(const char *name, uint64_t a) {
    const int k = ++probe_step;
    a &= ~63ull;
    plat_printf("PROBE %d flush %s %lx start\n", k, name, (unsigned long)a);
    const uint64_t t0 = cycles();
    *L2_FLUSH64 = a;                    // the write's response comes back when the flush is done
    FENCE();
    plat_printf("PROBE %d flush %s ok %lu\n", k, name, (unsigned long)(cycles() - t0));
}
#endif
static void probe_ladder(const char *why) {
    probe_step = 0;
    const uint64_t P0 = gos_probe_ptr[0], PQ = gos_probe_ptr[1], PS = gos_probe_ptr[2], PX = gos_probe_ptr[5];
    const uint64_t SP = gos_probe_ptr[6], PA = gos_probe_ptr[7], PK = gos_probe_ptr[3];
    const uint64_t buf = (uint64_t)probe_buf;
    plat_printf("PROBE begin %s cyc %lu bcseq %lu ptr xb %lx aq %lx/%lx kc %lx x %lx sp %lx att %lx buf %lx\n", why,
                (unsigned long)cycles(), (unsigned long)gos_bc[5], (unsigned long)P0, (unsigned long)PQ,
                (unsigned long)PS, (unsigned long)PK, (unsigned long)PX, (unsigned long)SP, (unsigned long)PA,
                (unsigned long)buf);
    // 1-3: paths that avoid both the L2 and hart 0's tile
    pr_one("spad", SPAD_BASE, 0);
    pr_one("spad", SPAD_BASE + 64, 1);
    if (HBM_ALIAS) pr_one("bypass", HBM_ALIAS + buf + PROBE_BYTES - 128, 0);
    // 4-6: the L2 with lines nobody else holds: one line, then every set and bank
    pr_one("l2-fresh", buf + PROBE_BYTES - 64, 0);
    pr_sweep("l2-sweep", buf, PROBE_BYTES, 0, 64);
    pr_sweep("l2-sweep", buf, PROBE_BYTES, 1, 64);
    // 7-: lines hart 0 was using (probes into hart 0's L1 D$ if it holds them)
    if (SP) pr_sweep("h0-stack", SP - 2048, 4096, 0, 8);
    if (PX) pr_sweep("h0-x", PX, 12288, 0, 16);
    if (P0) pr_sweep("h0-xb", P0, 16384, 0, 16);
    if (PQ) pr_sweep("h0-aq.q", PQ, 4096, 0, 16);
    if (PS) pr_sweep("h0-aq.s", PS, 512, 0, 8);
    if (PA) pr_sweep("h0-att", PA, 8192, 0, 16);
    // hart 0's TCM: a slave port inside the wedged tile
    pr_one("tcm0", TCM_BASE, 0);
    pr_one("tcm0", TCM_BASE + 0x1f000, 0);
#ifndef GOS_PROBE_NOFLUSH
    pr_flush("buf", buf);
    if (P0) pr_flush("h0-xb", P0);
    if (PQ) pr_flush("h0-aq.q", PQ);
    if (SP) pr_flush("h0-stack", SP);
#endif
    // does hart 0 move now? re-raise its software interrupt and watch the breadcrumbs
    const uint64_t s0 = gos_bc[5], c0 = consumed.v;
    *CLINT_MSIP0 = 1;
    const uint64_t t0 = cycles();
    while (cycles() - t0 < 20000000ull) ;
    plat_printf("PROBE end %s bcseq %lu -> %lu consumed %lu -> %lu msip %u cyc %lu\n", why, (unsigned long)s0,
                (unsigned long)gos_bc[5], (unsigned long)c0, (unsigned long)consumed.v, (unsigned)*CLINT_MSIP0,
                (unsigned long)cycles());
}
#endif

// Hart-1 watchdog (GOS_BC): hart 1 spins in its waits while hart 0 computes;
// if hart 0 shows no progress (consumed, posted, breadcrumb seq) for
// GOS_WD_CYCLES, print where hart 0 is, then again every GOS_WD_CYCLES (8 times).
#ifdef GOS_BC
#ifndef GOS_WD_CYCLES
#define GOS_WD_CYCLES 300000000UL
#endif
extern int phase_cur;
#ifdef GOS_LINEWATCH
// M7 g9n8 stall: hart 0's dma_step (a .bss static) reads 45/90 at step 3/2. Hart 1
// checks the invariant dma_step <= marks + 1 (hart 0 waits for marks >= dma_step)
// and, the first time it breaks, prints when and the 64-B line around dma_step,
// plus the TP flag line with the same low address bits. Hart 0's code is unchanged.
// Code, strings and state live in their own sections, linked at 0x80240000 (unused
// hart-stack slots) so every other address in the binary matches the plain build.
#define LW_TEXT __attribute__((section(".lwtext"), noinline))
static uint64_t lw_seen[2] __attribute__((section(".lwdata")));
static const char lw_f0[] __attribute__((section(".lwro"))) = "LINEWATCH dma_step %lu prev %lu marks %lu cyc %lu pos %lu phase %d bh %lx stage %lu bcseq %lu consumed %lu produced %lu posted %lu h1 %lu/%lu line %lx:";
static const char lw_f1[] __attribute__((section(".lwro"))) = " %lx";
static const char lw_f2[] __attribute__((section(".lwro"))) = " tpflag %lx:";
static const char lw_f3[] __attribute__((section(".lwro"))) = "\n";
LW_TEXT static void lw_check(void) {
    if (lw_seen[0]) return;
    const uint64_t d = *(volatile uint64_t *)&dma_step, m = marks.v;
    if (d <= m + 1) { lw_seen[1] = d; return; }
    lw_seen[0] = 1;
    const volatile uint64_t *l = (const volatile uint64_t *)((uintptr_t)&dma_step & ~(uintptr_t)63);
    plat_printf(lw_f0,
                (unsigned long)d, (unsigned long)lw_seen[1], (unsigned long)m, (unsigned long)cycles(),
                (unsigned long)gos_bc[0], *(volatile int *)&phase_cur, (unsigned long)gos_bc[2], (unsigned long)gos_bc[3],
                (unsigned long)gos_bc[5], (unsigned long)consumed.v, (unsigned long)produced.v, (unsigned long)posted.v,
                (unsigned long)h1_state, (unsigned long)h1_i, (unsigned long)(uintptr_t)l);
    for (int k = 0; k < 8; k++) plat_printf(lw_f1, (unsigned long)l[k]);
#ifdef TP_RX
    const volatile uint64_t *f = (const volatile uint64_t *)((TP_RX + 0x7E000UL) | ((uintptr_t)l & 0xFC0));
    plat_printf(lw_f2, (unsigned long)(uintptr_t)f);
    for (int k = 0; k < 8; k++) plat_printf(lw_f1, (unsigned long)f[k]);
#endif
    plat_printf(lw_f3);
}
#endif
static void wd_poll(void) {
    const uint64_t sig = consumed.v * 0x9E3779B97F4A7C15ull ^ posted.v * 0xC2B2AE3D27D4EB4Full ^ gos_bc[5];
    const uint64_t now = cycles();
    if (sig != wd_sig) { wd_sig = sig; wd_t = now; return; }
    if (now - wd_t > GOS_WD_CYCLES && wd_n < 8) {
        wd_n++; wd_t = now;
        plat_printf("H1WD %lu pos %lu phase %d bh %lx stage %lu bcseq %lu consumed %lu produced %lu posted %lu marks %lu h1 %lu/%lu cyc %lu\n",
               (unsigned long)wd_n, (unsigned long)gos_bc[0], *(volatile int *)&phase_cur, (unsigned long)gos_bc[2],
               (unsigned long)gos_bc[3], (unsigned long)gos_bc[5], (unsigned long)consumed.v,
               (unsigned long)produced.v, (unsigned long)posted.v, (unsigned long)marks.v,
               (unsigned long)h1_state, (unsigned long)h1_i, (unsigned long)now);
        *CLINT_MSIP0 = 1;                       // ask hart 0 for its PC (gos_ipi_handler)
#ifdef GOS_PROBE
        if (wd_n == 1) {
            const uint64_t t1 = cycles();
            while (cycles() - t1 < 2000000ull) ;   // give hart 0 time to take the IPI first
            probe_ladder("wedge");
            wd_t = cycles();
        }
#endif
    }
}
#else
#define wd_poll() do { } while (0)
#endif

static inline uint8_t *slot(uint64_t i) { return (uint8_t *)TCM_BASE + (i % STAGE_DEPTH) * slot_bytes; }

static void copy(uint64_t dst, uint64_t src, size_t n) {
#if LLM_STAGE == 2
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));
    FENCE();
    (void)cyc;
#else
    volatile uint64_t *d = (volatile uint64_t *)dst;
    const volatile uint64_t *s = (const volatile uint64_t *)src;
    for (size_t k = 0; k < n / 8; k++) d[k] = s[k];
#endif
}

// Resident-chunk initial copies (untimed), done by hart 1 before the ring starts.
static const GosModel *gm;
static const Placement *gpl;

static void post(int32_t v) {
    queue[q_head % QN] = v;
    FENCE();
    posted.v = ++q_head;
}

#if LLM_STAGE == 3
#error "STAGE=sync is not supported for gptoss"
#endif

#ifdef GOS_PREFETCH
// E1-2 (plans/E1.md): two-level staging. A P-byte ring at the top of the scratchpad
// holds non-expert spilled chunks that hart 1 copies HBM->spad ahead of time, in
// PF_PIECE pieces, whenever it would otherwise wait (for a post or a TCM slot).
// Stage 2 then copies such a chunk spad->TCM; a chunk not yet prefetched goes
// HBM->TCM as before. Experts never use the ring (one copy engine: a second copy
// of a fenced expert only costs; results/e1/README.md). gos_pf_bytes = 0: off.
#ifndef PF_PIECE
#define PF_PIECE 16384u
#endif
#define PFQ 8192
size_t gos_pf_bytes;
typedef struct { uint64_t i, addr; uint32_t bytes, waste; } PfEnt;
// Hart 1's state and hart 0's snapshot copies each sit on their own cache lines,
// never sharing a line with the other hart's writes. A workaround, not a fix: the
// g9 staging stall (results/m7/w3-1-f2/g9-stall.md) is a suspected, unproven
// coherence race on a line both harts write; separating the lines avoided it.
static struct {
    PfEnt pfq[PFQ], pf_cur;
    uint64_t pf_head, pf_tail;                  // FIFO of complete prefetches [tail, head)
    uint64_t ring_base, ring_size, ring_wr, ring_used;
    uint64_t pf_qi, pf_i;                       // cursor: next queue entry / stream index
    uint32_t pf_k, pf_kend, pf_off;
    int pf_id, pf_valid;                        // pf_valid: pf_cur reserved, pf_off bytes copied
    uint64_t st_pfb, st_pfc, st_pfab, st_pfac, st_rb, st_dab, st_dac;   // running totals
    uint64_t pad[8];
} __attribute__((aligned(64))) pf1;
#define pfq pf1.pfq
#define pf_cur pf1.pf_cur
#define pf_head pf1.pf_head
#define pf_tail pf1.pf_tail
#define ring_base pf1.ring_base
#define ring_size pf1.ring_size
#define ring_wr pf1.ring_wr
#define ring_used pf1.ring_used
#define pf_qi pf1.pf_qi
#define pf_i pf1.pf_i
#define pf_k pf1.pf_k
#define pf_kend pf1.pf_kend
#define pf_off pf1.pf_off
#define pf_id pf1.pf_id
#define pf_valid pf1.pf_valid
#define st_pfb pf1.st_pfb
#define st_pfc pf1.st_pfc
#define st_pfab pf1.st_pfab
#define st_pfac pf1.st_pfac
#define st_rb pf1.st_rb
#define st_dab pf1.st_dab
#define st_dac pf1.st_dac
typedef struct { volatile uint64_t pfb, pfc, pfab, pfac, rb, dab, dac; uint64_t pad; } __attribute__((aligned(64))) PfSnap;
static PfSnap pfsnap;
static struct { uint64_t pfb, pfc, pfab, pfac, rb, dab, dac, pad; } __attribute__((aligned(64))) pf0;   // hart 0: last snapshot
#define pl_pfb pf0.pfb
#define pl_pfc pf0.pfc
#define pl_pfab pf0.pfab
#define pl_pfac pf0.pfac
#define pl_rb pf0.rb
#define pl_dab pf0.dab
#define pl_dac pf0.dac

static void pf_reset(uint64_t base, uint64_t size) {
    ring_base = base; ring_size = size; ring_wr = ring_used = 0;
    pf_head = pf_tail = 0; pf_qi = pf_i = 0; pf_k = pf_kend = pf_off = 0; pf_id = -1; pf_valid = 0;
    st_pfb = st_pfc = st_pfab = st_pfac = st_rb = st_dab = st_dac = 0;
    pl_pfb = pl_pfc = pl_pfab = pl_pfac = pl_rb = pl_dab = pl_dac = 0;
    pfsnap.pfb = pfsnap.pfc = pfsnap.pfab = pfsnap.pfac = pfsnap.rb = pfsnap.dab = pfsnap.dac = 0;
}

static void pf_unreserve(void) {                // drop the in-progress (newest) reservation
    ring_used -= pf_cur.bytes + pf_cur.waste;
    ring_wr = pf_cur.addr - ring_base;
    pf_valid = 0; pf_off = 0;
}

// One PF_PIECE of prefetch work, if any is possible. Returns 1 if it copied.
static int pf_work(void) {
    if (!ring_size) return 0;
    while (!pf_valid) {
        if (pf_k >= pf_kend) {
            if (posted.v <= pf_qi) return 0;
            FENCE();
            const int32_t id = queue[pf_qi % QN];
            pf_qi++;
            if (id < 0) continue;
            pf_id = id; pf_k = mat_first[id]; pf_kend = mat_first[id + 1];
            continue;
        }
        const Chunk *c = &ch[pf_k];
        if (c->from_sp || pf_id >= GM_EXPERT0) { pf_k++; pf_i++; continue; }
        const uint64_t need = c->bytes;
        const uint64_t waste = ring_wr + need > ring_size ? ring_size - ring_wr : 0;
        if (ring_used + waste + need > ring_size || pf_head - pf_tail >= PFQ) return 0;   // ring full
        pf_cur.i = pf_i; pf_cur.bytes = (uint32_t)need; pf_cur.waste = (uint32_t)waste;
        pf_cur.addr = ring_base + (waste ? 0 : ring_wr);
        ring_wr = (waste ? 0 : ring_wr) + need;
        ring_used += waste + need;
        pf_valid = 1; pf_off = 0;
    }
    const Chunk *c = &ch[pf_k];
    const uint32_t n = c->bytes - pf_off < PF_PIECE ? c->bytes - pf_off : PF_PIECE;
    const int in_attn = phase_cur == PH_ATTN;
    const uint64_t t0 = cycles();
    copy(pf_cur.addr + pf_off, c->src + pf_off, n);
    const uint64_t dt = cycles() - t0;
    st_pfb += n; st_pfc += dt;
    if (in_attn) { st_pfab += n; st_pfac += dt; }
    pf_off += n;
    if (pf_off == c->bytes) {
        pfq[pf_head % PFQ] = pf_cur;
        pf_head++;
        pf_valid = 0; pf_k++; pf_i++;
    }
    return 1;
}
#define PF_WAIT() do { if (!pf_work()) wd_poll(); } while (0)
#else
#define PF_WAIT() wd_poll()
#endif

void __main(void) {
    uint64_t h;
    __asm__ volatile("csrr %0, mhartid" : "=r"(h));
    if (h != 1) for (;;) __asm__ volatile("wfi");
    for (uint64_t ep = 0;;) {
        while (go.v == ep) ;
        FENCE();
        ep = go.v;
#if defined(GOS_PROBE) && defined(GOS_PROBE_SELFTEST)
        if (ep == 1) probe_ladder("selftest");     // hart 0 spins on init_done meanwhile
#endif
        for (int id = 0; id < gpl->n; id++) {
            const MatPlace *mp = &gpl->mats[id];
            size_t off = 0;
            for (int c = 0; c < mp->resident; c++) {
                size_t b = place_chunk_bytes(mp, c);
                copy(SPAD_BASE + mp->spad_off + off, (uint64_t)(gm->mats[id].pk + off) + HBM_ALIAS, b);
                off += b;
            }
        }
        FENCE();
        init_done.v = ep;
        uint64_t busy = 0, bsp = 0, bhbm = 0, i = 0, nmark = 0;
        for (uint64_t qi = 0;; qi++) {
            h1_state = 2;
            while (posted.v <= qi) { if (stop.v == ep) goto stopped_; PF_WAIT(); }
            FENCE();
            const int32_t id = queue[qi % QN];
            if (id < 0) {                       // step marker: snapshot totals
                snap.busy = busy; snap.bsp = bsp; snap.bhbm = bhbm;
#ifdef GOS_PREFETCH
                pfsnap.pfb = st_pfb; pfsnap.pfc = st_pfc; pfsnap.pfab = st_pfab; pfsnap.pfac = st_pfac;
                pfsnap.rb = st_rb; pfsnap.dab = st_dab; pfsnap.dac = st_dac;
#endif
                FENCE();
                marks.v = ++nmark;
                continue;
            }
            for (uint32_t k = mat_first[id]; k < mat_first[id + 1]; k++, i++) {
                const Chunk *c = &ch[k];
                h1_state = 3; h1_i = i;
                while (consumed.v + STAGE_DEPTH <= i) { if (stop.v == ep) goto stopped_; PF_WAIT();
#ifdef GOS_LINEWATCH
                    lw_check();                 // the slot wait: where hart 1 sits in the g9n8 stall
#endif
                }
                FENCE();
                h1_state = 1;
                uint64_t t0 = cycles();
#ifdef GOS_PREFETCH
                if (pf_tail < pf_head && pfq[pf_tail % PFQ].i == i) {      // stage 2: from the ring
                    const PfEnt *e = &pfq[pf_tail % PFQ];
                    copy((uint64_t)slot(i), e->addr, c->bytes);
                    ring_used -= e->bytes + e->waste;
                    pf_tail++;
                    busy += cycles() - t0;
                    st_rb += c->bytes;
                    bhbm += c->bytes;   // HBM bytes of this chunk (moved by its prefetch)
                } else {
                    if (pf_valid && pf_cur.i == i) pf_unreserve();          // caught up: go direct
                    const int in_attn = phase_cur == PH_ATTN;
                    copy((uint64_t)slot(i), c->src, c->bytes);
                    const uint64_t dt = cycles() - t0;
                    busy += dt;
                    if (c->from_sp) bsp += c->bytes; else bhbm += c->bytes;
                    if (in_attn && !c->from_sp) { st_dab += c->bytes; st_dac += dt; }
                    if (pf_i <= i) {    // the cursor fell behind: move it past this chunk
                        if (pf_valid) pf_unreserve();
                        pf_qi = qi + 1; pf_id = id; pf_k = k + 1; pf_kend = mat_first[id + 1]; pf_i = i + 1;
                    }
                }
#else
                copy((uint64_t)slot(i), c->src, c->bytes);
                busy += cycles() - t0;
                if (c->from_sp) bsp += c->bytes; else bhbm += c->bytes;
#endif
                FENCE();
                produced.v = i + 1;
            }
        }
stopped_:
        FENCE();
        stopped.v = ep;
    }
}

int stage_init_gos(const GosModel *m, const Placement *pl, int only) {
    if (epoch) {                        // sweep: stop the previous epoch's stream
        FENCE();
        stop.v = epoch;
        while (stopped.v != epoch) ;
        FENCE();
    }
    gm = m; gpl = pl;
    slot_bytes = pl->chunk_max_bytes;
    if (STAGE_DEPTH * slot_bytes > TCM_BYTES) {
        plat_printf("stage: %d slots of %lu bytes do not fit the TCM\n", STAGE_DEPTH, (unsigned long)slot_bytes);
        return 1;
    }
    uint32_t n = 0;
    for (int id = 0; id < pl->n; id++) {
        const MatPlace *mp = &pl->mats[id];
        mat_first[id] = n;
        size_t off = 0;
        for (int c = 0; c < mp->nchunks; c++) {
            if (n == MAX_GCHUNKS) { plat_printf("stage: too many chunks\n"); return 1; }
            size_t b = place_chunk_bytes(mp, c);
            ch[n].bytes = (uint32_t)b;
            ch[n].from_sp = c < mp->resident;
            ch[n].src = ch[n].from_sp ? SPAD_BASE + mp->spad_off + off : (uint64_t)(m->mats[id].pk + off) + HBM_ALIAS;
            off += b;
            n++;
        }
    }
    mat_first[pl->n] = n;
    n_prefix = 0;
    if (m->h->kind == GOS_CLS) prefix[n_prefix++] = 0;
    else {
        if (only != ONLY_EXPERT) for (int i = GM_WQ; i <= GM_WO; i++) prefix[n_prefix++] = i;
        if (only != ONLY_ATTN) prefix[n_prefix++] = GM_WR;
    }
    produced.v = consumed.v = posted.v = marks.v = 0;
    q_head = 0; cons_seq = 0; dma_step = 0;
#ifdef GOS_STEP_CANARY
    step_shadow.v = 0; step_inv.v = ~0ull;
#endif
    last_busy = last_bsp = last_bhbm = 0;
#ifdef GOS_PREFETCH
    pf_reset(SPAD_BASE + SPAD_BYTES - gos_pf_bytes, gos_pf_bytes);
    if (gos_pf_bytes && pl->cap + gos_pf_bytes > (size_t)SPAD_BYTES) {
        plat_printf("stage: C %lu + ring %lu exceed the scratchpad\n", (unsigned long)pl->cap, (unsigned long)gos_pf_bytes);
        return 1;
    }
    if (gos_pf_bytes && gos_pf_bytes < slot_bytes) { plat_printf("stage: ring smaller than a chunk\n"); return 1; }
#endif
    for (int k = 0; k < n_prefix; k++) post(prefix[k]);
    FENCE();
    go.v = ++epoch;
    while (init_done.v != epoch) ;
    FENCE();
    return 0;
}

void stage_post_experts(const unsigned char *used, int E) {
    for (int e = 0; e < E; e++)
        if (used[e]) { post(GM_GU(e)); post(GM_DN(e)); }
    post(-1);
    for (int k = 0; k < n_prefix; k++) post(prefix[k]);
}

void gos_matmul(const GosModel *m, int id, float *out, int ldo, QBuf x, int B) {
    const GosMat *g = &m->mats[id];
    const int nch = (int)(mat_first[id + 1] - mat_first[id]);
    for (int c = 0; c < nch; c++) {
        const uint64_t i = cons_seq;
        if (produced.v <= i) {
            uint64_t t0 = cycles();
            int told = 0;
            while (produced.v <= i)
                if (!told && cycles() - t0 > 100000000UL) {     // watchdog (gate 8 N=4 hunt)
                    plat_printf("STGHANG mat %d chunk %d i %lu produced %lu consumed %lu posted %lu marks %lu epoch %lu h1 %lu/%lu src %lx bytes %u\n",
                                id, c, (unsigned long)i, (unsigned long)produced.v, (unsigned long)consumed.v,
                                (unsigned long)posted.v, (unsigned long)marks.v, (unsigned long)epoch,
                                (unsigned long)h1_state, (unsigned long)h1_i,
                                (unsigned long)ch[mat_first[id] + c].src, ch[mat_first[id] + c].bytes);
                    told = 1;
                }
            stage_wait_cycles[phase_cur] += cycles() - t0;
        }
        FENCE();
        if (g->geo.nsl == 1)
            k_matmul_q8_packed(out + place_chunk_row0(&g->geo, c), ldo, x, slot(i), g->n,
                               place_chunk_rows(&g->geo, c), B, 32);
        else
            chunk_matmul(&g->geo, c, slot(i), out, ldo, x, B, 32);
        FENCE();
        consumed.v = i + 1;
        cons_seq = i + 1;
    }
}

// The classifier binary has no router: its step ends after the matmul.
#ifdef GOS_STEP_CANARY
static void step_check(const char *where) {
    if (step_shadow.v != dma_step || step_inv.v != ~dma_step)
        plat_printf("STEPCANARY %s dma_step %lu shadow %lu inv %lx cons_seq %lu q_head %lu epoch %lu "
                    "last %lu/%lu/%lu h1_state %lu marks %lu posted %lu consumed %lu\n", where,
                    (unsigned long)dma_step, (unsigned long)step_shadow.v, (unsigned long)step_inv.v,
                    (unsigned long)cons_seq, (unsigned long)q_head, (unsigned long)epoch,
                    (unsigned long)last_busy, (unsigned long)last_bsp, (unsigned long)last_bhbm,
                    (unsigned long)h1_state, (unsigned long)marks.v, (unsigned long)posted.v, (unsigned long)consumed.v);
}
#endif
void stage_gos_step_dma(uint64_t *busy, uint64_t *bsp, uint64_t *bhbm) {
    if (gm->h->kind == GOS_CLS) stage_post_experts((const unsigned char *)"", 0);
#ifdef GOS_STEP_CANARY
    step_check("pre");
    if (step_shadow.v + 1 != dma_step + 1) dma_step = step_shadow.v;   // trust the shadow, keep running
#endif
    dma_step++;
#ifdef GOS_STEP_CANARY
    step_shadow.v = dma_step; step_inv.v = ~dma_step;
#endif
    {
        uint64_t t0 = cycles(); int told = 0;
        while (marks.v < dma_step)
            if (!told && cycles() - t0 > 100000000UL) {
                plat_printf("MARKHANG step %lu marks %lu posted %lu produced %lu consumed %lu h1 %lu/%lu\n",
                            (unsigned long)dma_step, (unsigned long)marks.v, (unsigned long)posted.v,
                            (unsigned long)produced.v, (unsigned long)consumed.v,
                            (unsigned long)h1_state, (unsigned long)h1_i);
                told = 1;
            }
    }
    FENCE();
    *busy = snap.busy - last_busy; *bsp = snap.bsp - last_bsp; *bhbm = snap.bhbm - last_bhbm;
    last_busy = snap.busy; last_bsp = snap.bsp; last_bhbm = snap.bhbm;
#ifdef GOS_PREFETCH
    // PF <hbm->ring bytes> <cycles> <of which in attention: bytes> <cycles> <ring->TCM bytes>
    //    <direct HBM->TCM bytes in attention> <cycles>
    plat_printf("PF %lu %lu %lu %lu %lu %lu %lu\n",
                (unsigned long)(pfsnap.pfb - pl_pfb), (unsigned long)(pfsnap.pfc - pl_pfc),
                (unsigned long)(pfsnap.pfab - pl_pfab), (unsigned long)(pfsnap.pfac - pl_pfac),
                (unsigned long)(pfsnap.rb - pl_rb), (unsigned long)(pfsnap.dab - pl_dab),
                (unsigned long)(pfsnap.dac - pl_dac));
    pl_pfb = pfsnap.pfb; pl_pfc = pfsnap.pfc; pl_pfab = pfsnap.pfab; pl_pfac = pfsnap.pfac;
    pl_rb = pfsnap.rb; pl_dab = pfsnap.dab; pl_dac = pfsnap.dac;
#endif
}
#endif
