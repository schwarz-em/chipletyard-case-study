// NoC bandwidth investigation (plans/NOC-investigation.md), tests 1 and 3.
// Two-Shuttle Iris configs only (-iris2 build): Rocket hart 2 has mempress + Saturn DMA.
//
// Test 1 (latency vs size): mempress spad->tcm0 / spad->tcm1 copies of 32 B .. 64 KiB.
//   SIZE <path> <bytes> <cycles>
// Test 3 (read vs write vs copy): Saturn DMA unit on hart 2, streaming N bytes.
//   SAT <op> <path> <bytes> <cycles> <B/cycle x100>
//   op: copy (vle+vse), read (vle only), write (vse only)
// -DWAVE: one 16-KiB mempress spad->tcm0 copy only (for the waveform run).
//
// Without -DPROBE_*: everything above in one run (the original 2026-11-09 runs; slow: ~95% of the
// simulated cycles are hart 0's scalar fill and word-by-word checks). With one -DPROBE_* the run does
// only that part, sized for speed, so the parts can run as parallel simulations
// (bench/run_noc_probe.sh):
//   PROBE_size_tcm0 / PROBE_size_tcm1   mempress size sweep 32 B .. 16 KiB; full check at 16 KiB only,
//                                       first/last word at the other sizes
//   PROBE_sat_spad / _tcm0 / _tcm1      Saturn read, write, copy at 16 KiB on that target
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <riscv_vector.h>

#define SPAD_A   0x580000000UL
#define SPAD_B   0x580020000UL     // +128 KiB (scratchpad is >= 1 MiB in these configs)
#define TCM0     0x70000000UL
#define TCM1     0x70020000UL
#define MAILBOX  0x89000000UL
#ifndef DMA_HART
#define DMA_HART 2
#endif

static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
static inline uint64_t hartid(void)  { uint64_t h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define FENCE() __asm__ volatile("fence" ::: "memory")

static void mempress_copy(uint64_t dst, uint64_t src, size_t n) {
    uint64_t one = 1, len = n, cyc;
    FENCE();
    __asm__ volatile(".insn r 0x5b, 3, 1, x0, %0, %1" :: "r"(one), "r"(len));
    __asm__ volatile(".insn r 0x5b, 3, 2, x0, %0, %1" :: "r"(dst), "r"(src));
    __asm__ volatile(".insn r 0x5b, 4, 3, %0, x0, x0" : "=r"(cyc));   // blocks until done
    FENCE();
}

// Saturn: e8m8 at VLEN 256 = 256 B per instruction.
static void sat_copy(uint64_t dst, uint64_t src, size_t n) {
    for (size_t vl; n; n -= vl, src += vl, dst += vl) {
        vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_u8m8((uint8_t *)dst, __riscv_vle8_v_u8m8((const uint8_t *)src, vl), vl);
    }
    FENCE();
}
static uint64_t sat_read(uint64_t src, size_t n) {
    size_t vl = 0;
    for (; n; n -= vl, src += vl) {
        vl = __riscv_vsetvl_e8m8(n);
        __asm__ volatile("vle8.v v8, (%0)" :: "r"(src) : "memory");
    }
    uint64_t x;   // depend on the last load so the timer waits for it
    __asm__ volatile("vsetvli zero, %1, e8, m1, ta, ma\n\tvmv.x.s %0, v8" : "=r"(x) : "r"(1UL));
    FENCE();
    return x;
}
static void sat_write(uint64_t dst, size_t n) {
    size_t vl = __riscv_vsetvl_e8m8(n);
    __asm__ volatile("vsetvli zero, %0, e8, m8, ta, ma\n\tvmv.v.i v16, 7" :: "r"(vl));
    for (; n; n -= vl, dst += vl) {
        vl = __riscv_vsetvl_e8m8(n);
        __asm__ volatile("vse8.v v16, (%0)" :: "r"(dst) : "memory");
    }
    FENCE();
}

typedef struct { volatile uint64_t cmd, op, src, dst, n, cycles, done; } mailbox_t;
#define MB ((mailbox_t *)MAILBOX)
enum { OP_MP = 1, OP_SCOPY, OP_SREAD, OP_SWRITE };

void __main(void) {
    if (hartid() != DMA_HART) for (;;) __asm__ volatile("wfi");
    uint64_t seen = 0;
    for (;;) {
        uint64_t c = MB->cmd;
        if (c == 9) break;
        if (c == 1 && MB->done == seen) {
            uint64_t op = MB->op, s = MB->src, d = MB->dst, n = MB->n;
            FENCE();
            uint64_t t0 = rdcycle();
            switch (op) {
            case OP_MP:     mempress_copy(d, s, n); break;
            case OP_SCOPY:  sat_copy(d, s, n); break;
            case OP_SREAD:  sat_read(s, n); break;
            case OP_SWRITE: sat_write(d, n); break;
            }
            MB->cycles = rdcycle() - t0;
            MB->cmd = 0;
            FENCE();
            MB->done = ++seen;
        }
    }
    for (;;) __asm__ volatile("wfi");
}

static uint64_t go(uint64_t op, uint64_t src, uint64_t dst, size_t n) {
    uint64_t want = MB->done + 1;
    MB->op = op; MB->src = src; MB->dst = dst; MB->n = n;
    FENCE();
    MB->cmd = 1;
    while (MB->done != want) ;
    FENCE();
    return MB->cycles;
}

static int check(uint64_t a, uint64_t b, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)a, *q = (volatile uint64_t *)b;
    for (size_t w = 0; w < n / 8; w++) if (p[w] != q[w]) return 1;
    return 0;
}

static void vfill(uint64_t addr, size_t n) {
    uint64_t *p = (uint64_t *)addr;
    for (size_t w = 0, words = n / 8; w < words;) {
        size_t vl = __riscv_vsetvl_e64m8(words - w);
        vuint64m8_t v = __riscv_vadd_vx_u64m8(__riscv_vid_v_u64m8(vl), w, vl);
        __riscv_vse64_v_u64m8(p + w, __riscv_vmul_vx_u64m8(v, 0x9E3779B97F4A7C15ULL, vl), vl);
        w += vl;
    }
    FENCE();
}
__attribute__((unused)) static int check_ends(uint64_t a, uint64_t b, size_t n) {
    volatile uint64_t *p = (volatile uint64_t *)a, *q = (volatile uint64_t *)b;
    return p[0] != q[0] || p[n / 8 - 1] != q[n / 8 - 1];
}

#if defined(PROBE_size_tcm0) || defined(PROBE_size_tcm1)
#ifdef PROBE_size_tcm0
#define PDST TCM0
#define PNAME "tcm0"
#else
#define PDST TCM1
#define PNAME "tcm1"
#endif
int main(void) {
    int f = 0;
    MB->cmd = 0; MB->done = 0;
    vfill(SPAD_A, 16384);
    go(OP_MP, SPAD_A, PDST, 4096);              // warm-up (TLB, first touch)
    for (size_t n = 32; n <= 16384; n *= 2) {
        uint64_t c = go(OP_MP, SPAD_A, PDST, n);
        f |= n == 16384 ? check(SPAD_A, PDST, n) : check_ends(SPAD_A, PDST, n);
        printf("SIZE spad->%s %lu %lu\n", PNAME, (unsigned long)n, (unsigned long)c);
    }
    MB->cmd = 9;
    FENCE();
    printf("noc_probe: %s\n", f ? "FAIL" : "PASS");
    return f;
}
#elif defined(PROBE_sat_spad) || defined(PROBE_sat_tcm0) || defined(PROBE_sat_tcm1)
#if defined(PROBE_sat_spad)
#define PDST SPAD_B
#define PNAME "spad"
#elif defined(PROBE_sat_tcm0)
#define PDST TCM0
#define PNAME "tcm0"
#else
#define PDST TCM1
#define PNAME "tcm1"
#endif
int main(void) {
    int f = 0;
    const size_t n = 16384;
    MB->cmd = 0; MB->done = 0;
    vfill(SPAD_A, n);
    go(OP_SCOPY, SPAD_A, PDST, 4096);           // warm-up (TLB, first touch)
    uint64_t c;
    c = go(OP_SREAD, PDST, 0, n);
    printf("SAT read %s %lu %lu %lu\n", PNAME, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
    c = go(OP_SWRITE, 0, PDST, n);
    printf("SAT write %s %lu %lu %lu\n", PNAME, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
    c = go(OP_SCOPY, SPAD_A, PDST, n);
    f |= check(SPAD_A, PDST, n);
    printf("SAT copy spad->%s %lu %lu %lu\n", PNAME, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
    MB->cmd = 9;
    FENCE();
    printf("noc_probe: %s\n", f ? "FAIL" : "PASS");
    return f;
}
#else
int main(void) {
    int f = 0;
    MB->cmd = 0; MB->done = 0;
    for (size_t w = 0; w < 65536 / 8; w++) ((volatile uint64_t *)SPAD_A)[w] = w * 0x9E3779B97F4A7C15ULL;
    FENCE();
    go(OP_MP, SPAD_A, TCM0, 4096);              // warm-up (TLB, first touch)
#ifdef WAVE
    uint64_t c = go(OP_MP, SPAD_A, TCM0, 16384);
    f |= check(SPAD_A, TCM0, 16384);
    printf("WAVE spad->tcm0 16384 %lu\n", (unsigned long)c);
#else
    static const struct { const char *name; uint64_t dst; } P[] = {{"tcm0", TCM0}, {"tcm1", TCM1}};
    for (int p = 0; p < 2; p++)
        for (size_t n = 32; n <= 65536; n *= 2) {
            uint64_t c = go(OP_MP, SPAD_A, P[p].dst, n);
            f |= check(SPAD_A, P[p].dst, n);
            printf("SIZE spad->%s %lu %lu\n", P[p].name, (unsigned long)n, (unsigned long)c);
        }
    static const struct { const char *name; uint64_t addr; } T[] = {
        {"spad", SPAD_B}, {"tcm0", TCM0}, {"tcm1", TCM1}};
    for (size_t n = 16384; n <= 65536; n *= 4)
        for (int t = 0; t < 3; t++) {
            uint64_t c;
            c = go(OP_SREAD, T[t].addr, 0, n);
            printf("SAT read %s %lu %lu %lu\n", T[t].name, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
            c = go(OP_SWRITE, 0, T[t].addr, n);
            printf("SAT write %s %lu %lu %lu\n", T[t].name, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
            c = go(OP_SCOPY, SPAD_A, T[t].addr, n);
            f |= check(SPAD_A, T[t].addr, n);
            printf("SAT copy spad->%s %lu %lu %lu\n", T[t].name, (unsigned long)n, (unsigned long)c, (unsigned long)(100 * n / c));
        }
#endif
    MB->cmd = 9;
    FENCE();
    printf("noc_probe: %s\n", f ? "FAIL" : "PASS");
    return f;
}
#endif
