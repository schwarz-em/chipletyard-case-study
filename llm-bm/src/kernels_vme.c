// VME (Xsfmm v0.6.6 subset) Q8_0 matmul, all batch sizes (plans/M3.md K2).
// KERNELS=vme only.
//
// Mapping, per 32-row weight block rb and quantization group g (32 columns):
//   C[m][n] += sum_k A[k][m] * B[k][n], k = 0..31 in 8 sf.mm steps of tk = 4
//   m = sequence b (tm = B), n = weight row in the block (tn <= 32)
//   B[k][r] = W[rb*32 + r][g*32 + k]   = the packed block (kernels_pack.h)
//   A[k][b] = x_b[g*32 + k]
// Both operands are signed int8 (sf.mm.s.s). sf.mm reads its 4 k rows from
// registers vs, vs+2, vs+4, vs+6, so each 8-k step is two sf.mm: (v0, v16)
// covers k0, k0+2, k0+4, k0+6 and (v1, v17) the odd ones, on both operands.
//
// Rev 4 (2026-11-07, RTL timings in plans/M3.md Results):
// - Weights: one whole-register load (vl8re8.v v16, 256 B = 8 k rows x 32 rows)
//   per 8-k step; Saturn loads at ~15 B/cycle (DLEN), so these set the floor.
// - Activations: one strided segment load per 8-k step, vlsseg8e8.v v0 with
//   vl = B and stride n: field j (= register v_j) lane b gets x_b[k0 + j]. No
//   transpose, no scalar moves (rev 2's lb + vmv.s.x cost ~4.6 cycles each).
//   vl = tn, so tn is set to B around the load and back with sf.msettn.
// - B == 1: the four tiles hold four 32-row blocks of one group, sharing each
//   activation load; the fp32 accumulators stay in v8, v12, v24, v28 for the
//   whole row.
// - B >= 2: the four tiles hold four groups of one row block; one switch to the
//   readout config per four groups. Each tile row (sequence b) is read with a
//   row-pattern move (column reads fail in RTL on the study config, plans/M3.md
//   Risks) into the fused epilogue acc_b += float(C[b][:]) * (ws[:, g] * xs[b, g]).
//   Open: the per-row-block segment loads (~1 element/cycle, ~19K cycles at
//   B = 16 on 128 x 288) and the epilogue (~15K) bound B = 16 at ~16 MAC/cycle;
//   a transposed image in DRAM was slower (rev 4 notes, plans/M3.md).
// All vector work after the first config instruction is inline asm: GCC doesn't
// know the VME config instructions change vtype/vl, so no intrinsics (and no
// code GCC might vectorize) in between.
//
// VME_PROFILE (bench only, wrong results): 1 no epilogue, 2 no readout or
// epilogue, 4 no sf.mm, 5 no loads.
#include <stddef.h>
#include "kernels_pack.h"
#include "vme.h"
#include "platform.h"

#define TE 32
#define NT 4                            // tiles
#define MAX_BV TE                       // sequences per tile (tm <= TE)

// Matrix state must be enabled (mstatus.MS, bits 30:29; Saturn's benchmark crt.S
// sets it the same way). That's an M-mode write, so VME runs only in bare builds
// (Spike bare, RTL, FPGA); a pk build would trap on the first tile instruction.
#ifdef LLM_BARE
__attribute__((constructor)) static void vme_enable_ms(void) {
    asm volatile("csrs mstatus, %0" : : "r"(0x60000000UL));
}
#else
#error "KERNELS=vme needs a bare-metal build (mstatus.MS is M-mode only)"
#endif

// sf.mm.s.s needs A's sign in rd bit 0 (VME_MTB) and B's via vtype.altfmt.
static inline void vme_cfg_mm(size_t tn, size_t tm) {
    vme_vsettnt_e8w4_alt(tn);
    vme_vsettm(tm);
    vme_vsettk(4);
}

#define MM_PAIR(t) do { VME_MM_S_S(t, 0, 16); VME_MM_S_S(t, 1, 17); } while (0)
static inline void mm_pair(int t) {
#if defined(VME_PROFILE) && VME_PROFILE == 4
    return;
#endif
    switch (t) {
    case 0: MM_PAIR(0); break;
    case 1: MM_PAIR(1); break;
    case 2: MM_PAIR(2); break;
    default: MM_PAIR(3); break;
    }
}
static inline void tzero(int t) {
    switch (t) {
    case 0: VME_VTZERO(0); break;
    case 1: VME_VTZERO(1); break;
    case 2: VME_VTZERO(2); break;
    default: VME_VTZERO(3); break;
    }
}

// A rows k0..k0+7 for B sequences (stride n bytes) into v0..v7; tn goes to B for
// the load and back to tn after.
static inline void a_load(const int8_t *xk, long n, long B, long tn) {
#if defined(VME_PROFILE) && VME_PROFILE == 5
    return;
#endif
    long t;
    asm volatile(
        ".insn r 0x57, 7, 0x44, %[t], %[b], x0\n"       // sf.msettn B
        "vlsseg8e8.v v0, (%[x]), %[s]\n"
        ".insn r 0x57, 7, 0x44, %[t], %[tn], x0\n"      // sf.msettn tn
        : [t] "=&r"(t)
        : [b] "r"(B), [x] "r"(xk), [s] "r"(n), [tn] "r"(tn)
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
}
static inline void w_load(const int8_t *w) {
#if defined(VME_PROFILE) && VME_PROFILE == 5
    return;
#endif
    asm volatile("vl8re8.v v16, (%0)" :: "r"(w)
                 : "memory", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

// ---------------------------------------------------------------------------
// B == 1. Registers: A v0-v7, weights v16-v23, accumulators v8/v12/v24/v28 (m4),
// readout temporaries v0-v7. Tiles always compute 32 rows (the pack is
// zero-padded); only `rows` are stored.
#define EPI_B1(t, acc) do {                                                     \
        VME_VTMV_V_T(0, vme_tss(t, VME_TSS_ROW, 0));                            \
        asm volatile("vfcvt.f.x.v v0, v0\n"                                     \
                     "vle32.v v4, (%[ws])\n"                                    \
                     "vfmul.vf v4, v4, %[xs]\n"                                 \
                     "vfmacc.vv " acc ", v0, v4\n"                              \
                     :: [ws] "r"(wsp[t]), [xs] "f"(xs)                          \
                     : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
                       "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",    \
                       "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"); \
    } while (0)
#define STORE_ACC(acc, o) asm volatile("vse32.v " acc ", (%0)" :: "r"(o) : "memory")

#define LOAD_ACC(acc, o) asm volatile("vle32.v " acc ", (%0)" :: "r"(o) : "memory", "v8", "v9", "v10", "v11", \
                                       "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31")

static void matmul_b1(float *out, QBuf x, const Packed *p, int n, int r0, int r1) {
    const int ng = p->ng, xg0 = p->xg0;
    for (int rb0 = r0 / RB; rb0 * RB < r1; rb0 += NT) {
        int nt = (r1 - rb0 * RB + RB - 1) / RB;
        if (nt > NT) nt = NT;
        if (!p->acc) {
            vme_vsettnt_e32w1(TE);
            asm volatile("vmv.v.i v8, 0\n" "vmv.v.i v12, 0\n" "vmv.v.i v24, 0\n" "vmv.v.i v28, 0\n"
                         ::: "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                             "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        } else {                        // continue the partial sums of earlier slices
            for (int t = 0; t < nt; t++) {
                int rows = r1 - (rb0 + t) * RB;
                if (rows > RB) rows = RB;
                vme_vsettnt_e32w1(rows);
                const float *o = out + (rb0 + t) * RB;
                if (t == 0) LOAD_ACC("v8", o);
                else if (t == 1) LOAD_ACC("v12", o);
                else if (t == 2) LOAD_ACC("v24", o);
                else LOAD_ACC("v28", o);
            }
        }
        for (int g = 0; g < ng; g++) {
            const int8_t *wb[NT];
            const float *wsp[NT];
            for (int t = 0; t < nt; t++) {
                wb[t] = pk_q(p, rb0 + t, g);
                wsp[t] = pk_s(p, rb0 + t, g);
            }
            vme_cfg_mm(TE, 1);
            for (int t = 0; t < nt; t++) tzero(t);
            for (int kk = 0; kk < 4; kk++) {
                a_load(x.q + (xg0 + g) * RB + kk * 8, n, 1, TE);
                for (int t = 0; t < nt; t++) { w_load(wb[t] + kk * 8 * RB); mm_pair(t); }
            }
#if defined(VME_PROFILE) && VME_PROFILE <= 2 && VME_PROFILE >= 1
            if (VME_PROFILE == 2) continue;
#endif
            vme_vsettnt_e32w1(TE);
#if defined(VME_PROFILE) && VME_PROFILE == 1
            continue;
#endif
            const float xs = x.s[xg0 + g];
            EPI_B1(0, "v8");
            if (nt > 1) EPI_B1(1, "v12");
            if (nt > 2) EPI_B1(2, "v24");
            if (nt > 3) EPI_B1(3, "v28");
        }
        for (int t = 0; t < nt; t++) {
            int rows = r1 - (rb0 + t) * RB;
            if (rows > RB) rows = RB;
            vme_vsettnt_e32w1(rows);
            float *o = out + (rb0 + t) * RB;
            if (t == 0) STORE_ACC("v8", o);
            else if (t == 1) STORE_ACC("v12", o);
            else if (t == 2) STORE_ACC("v24", o);
            else STORE_ACC("v28", o);
        }
    }
    VME_VTDISCARD();
}

// ---------------------------------------------------------------------------
// B >= 2. Readout of tile t row b into v8..v11 (e32w1 config, vl = rows).
static inline void tread(int t, int b) {
    switch (t) {
    case 0: VME_VTMV_V_T(8, vme_tss(0, VME_TSS_ROW, b)); break;
    case 1: VME_VTMV_V_T(8, vme_tss(1, VME_TSS_ROW, b)); break;
    case 2: VME_VTMV_V_T(8, vme_tss(2, VME_TSS_ROW, b)); break;
    default: VME_VTMV_V_T(8, vme_tss(3, VME_TSS_ROW, b)); break;
    }
}

static void matmul_bn(float *out, int ldo, QBuf x, const Packed *p, int n, int r0, int r1, int B) {
    const int ng = p->ng, xng = pk_xng(p), xg0 = p->xg0;
    for (int rb = r0 / RB; rb * RB < r1; rb++) {
        int rows = r1 - rb * RB;
        if (rows > RB) rows = RB;
        for (int g0 = 0; g0 < ng; g0 += NT) {
            const int nt = ng - g0 < NT ? ng - g0 : NT;
            vme_cfg_mm(rows, B);
            for (int t = 0; t < nt; t++) {
                const int g = g0 + t;
                const int8_t *wb = pk_q(p, rb, g);
                tzero(t);
                for (int kk = 0; kk < 4; kk++) {
                    a_load(x.q + (xg0 + g) * RB + kk * 8, n, B, rows);
                    w_load(wb + kk * 8 * RB);
                    mm_pair(t);
                }
            }
#if defined(VME_PROFILE) && VME_PROFILE == 2
            continue;
#endif
            // vtype here is e32 with the LMUL the e32w1 config derives (4 at VLEN 256)
            vme_vsettnt_e32w1(rows);
            for (int b = 0; b < B; b++) {
                float *o = out + (long)b * ldo + rb * RB;
                if (g0 == 0 && !p->acc) asm volatile("vmv.v.i v24, 0" ::: "v24", "v25", "v26", "v27");
                else asm volatile("vle32.v v24, (%0)" :: "r"(o) : "memory", "v24", "v25", "v26", "v27");
                for (int t = 0; t < nt; t++) {
                    const int g = g0 + t;
                    tread(t, b);
#if defined(VME_PROFILE) && VME_PROFILE == 1
                    continue;
#endif
                    asm volatile(
                        "vfcvt.f.x.v v8, v8\n"
                        "vle32.v v12, (%[ws])\n"
                        "vfmul.vf v12, v12, %[xs]\n"
                        "vfmacc.vv v24, v8, v12\n"
                        :
                        : [ws] "r"(pk_s(p, rb, g)), [xs] "f"(x.s[(long)b * xng + xg0 + g])
                        : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                          "v24", "v25", "v26", "v27");
                }
                asm volatile("vse32.v v24, (%0)" :: "r"(o) : "memory");
            }
        }
    }
    VME_VTDISCARD();
}

#ifndef VME_MIN_B
#define VME_MIN_B 1
#endif

static void matmul_packed(float *out, int ldo, QBuf x, const Packed *p, int n, int r0, int r1, int B) {
    if (B < VME_MIN_B) gemv_rvv_packed(out, ldo, x, p, r0, r1, B);
    else if (B == 1) matmul_b1(out, x, p, n, r0, r1);
    else matmul_bn(out, ldo, x, p, n, r0, r1, B);
}

// Packed pass (plans/M4.md S1): `rows` rows from consecutive row-block records
// at rbs (e.g. a staging chunk in the TCM); out points at the chunk's first row.
void k_matmul_q8_packed(float *out, int ldo, QBuf x, const void *rbs, int n, int rows, int B, int gs) {
    const int ng = n / gs;
    if (gs != RB || B > MAX_BV) { plat_printf("k_matmul_q8_packed: gs %d B %d unsupported\n", gs, B); plat_exit(3); }
    Packed p = { 0, (const uint8_t *)rbs, rows, n, (rows + RB - 1) / RB, ng, PK_RB_BYTES(ng), 0, 0, 0 };
    matmul_packed(out, ldo, x, &p, n, 0, rows, B);
}

void k_matmul_q8_packed_sl(float *out, int ldo, QBuf x, const void *rbs, int n, int g0, int ngs,
                           int rows, int B, int gs, int acc) {
    if (gs != RB || B > MAX_BV) { plat_printf("k_matmul_q8_packed_sl: gs %d B %d unsupported\n", gs, B); plat_exit(3); }
    Packed p = { 0, (const uint8_t *)rbs, rows, n, (rows + RB - 1) / RB, ngs, PK_RB_BYTES(ngs), g0, n / gs, acc };
    matmul_packed(out, ldo, x, &p, n, 0, rows, B);
}

void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    const Packed *p = find_packed(w.q);
    // VME_MIN_B: smallest batch that uses VME (default 1: VME for every batch;
    // set 2 to keep the RVV GEMV for B == 1).
    if (!p || gs != RB || r0 % RB || B > MAX_BV) {
        matmul_scalar(out, ldo, x, w, n, r0, r1, B, gs);
        return;
    }
    matmul_packed(out, ldo, x, p, n, r0, r1, B);
}
