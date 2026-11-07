// VME (Xsfmm v0.6.6 subset) batched matmul for B >= 2 (plans/M3.md K2).
// KERNELS=vme only; B == 1 uses the RVV GEMV (k_matmul_q8_rvv).
//
// Mapping, per 32-row weight block rb and quantization group g (32 columns):
//   C[m][n] += sum_k A[k][m] * B[k][n], k = 0..31 in 8 sf.mm steps of tk = 4
//   m = sequence b (tm = B), n = weight row in the block (tn = rows <= 32)
//   A[k][b] = x_b[g*32 + k]   activations, transposed once per call into xT
//   B[k][r] = W[rb*32 + r][g*32 + k]   = the packed block (kernels_pack.h)
// Both operands are signed int8 (sf.mm.s.s). Each tile row C[b][*] is read out
// with a row-pattern move (column-pattern reads fail in RTL on the study
// config, plans/M3.md Risks), and the fused epilogue
//   out_b[rows] += float(C[b][rows]) * (ws[rows, g] * xs[b, g])
// runs on the RVV unit, as in the GEMV.
#include <riscv_vector.h>
#include <string.h>
#include "kernels_pack.h"
#include "vme.h"
#include "platform.h"
#include "par.h"

#define TE 32
#define MAX_N 4096                      // columns (dim or hidden_dim)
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

// Per-hart scratch (par.c may run this on harts 0 and 1 at once).
static int8_t xT_h[2][MAX_N * TE];      // [k][b], each row TE bytes (zero past B)
static int32_t tbuf_h[2][MAX_BV * TE];  // one block's tile, read out row by row

// sf.mm.s.s needs A's sign in rd bit 0 (VME_MTB) and B's via vtype.altfmt.
static inline void vme_cfg_mm(size_t tn, size_t tm) {
    vme_vsettnt_e8w4_alt(tn);
    vme_vsettm(tm);
    vme_vsettk(4);
}

// One k-chunk of 4: rows k..k+3 of A (xT) and of B (packed block), then sf.mm.
// Assumes matrix mode is already configured (vl = tn = TE, tm, tk = 4): loads
// don't change the matrix config, so a full-width block needs no per-step
// reconfiguration (as in Saturn's vme_gemm_2x2).
static inline void vme_k4_cfgd(const int8_t *a, const int8_t *b) {
    asm volatile(
        "vle8.v v0,  (%0)\n"
        "vle8.v v2,  (%1)\n"
        "vle8.v v4,  (%2)\n"
        "vle8.v v6,  (%3)\n"
        "vle8.v v16, (%4)\n"
        "vle8.v v18, (%5)\n"
        "vle8.v v20, (%6)\n"
        "vle8.v v22, (%7)\n"
        :
        : "r"(a), "r"(a + TE), "r"(a + 2 * TE), "r"(a + 3 * TE),
          "r"(b), "r"(b + RB), "r"(b + 2 * RB), "r"(b + 3 * RB)
        : "memory", "v0", "v2", "v4", "v6", "v16", "v18", "v20", "v22");
    VME_MM_S_S(0, 0, 16);
}

// Partial block (tn < TE): the loads need vl = TE but sf.mm needs tn, so
// reconfigure around each step (Saturn's vme_gemm_tiled does the same).
static inline void vme_k4(const int8_t *a, const int8_t *b, size_t tn, size_t tm) {
    vme_vsettnt_e8w4_alt(TE);           // vl = TE for the row loads
    asm volatile(
        "vle8.v v0,  (%0)\n"
        "vle8.v v2,  (%1)\n"
        "vle8.v v4,  (%2)\n"
        "vle8.v v6,  (%3)\n"
        "vle8.v v16, (%4)\n"
        "vle8.v v18, (%5)\n"
        "vle8.v v20, (%6)\n"
        "vle8.v v22, (%7)\n"
        :
        : "r"(a), "r"(a + TE), "r"(a + 2 * TE), "r"(a + 3 * TE),
          "r"(b), "r"(b + RB), "r"(b + 2 * RB), "r"(b + 3 * RB)
        : "memory", "v0", "v2", "v4", "v6", "v16", "v18", "v20", "v22");
    vme_cfg_mm(tn, tm);
    VME_MM_S_S(0, 0, 16);
}

void k_matmul_q8(float *out, int ldo, QBuf x, QView w, int n, int r0, int r1, int B, int gs) {
    const Packed *p = find_packed(w.q);
    // VME_MIN_B: smallest batch that uses VME (default 1: VME for every batch;
    // set 2 to keep the RVV GEMV for B == 1). kernel_rates measures both.
#ifndef VME_MIN_B
#define VME_MIN_B 1
#endif
    if (B < VME_MIN_B) { k_matmul_q8_rvv(out, ldo, x, w, n, r0, r1, B, gs); return; }
    if (!p || gs != RB || r0 % RB || B > MAX_BV || n > MAX_N) {
        matmul_scalar(out, ldo, x, w, n, r0, r1, B, gs);
        return;
    }
    const int ng = p->ng;
    int8_t *xT = xT_h[par_hart() & 1];
    int32_t *tbuf = tbuf_h[par_hart() & 1];
    // A operand: transpose the B quantized activation vectors to [k][b].
    memset(xT, 0, (size_t)n * TE);
    for (int b = 0; b < B; b++)
        for (int k = 0; k < n; k++) xT[k * TE + b] = x.q[(long)b * n + k];

    for (int rb = r0 / RB; rb * RB < r1; rb++) {
        int rows = r1 - rb * RB;
        if (rows > RB) rows = RB;
        size_t vl = __riscv_vsetvl_e32m4(rows);
        for (int b = 0; b < B; b++)
            __riscv_vse32_v_f32m4(out + (long)b * ldo + rb * RB, __riscv_vfmv_v_f_f32m4(0.0f, vl), vl);
        for (int g = 0; g < ng; g++) {
            const int8_t *wb = p->q + ((size_t)rb * ng + g) * RB * RB;
            const int8_t *xa = xT + (size_t)g * RB * TE;
            vme_cfg_mm(rows, B);
            VME_VTZERO(0);
            if (rows == TE) {
                for (int k = 0; k < RB; k += 4) vme_k4_cfgd(xa + k * TE, wb + k * RB);
            } else {
                for (int k = 0; k < RB; k += 4) vme_k4(xa + k * TE, wb + k * RB, rows, B);
            }
            // read out C[b][0..rows) for each sequence
            vme_vsettnt_e32w1(rows);
            for (int b = 0; b < B; b++) {
                VME_VTMV_V_T(16, vme_tss(0, VME_TSS_ROW, b));
                asm volatile("vse32.v v16, (%0)" : : "r"(tbuf + b * TE) : "memory", "v16");
            }
            // fused epilogue on the RVV unit
            vl = __riscv_vsetvl_e32m4(rows);
            vfloat32m4_t ws = __riscv_vle32_v_f32m4(p->s + ((size_t)rb * ng + g) * RB, vl);
            for (int b = 0; b < B; b++) {
                float *o = out + (long)b * ldo + rb * RB;
                vfloat32m4_t f = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(tbuf + b * TE, vl), vl);
                vfloat32m4_t s = __riscv_vfmul_vf_f32m4(ws, x.s[(long)b * ng + g], vl);
                __riscv_vse32_v_f32m4(o, __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(o, vl), f, s, vl), vl);
            }
        }
    }
    VME_VTDISCARD();
}
