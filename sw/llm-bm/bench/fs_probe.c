// FireSim hang probe: run each forward-pass kernel once on small synthetic
// data (tiny shapes: dim 64, hidden 192, 4 heads, gs 32), printing a marker
// before and after each, so a metasim/FPGA hang is pinned to one kernel.
// Small ELF (no model blob) so TSI loading is quick.
//   PROBE <n> <name> begin
//   PROBE <n> <name> end <cycles> <checksum>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "kernels.h"
#include "kernels_pack.h"

#define DIM 64
#define HID 192
#define NH 4
#define HS (DIM / NH)
#define GS 32
#define S 8
#define B 1

#include <stdlib.h>
void plat_exit(int c) { exit(c); }
static inline uint64_t cyc(void) { uint64_t c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }

static int8_t emb_q[16 * DIM];
static float emb_s[16 * DIM / GS];
static float x[B * DIM], xb[B * DIM], w_rms[DIM];
static float q[B * DIM], k[B * DIM], v[B * DIM];
static float hb[B * HID], hb2[B * HID];
static int8_t xq_q[B * HID];
static float xq_s[B * HID / GS];
static float kc[B * S * DIM], vc[B * S * DIM], att[B * NH * S];
static uint8_t pk[2 * BLOB_PK_RB_BYTES(DIM / GS)] __attribute__((aligned(256)));

static uint32_t sum(const void *p, size_t n) {
    const uint8_t *b = p; uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}

static int step;
#define RUN(name, buf, bytes, call) do { \
    printf("PROBE %d %s begin\n", step, name); \
    uint64_t t0 = cyc(); call; uint64_t dt = cyc() - t0; \
    printf("PROBE %d %s end %lu %08x\n", step, name, (unsigned long)dt, sum(buf, bytes)); \
    step++; } while (0)

int main(void) {
    printf("PROBE start\n");
    uint32_t r = 1;
    for (size_t i = 0; i < sizeof emb_q; i++) { r = r * 1103515245u + 12345u; emb_q[i] = (int8_t)(r >> 16); }
    for (size_t i = 0; i < sizeof emb_s / 4; i++) emb_s[i] = 0.01f + 0.001f * (float)i;
    for (int i = 0; i < DIM; i++) w_rms[i] = 1.0f + 0.01f * (float)i;
    for (size_t i = 0; i < sizeof pk; i++) { r = r * 1103515245u + 12345u; pk[i] = (uint8_t)(r >> 16); }
    // scale fields: small finite floats
    for (int rb = 0; rb < 2; rb++) {
        float *s = (float *)(pk + rb * BLOB_PK_RB_BYTES(DIM / GS) + (DIM / GS) * 1024);
        for (int i = 0; i < (DIM / GS) * 32; i++) s[i] = 0.002f;
    }
    printf("PROBE init done\n");
    QView emb = { emb_q, emb_s };
    QBuf xq = { xq_q, xq_s };
    RUN("embed", x, sizeof x, k_embed(x, emb, 3, DIM, GS));
    RUN("rmsnorm", xb, sizeof xb, k_rmsnorm(xb, x, w_rms, DIM, DIM, B));
    RUN("quantize", xq_q, DIM, k_quantize_q8(xq, xb, DIM, DIM, B, GS));
    RUN("matmul_packed", q, sizeof q, k_matmul_q8_packed(q, DIM, xq, pk, DIM, DIM, B, GS));
    memcpy(k, q, sizeof k); memcpy(v, xb, sizeof v);
    RUN("rope", q, sizeof q, k_rope(q, DIM, k, DIM, DIM, DIM, HS, 2, B));
    for (int p = 0; p < 3; p++) k_kv_store(kc, vc, k, v, p, S, DIM, B);
    RUN("kv_store", kc, sizeof kc, k_kv_store(kc, vc, k, v, 3, S, DIM, B));
    RUN("attention", xb, sizeof xb, k_attention(xb, DIM, q, DIM, kc, vc, S, att, 3, NH, 1, HS, DIM, 0, NH, B));
    RUN("residual", x, sizeof x, k_residual_add(x, xb, DIM, DIM, B));
    for (int i = 0; i < HID; i++) { hb[i] = 0.01f * (float)(i - 90); hb2[i] = 1.0f - 0.005f * (float)i; }
    RUN("swiglu", hb, sizeof hb, k_swiglu(hb, hb2, HID, HID, B));
    RUN("quantize_hid", xq_q, HID, k_quantize_q8(xq, hb, HID, HID, B, GS));
    int am = -1;
    RUN("argmax", &am, sizeof am, am = k_argmax(hb, HID));
    printf("PROBE done\n");
    return 0;
}
