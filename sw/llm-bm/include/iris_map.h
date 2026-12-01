// Iris study SoC address map, per F2 image (plans/M7.md W3).
//
//   default (D1, m6 images): scratchpad 0x5_8000_0000; off-chip chip IDs 1..4 at
//     0x8_0000_0000 * id; 4-entry router, chip-ID register at 0x4080.
//   -DIRIS_MAP_N8 (make MAP=n8; f2_iris_study_16mb_m7n8p3, chipyard IrisStudyN8):
//     scratchpad 0x4000_0000; off-chip chip IDs 1..8 at 0x4_0000_0000 * id; 8-entry
//     router, chip-ID register at 0x4100; 3 D2D ports (8-ring, or 2x4 mesh with -DD2D_MESH).
//     Shuttle's Sv39 caps paddr at 38 bits, hence the smaller window stride.
// TCM 0x7000_0000, DRAM 0x8000_0000 and the L2-bypass alias (+0x2_0000_0000) are the same.
#ifndef IRIS_MAP_H
#define IRIS_MAP_H

#ifdef IRIS_MAP_N8
#define IRIS_SPAD_BASE       0x40000000UL
#define IRIS_D2D_WINDOW      0x400000000UL
#define IRIS_ROUTER_ENTRIES  8
#define IRIS_NCHIP_MAX       8
#else
#define IRIS_SPAD_BASE       0x580000000UL
#define IRIS_D2D_WINDOW      0x800000000UL
#define IRIS_ROUTER_ENTRIES  4
#define IRIS_NCHIP_MAX       4
#endif
#define IRIS_ROUTER_MMIO     0x4000UL
#define IRIS_CHIP_ID_ADDR    (IRIS_ROUTER_MMIO + IRIS_ROUTER_ENTRIES * 32UL)   // 0x4080 / 0x4100

#endif
