# M6 F2 hang: diagnostic wave 3 (2026-11-10)

ELFs: `llm-bm/build-fpga/m6-diag3` (MANIFEST.txt). All on q32 D1 (agfi-03368b7c40f7f38c6), 20b-L13 (full attention, pos 2048..2064).

| job | staging | kernels | attention | result |
|---|---|---|---|---|
| e1-unstaged | none | vme | yes | hung entering pos 2058 (point 1; point 0 passed) |
| e2-unstaged-b4 | none | vme | yes, B=4 | hung entering 2055 |
| e3-attnonly-stg | mempress | vme | only | hung at 2058 (H1WD stage 3, no H0IPI) |
| e4-attnonly-unstg | none | vme | only | hung entering 2055 |
| e5-rvv-stg | mempress | rvv (no VME) | yes | hung at 2057 |
| e6-noattn-stg | mempress | vme | **no** (router + expert) | DONE, 12 points, 204 steps |
| e7-memcpy-stg | Rocket copies | vme | yes | hung at 2057 |
| e8-rvv-unstaged | none | rvv | yes | hung entering 2058 |

Conclusion: the hang needs only long full attention. Staging, mempress, VME: none required. Sliding attention
(T = 128) never hung in any wave; full attention only hangs at T >~ 2054. One kv head's K is 64 x T x 4 B = 512 KiB
at T = 2048, the study L2 (512 KiB, 4-way, 4 banks): past that the kv_mul = 8 q heads that share it thrash the L2,
and the SoC deadlocks (hart 0 stuck on a memory access; it takes no CLINT IPI). An RTL-level issue for M7.
Workaround (fix 3, `llm-bm/build-fpga/m6-attnfix3`): attention tiled over T (512), each tile serving all heads of
a kv group; bit-identical. Fixes 1-2 (no score reload, aligned rows, full-VL chunks) only moved the hang.
