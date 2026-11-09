# M6 test-2 corruption: concurrency reproducer on F2 (2026-11-09)

Bench: `llm-bm/bench/m6_concur.c` with NCHUNKS=20000 (study af15241, build-fpga/m6-concur).
- Hart 1 runs a mempress staging ring: 41984-B chunks into 2 TCM slots.
- Hart 0 verifies every chunk and rewrites a 1 MiB cached arena.
- Every run: single node, loopback, +d2d_latency=3072 +fesvr-step-size=3072.

| Image | Source | Run | Bad chunks | Arena errors | Cycles |
|---|---|---|---|---|---|
| 16mb_m6 (agfi-029f42fd1d83d4985, q32) | DRAM | 1 | 4 (7772:8, 13077:40, 18612:16, 19967:12 words) | 0 | 1,673,155,736 |
| 16mb_m6 | DRAM | 2 | 1 (7772:8) | 0 | 1,671,735,372 |
| 16mb_m6 | spad | 1, 2 | 0 | 0 | 1,671,283,418 (both) |
| 16mb_cg (agfi-0a4deb5e608cce3ac) | DRAM | 1 | 0 | 0 | 1,686,333,084 |
| 16mb_cg | spad | 1 | 0 | 0 | 1,686,529,266 |

**Reading:**
- On m6, mempress reads from DRAM through the bypass alias sometimes return wrong data, in whole 32-B beats (bad word counts are multiples of 4).
- The pattern is partly repeatable: chunk 7772 fails in both runs, with extra random hits on top.
- The _cg image is clean, and so is the scratchpad source.
- The m6 stories15M decode failures (test 2, results/m6/sweep-f2) fit the same fault:
  - Staged runs read weights from DRAM through this path.
  - Cmax runs first copy the whole model DRAM->spad through it.
  - The hangs fit a lost or misrouted read response (a copy that never completes). That part is a hypothesis, not tested.
- Metasim (variants A/D/H/I, results/m6/e0-metasim) passes every isolated path. At about 1 bad chunk in 5000, the 200-chunk metasim version cannot rule anything out.
- Suspects, all new in m6: mempress 128 outstanding, FASED functional-model limit 128 (with the F2 PCIM host-memory path), the 32-B memory port, and the 32-entry HBM queue.
