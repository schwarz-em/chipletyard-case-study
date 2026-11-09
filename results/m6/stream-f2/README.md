# M6 test 1: HBM stream on F2 (2026-11-09), plans/M6-first-tests.md

Run by firesim-aws:
- Single node, D2D links in loopback, +d2d_latency=3072 +fesvr-step-size=3072, f2.12xlarge per image.
- ELFs: llm-bm/build-fpga/m6-stream (bench/dma_paths.c -DDRAM_ONLY). The 256 KiB ELF is byte-identical to the metasim one.

Cycles; B/cycle in parentheses.

| Image | Copy | dram->spad | spad->dram |
|---|---|---|---|
| 16mb_m6 agfi-029f42fd1d83d4985, q32 conf | 256 KiB | 19142 (13.69) | 19057 (13.75) |
| | 1 MiB | 76352 (13.73) | 76691 (13.67) |
| 8mb_m6 agfi-0ab77748328b27ec7, q32 conf | both | identical to 16mb_m6 | |
| 16mb_cg agfi-0a4deb5e608cce3ac, 1ch conf | 256 KiB | 61083 (4.29) | 61866 (4.23) |
| | 1 MiB | 248922 (4.21) | 249631 (4.20) |

- All runs PASS.
- m6 is cycle-exact with metasim variant I.
- _cg is 1.5–3.2% slower than metasim's baseline (59191 / 60963). That is the first F2 measurement of the M3–M5 HBM path: about 4.2 B/cycle, not 4.4.
- The m6 HBM stream is 3.26× the _cg one on F2.
