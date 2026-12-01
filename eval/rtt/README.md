# Remote-load round trip vs link latency

8-chiplet ring on F2, `+d2d_latency` = 16, 32, 83, 166, 332, 664, 1328, 3072 (one run each, `raw/L<L>/`).
`sw/llm-bm/bench/d2d_lat.c` (one ELF per chip, `workload/build.sh`): chip 1 times 100 samples of
`fence; rdcycle; ld; use; rdcycle` per target and kind, then chip 2 measures back to chip 1. Kinds: `rem-tcm`
(peer TCM), `rem-dram` (fresh peer DRAM page), `rem-line` (repeated line, peer L2 hit), `rem-st` (store + fence),
plus local baselines. Targets: chip 2 and 8 (1 hop, both ports), 3 (2 hops), 5 (4 hops).

`scripts/parse_rtt.py` → `results/rtt.csv` (every `LAT` line), `results/fits.md`, `results/claims.tsv`. The paper's
fits use `rem-tcm`, minimum of 100: RTT = 2L + 35 (1 hop), 4L + 45 (2), 8L + 65 (4), zero residual at all 8 points,
so each extra hop adds exactly 2L + 10. The script asserts the slopes and zero residuals.
`raw/NOTES.md` and `raw/analysis.md` have the full tables (median fits, peer DRAM's +14-cycle mode, sim speed of
these runs). `raw/L83-v1/` is a first L = 83 run with earlier ELFs (same TCM/line/store results); not used.
