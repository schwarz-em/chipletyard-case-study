# D2D bulk pulls (copy engine)

`sw/llm-bm/bench/d2d_pull.c` on the 8-chiplet ring: hart 1's mempress copy engine copies from a peer's cached DRAM
(`dram`), L2-bypass alias (`unc`, straight to HBM) or scratchpad (`spad`) into the local scratchpad. Variants by
compile flag: `PULL_ONLY` (pull rate by hops: `hops-*`), `+SIZES_EXT` (by chunk size: `sizes-*`), `OWNER_ONLY`
(cost to the owner's own stream: `owner-*`), `LINK_ONLY` (request/grant round trip and relay: `link-*`),
`CYCLE_ONLY` (all chips pulling around the ring at once: `cycle-*`, the ring-forwarding deadlock diagnosis).
Run names give `+d2d_latency` and the FASED queue depth (q8 if absent). `raw/NOTES.md` has the analysis.

`scripts/parse_pull.py` → `results/pull.csv` (every LOCAL/PULL line, rate = bytes / min cycles), `results/rtt.csv`,
`results/owner.csv`. The MoE case study's pull-rate table reads the 1-hop 1 MiB `unc` pulls of `sizes-L{83,160,300}-q32`.

ELFs: `workload/build.sh` rebuilds the `link` and `cycle-A` variants bit for bit; the `hops`, `sizes` and `owner`
binaries are committed in `workload/elfs/` because the benchmark source changed after those runs (see the script).
