# Provenance of eval/

| Here | Came from | Notes |
|---|---|---|
| `sim-speed/raw/1chip/` | study repo `results/sim-speed-1chip/raw/` (untracked; study `main` @ cbbe906 + working tree), runs 2026-11-16 and 2026-11-17 | `NOTES.md` = that directory's README; `SHA256SUMS.orig` = its checksums |
| `sim-speed/raw/nchip/` | study repo `results/sim-speed-nchip/raw/`, runs 2026-11-17 | same |
| `sim-speed/src/` | `results/sim-speed-1chip/src/` (`sim_speed.c`, run-host chain and watcher scripts) | `sim_speed.c` identical in both directories |
| `sim-speed/workload/SHA256SUMS` | `results/sim-speed-1chip/src/elfs/SHA256SUMS` | the ELF that ran; `workload/build.sh` rebuilds it bit for bit |
| `rtt/raw/` | study repo `results/ucie-latency-sweep/raw/`, runs 2026-11-12 | plus `NOTES.md` (README), `analysis.md`, `SOURCES.txt`, `SHA256SUMS.orig` |
| `rtt/workload/SHA256SUMS`, `v1/` | `results/ucie-latency-sweep/src/elfs/` | source = `sw/llm-bm/bench/d2d_lat.c` (identical to the sweep's `src/d2d_lat.c`); v2 ELFs rebuild bit for bit; v1 (raw/L83-v1 only) source not kept |
| `d2d-pull/raw/<run>/` | study repo `results/d2dpull/<run>/`, runs 2026-11-12 and 2026-11-13 | all runs kept, original names; `NOTES.md` = README |
| `d2d-pull/workload/elfs/{pull,pullx,owner}/` | study repo `llm-bm/build-n8-{pull,pullx,owner}/bench/` | binaries in the build directory when the hops/sizes/owner runs started; not rebuildable from the final `d2d_pull.c` |
| `d2d-pull/workload/SHA256SUMS.rebuild` | hashes of `llm-bm/build-n8-{link,cycA}/bench/` | the final source rebuilds these bit for bit |
| `ucie-link-model/raw/`, `src/` | a Chipyard checkout of `chipyard-chiplet` branch `ucie-bridge` @ c19612f0 (local, not pushed), `sims/vcs/output/lat/` logs and `tests/`, with `generators/ucie` @ ac77ccf2 ("Add link latency model"); RTL runs 2026-11-01..03 on the working tree that became ac77ccf2 | `NOTES.md` / `PLAN.md` = `UCIE_LINK_MODEL_{RESULTS,PLAN}.md` (never committed there). `traffic-*.log` here have the per-instruction commit trace (`C0:` lines, ~95% of each file) removed; `SHA256SUMS.orig` hashes the unfiltered originals. The Saturn DMA logs (`dma*-*.log`, 50–60 MB each) were not copied; their table rows are transcribed (`raw/dma-transcribed.csv`) |
| `figures/eval.py` | paper repository `figures-scratchpad/sim_eval.py` (`rtt_latency`, `sim_speed`) | data now read from the parsed CSVs instead of hard-coded |
| `expected/eval.linkmodel.table.txt` | paper `Sections/eval.tex`, `tab:link-model`, converted to text | |

## Scrubbing

Run logs were edited only to remove infrastructure details: the FireSim manager's home and Chipyard paths became
`<manager-home>`, `<chipyard-manager>` and `<chipyard>`, the development checkout path became `<chipyard>`, and
run-host private IPs became `<run-host-ip>`. No measured value was changed. `SHA256SUMS.orig` files therefore hash
the unscrubbed originals.

## Not in this repository

- The RTL configs of the link-model comparison (`DualUcie1GHzConfig`, `DualUcieNoPhyModel1GHzConfig`,
  `DualUcieSaturn1GHzConfig`, `DualUcieNoPhyModelQueueSaturn1GHzConfig`, ...) live on the unpushed `ucie-bridge`
  branch; `hw/` does not pin them yet.
- The F2 bitstream's RTL commit is described in `hw/`.
