# Evaluation: simulator fidelity and performance

Reproduces the paper's §Evaluation numbers (setup, fidelity, performance), Table link-model, Table sim-scaling,
Fig. rtt-latency and Fig. sim-speed, plus the D2D pull microbenchmarks that the MoE case study's cost model uses.

```
make check     # T0: parse raw/ into */results/, write claims.tsv, draw figures/out/{rtt-latency,sim-speed}.pdf
make elfs      # T1: rebuild the benchmark ELFs and check them against the binaries that ran (env/TOOLCHAIN.md)
```

| Directory | What | CLAIMS.md rows | Platform |
|---|---|---|---|
| [`ucie-link-model/`](ucie-link-model) | PHY-less UCIe link model (rate limit + 83-cycle latency + 32-entry TX queue) against the full UCIe controller + PHY model | `eval.link_latency`, `eval.linkmodel.*` | Chipyard VCS RTL simulation, 2 chips |
| [`rtt/`](rtt) | remote-load round trip vs `+d2d_latency` at 1/2/4 hops | `eval.rtt.*` | F2, 8-chiplet ring |
| [`sim-speed/`](sim-speed) | simulated MHz vs link latency (1 chiplet) and vs chiplet count (L = 83) | `eval.speed.*` | F2, f2.12xlarge and f2.48xlarge |
| [`d2d-pull/`](d2d-pull) | copy-engine bulk pulls from peers: rate by hops, chunk size, link latency, HBM queue depth; owner-side cost; request/grant round trip | used by `moe-balance/` (`moe.pull_rate`) | F2, 8-chiplet ring |

## Hardware

All F2 runs use one bitstream: **`agfi-0f2093c132824f011`** (HWDB `f2_iris_study_16mb_m7n8p3_fix_q8`), the study
chiplet `IrisStudy16MBWideMemMP128Dram6GN8P3FireSimConfig` (see `hw/`): Shuttle + Saturn + int8 OPU, Rocket +
mempress copy engine, 16 MiB scratchpad, 6 GiB HBM2 FASED model, three UCIe ports. Unused ports are in loopback.
The FASED transaction queue is a runtime setting: q8 (`hbm2-FRFCFS-2000-OP-REFSB-1ch.conf`) unless a run name says
q32. Exact plusargs are in each run's uartlog (`command line for program 0`) and in the runtime YAMLs under
`*/raw/scripts/`.

The UCIe link-model comparison is an RTL simulation and uses different, two-chip Rocket/Saturn configs
(`ucie-link-model/README.md`).

## Notes on specific claims

- **840 kHz and 8.7 MHz** (`sim-speed`) come from the complete 2026-11-17 single-chip sweep (0.839 and 8.698 MHz), which
  is also what Fig. sim-speed plots. A first session on 2026-11-16 measured L = 83 and 3072 at 0.829 and 8.753 MHz.
- **Table sim-scaling's 1-chiplet entry (0.79 MHz)** differs from Fig. sim-speed's L = 83 point (0.84 MHz): same ELF,
  but the table's runs all share one f2.48xlarge host while the figure's ran on an f2.12xlarge.
- **"Within 2% / below 6%"** are the largest |error| over the non-concurrent and the both-chips rows of Table
  link-model (1.57% and 5.86%), rounded up.
- **The link-model table's Saturn DMA rows are transcribed**, not parsed: their logs were not kept
  (`ucie-link-model/raw/dma-transcribed.csv`). The Rocket rows and the 83-cycle latency are parsed from the logs.
- **Bench MHz** excludes FireSim start-up and the staggered node launch, which FireSim's own end-of-run summary includes
  (it under-reports by up to 10% at large L). See `sim-speed/raw/*/NOTES.md`.

Each `raw/` directory keeps the original experiment notes (`NOTES.md`). They were written during the study and may
refer to paths in the development repositories; `PROVENANCE.md` maps those.
