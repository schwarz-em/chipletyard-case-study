# Case study 3: MoE hot-expert load balancing (paper §Case studies, "Mixture-of-Experts Load Balancing")

In GPT-OSS-20B decode, a few "hot" experts take most tokens, so the chiplet that owns them sets the MoE step time.
A ring neighbour can pull a slice of a hot expert's weights over the D2D link and compute it. Whether that pays,
and how much to offload, depends on the copy engine's pull rate relative to the expert kernel's weight
consumption. The pull rate falls with link latency because the copy engine has a limited number of requests
in flight. Three planners pick the schedule:
- an analytic-model planner: 16 B/cycle link plus 2L per hop;
- an RTL-calibrated planner: the measured FPGA microbenchmarks;
- a link-blind planner.

Every schedule runs on 8 chiplets on AWS F2 at L = 83, 160 and 300 cycles.

Full write-up: [`docs/WRITEUP.md`](docs/WRITEUP.md). Development log: [`docs/dev-log.md`](docs/dev-log.md).
Plan: [`docs/LBA-plan.md`](docs/LBA-plan.md).

## Claims produced (`results/claims.tsv`, checked by `make check` at the repository root)

| CLAIMS.md row | Regenerated value | How (`scripts/claims.py`) |
|---|---|---|
| `moe.hot_share_l22` | 94.5 | share of the 16,896 Wikitext-103 tokens whose top-4 includes layer 22's expert 11 (`routing-skew/`) |
| `moe.straggler_max` | 2.0 | slowest / mean chip finish time with no balancing, mean of 12 points at L83, B = 2 (B = 4: 1.70; worst single point: 3.04) |
| `moe.points` | 12 | layers 22 / 4 / 15 × 4 decode steps |
| `moe.chunk_kib` | 32 | pull chunk (the stream record is 34,560 B: 32 KiB of int8 plus scales) |
| `moe.p2_max_err` | 7 | RTL-calibrated planner: max \|predicted / measured − 1\| of the geomean speedup over L × B = 6.46% |
| `moe.p1a_pred_L300_B2` / `moe.p1a_meas_L300_B2` | 1.53 / 0.96 | analytic planner, L300, B = 2: predicted vs measured geomean speedup (measured 0.9552) |
| `moe.pull_rate` | 10.9 / 6.1 / 3.3 | 1 MiB pull, 1 hop, L83 / 160 / 300 (`../eval/d2d-pull/raw/sizes-L*-q32`); at the 32 KiB chunk: 9.67 / 5.50 / 3.04 |
| `moe.expert_bpc` | 6.25 | staged full expert at k = 1: 27,993,600 B in 4,479,895 cycles (`raw/phase0-expert/c1.uartlog`) |
| `moe.fig_load_balance`, `moe.fig_planners` | figures/out/*.pdf | `../figures/moe.py` from `results/phase4.csv` |

`moe.hbm_queue` (32 entries) is a configuration value: `+mm_transactionQueueDepth_0=32` in `configs/plusargs-*`.

## Reproduce

| Level | Command (from `moe-balance/`) | What it checks |
|---|---|---|
| T0 | `make check` | `results/phase4.csv` regenerated from `raw/phase4run-L*/c*.uartlog` is byte-identical to the committed copy. It then writes `results/claims.tsv` and the two paper figures |
| T0 | `make figures` | also the write-up's figures (`results/figs/`) |
| T1 | `LBA_LS=32,83,160,300 python3 scripts/lba.py freeze --tag vX` | rebuilds the cost-model tables from the pull, owner and link microbenchmarks (`../eval/d2d-pull/raw`) and the expert-rate logs (`raw/phase0-expert`). Verified: `pull`, `owner`, `expert`, `link` and the source-log hashes equal `models/v3/params.json` |
| T1 | `LBA_FROZEN=models/v2 LBA_LS=32,83,160 python3 scripts/lba.py export --layers 22 4 15 --Bs 2 4 8 16 --steps 8 --out <dir>` | regenerates `plans/v4/` byte for byte (verified). `LBA_FROZEN=models/v3 LBA_LS=300 ...` regenerates `plans/v5/` byte for byte (verified) |
| T1 | `workload/build.sh` | rebuilds the 24 ELFs that ran and checks them against `workload/SHA256SUMS`. Verified: all 24 match. Needs GCC 16 (`../env/TOOLCHAIN.md`) |
| T1 | `python3 scripts/pack_lba.py --model <gpt-oss-20b> --xin <20b-all dump> --out <dir>` | the 8 per-chip data images (350 MB each, not committed); compare with `workload/IMAGES.SHA256SUMS`. Verified: all 8 match, in about 35 s on 48 cores. Needs the Hugging Face weights and a `models/gpt-oss/dump_gptoss.py` dump with `L{22,4,15}_x_in.npy` (the `20b-all` dump: 4 passages, all layers) |
| T2 | FireSim on one f2.48xlarge, AGFI `agfi-0f2093c132824f011` (hwdb `f2_iris_study_16mb_m7n8p3_fix_q8`) | 8 nodes. Node k−1 runs `moe_bal-<tag>-c<k>.riscv` with `lba-c<k>.img` preloaded by `+loadmem-bin=...@0x04000000`. The ring wiring, `+d2d_latency` and the HBM runtime settings (q32) are in `configs/plusargs-L*-node0.txt`, taken from the run logs. The runtime YAML is not in this repository yet |

The `plans/` files are build inputs: `moe_bal.c` compiles the plan header in (`MBAL_PLANS`).
The ELF tags and sweeps:

| Run | ELFs | Plans | Batch sizes | Plan-steps |
|---|---|---|---|---|
| L83 | `moe_bal-L83-c*` | `plans/v4/plans-L83.h` | 2 / 4 / 8 | 324 |
| L160 | `moe_bal-L160m-c*` | `plans/v4/plans-L160.h` | 2 / 4 | 216 |
| L300 | `moe_bal-L300m-c*` | `plans/v5/plans-L300.h` | 2 / 4 | 216 |

All three use 4 steps and 9 schedules.

## Layout

| Path | Contents |
|---|---|
| `raw/phase4run-L{83,160,300}/` | UART logs of the three F2 sweeps, 8 chips each |
| `raw/phase0-expert/` | expert-rate microbenchmark (c1: VME kernels; c5: RVV GEMV at k = 1), input to the RTL-calibrated model |
| `models/v2`, `models/v3` | the cost models frozen before the runs. Each holds `params.json` (tables, plus SHA-256 of each source log) and the `lba.py` that froze it, byte for byte |
| `plans/v4`, `plans/v5` | the executed plans: C headers plus `plans.csv` with each plan's prediction under the RTL-calibrated model |
| `scripts/lba.py` | planners and cost models (`export`, `freeze`, `predict`). This is `models/v3/lba.py` with paths moved to this layout |
| `scripts/lba_phase3.py` | logs → `results/phase4.csv` (measured vs predicted, per point and schedule) |
| `scripts/lba_figs.py` | the write-up's figures |
| `scripts/pack_lba.py` | per-chip images |
| `scripts/lba_route_stats.py` | per-step routing skew |
| `scripts/claims.py` | the CLAIMS.md rows |
| `routing-skew/` | GPT-OSS-20B routing on Wikitext-103 and on a chat prompt (the 94% claim), with its own README |
| `workload/` | ELF build script and hashes, and the data-image hashes |
| `configs/` | FireSim plusargs of node 0 for each sweep, from the logs |

## Notes

- **Expected check failures.** Of the output checks, 63 (L83) and 36 (each of L160 and L300) fail identically under every schedule. Each is one int8 rounding flip of an activation that sits within 10⁻⁵ of a rounding boundary: fp32 on the chip vs fp64 on the host. Spike reproduces them. `lba_phase3.py` prints them. They don't affect timing.
- **Neighbours only.** Concurrent multi-hop bulk pulls deadlock the 8-chip ring (`docs/dev-log.md`, LBA3c), so helpers are 1 hop away (`MAXHOP = 1`).
