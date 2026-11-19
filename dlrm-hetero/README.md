# Case study 2: DLRM on heterogeneous chiplets

Paper: §Case studies, "Deep Learning Recommendation Model Running on Heterogeneous Chiplets"
(Table dlrm-configs, Fig. dlrm-speedup, Fig. dlrm-breakdown). CLAIMS.md rows `dlrm.*`.

## What it shows

FireSim on AWS F2 co-simulates **two different chiplets**, each built from its own Chipyard config and bitstream,
connected by the UCIe D2D bridge, running one split workload:

- **MegaBOOM chiplet** (node 0) boots Linux. Its user program gathers and pools the embedding rows out of 0.8–1.3 GB
  of int8 tables in its own DRAM, then quantizes the result to int8.
- **ML accelerator chiplet** (node 1: Shuttle + Saturn + int8 OPU) runs bare metal. Its copy engine pulls each
  batch's inputs (29–205 KB) from MegaBOOM's DRAM over the link, and it runs the dense MLPs as int8 GEMMs.

The two chips are pipelined with double buffering (batch i on the accelerator while MegaBOOM prepares i+1), so the
slower chip sets the rate. The three DeepRecSys configs put the bottleneck on different chips:

| | RM1 | RM2 | RM3 |
|---|---|---|---|
| end-to-end per batch of 64 (M cycles) | 12.41 | 92.11 | 15.33 |
| MegaBOOM alone (M cycles) | 28.9 | 144.4 | 524.6 |
| **speedup** | **2.3×** | **1.6×** | **34.2×** |
| bottleneck | MegaBOOM gather | MegaBOOM gather | accelerator (first bottom layer: 11.8 of 14.9 M) |

One batch size (64), 32 batches per config. Every F2 output (32 × 64 logits per config) is bit-identical to a Spike
run of the same accelerator firmware (`results/images/rmN-b64/spike-script.out`), and the BOOM-only runs are bit-exact
with the NumPy model of the quantized network.

`scripts/dlrm_model.py` is an analytical model of the pipeline: its parameters are fitted on part of the data and
every held-out quantity lands within 4% (`results/model.md`).

## Reproduce

| Level | Command | Needs |
|---|---|---|
| T0 | `make check` | Python 3, numpy, matplotlib |
| T1 | `make workload`; `make images` | toolchains in `env/TOOLCHAIN.md`; DeepRecSys (`third_party/fetch.sh`), ~3.1 GB disk |
| T2 | FireSim runs below | AWS F2 f2.12xlarge, the two AGFIs |
| T3 | rebuild the bitstreams | Chipyard `a9c51f6b` + `hw-patches/` (see `hw-patches/README.md`) |

**T0.** `make check` parses the six F2 runs in `raw/` into `results/runs/` (steady-state medians, batches 2–31),
refits the model into `results/model.{json,md}`, checks both against `results/reference/` (the files the paper was
written from), and writes `results/claims.tsv`, `results/dlrm.configs.txt` and the two figures
(`figures/out/dlrm-{speedup,breakdown}.pdf`).

**T1.** `workload/build.sh` rebuilds the ELFs that ran and checks them against `workload/SHA256SUMS`:

| ELF | SHA-256 | rebuilt |
|---|---|---|
| `dlrm_fw-vme.riscv` (accelerator firmware) | 391dbb1c… | bit-identical |
| `dlrm_agent-rv64.local` (BOOM agent, BOOM-only runs) | 2ece9e43… | bit-identical |
| `rdcycle` (FireMarshal overlay helper) | 9af7e3ca… | bit-identical |
| `dlrm_agent-rv64.r3` (BOOM agent, BOOM + accelerator runs) | ba3b36e0… | **no**, see Known gaps; committed in `workload/bin/` |

`make images` regenerates the data images with `scripts/dlrm_gen.py` (DeepRecSys random inputs and the
Meta/DeepRecSys weight initialization, seed 123, no training) and checks them against `results/images/SHA256SUMS`:
`boom.img` (FBGEMM 8-bit rowwise tables, index stream, dense features), `iris.img` (packed Q8_0 MLP weights),
`ref.npz` (NumPy fp32 and quantized-model outputs) and `summary.json` (committed).

**T2.** Two F2 FPGAs on one f2.12xlarge, one bitstream per node:

| node | hwdb entry | AGFI | Chipyard config | DRAM model |
|---|---|---|---|---|
| 0, MegaBOOM | `f2_hetero_megaboom_d2d` | `agfi-00f9eb667361e8f5d` | `HeteroMegaBoomD2DFireSimConfig` (MegaBoomV3, 4 GiB DDR3, UART + BlockDev, 1 UCIe port, chip ID 1) | `ddr3-FRFCFS-16G-4R-2133-OP-m0.conf` |
| 1, accelerator | `f2_iris_study_16mb_m7n8p3_fix_q8` | `agfi-0f2093c132824f011` | `IrisStudy16MBWideMemMP128Dram6GN8P3FireSimConfig` (16 MiB scratchpad, 6 GiB HBM2, 3 UCIe ports, chip ID 2) | `hbm2-FRFCFS-2000-OP-REFSB-1ch.conf` (8-entry queue) |

- **hwdb / build recipes:** `configs/firesim/hwdb_and_build_recipes.yaml`.
- **Topology:** `hetero_megaboom_iris_b3_config` (`configs/firesim/user_topology_snippet.py`, to add to FireSim's
  `deploy/runtools/user_topology.py`). The accelerator node's plusargs come from `HET_NODE1_PLUSARGS`, which must be
  set for every `firesim` command, including `terminaterunfarm`.
- **Runtime configs as run:** `configs/firesim/config_runtime/` (`…rmNr3.yaml`: BOOM + accelerator;
  `…rmNloc.yaml`: BOOM only) and the workload JSONs. `configs/firesim/het-D4r3.sh` and `het-local.sh` generated and
  launched them on the FireSim manager. They are kept as run, so they refer to manager-side directories
  (`~/chipyard-iris-m7n8fix`, `~/d4-files`).
- **Link latency switch:** both nodes boot with `+d2d_latency=3071` and switch to the calibrated 83 cycles at target
  cycle 3,378,100,000 (`+d2d_latency_switch=3378100000:83`, a driver patch in `hw-patches/`). Linux boot takes about
  1.6 G cycles and nothing crosses the link before the switch, so the run stays cycle-exact while the boot runs
  about 6× faster. MegaBOOM's agent busy-spins on `rdcycle` until the gate (switch + 1 M, `/dlrm/gate`) before
  touching the link.
- **Preload:** `+loadmem-bin=*-rmN-boom.img@0x90000000` (PA 0x1_1000_0000, above Linux `mem=2304M`) and
  `*-rmN-iris.img@0x4000000` (PA 0x8400_0000), loaded at about 9.3 MB/s before the target starts, so they cost no
  target cycles.

**FireMarshal image** (MegaBOOM's Linux; `configs/marshal/`): `dlrm-d4r3.json` (br-base) with
`dlrm-d4r3/linux.kfrag` and `run-d4.sh`, built by `d4r3-marshal-build.sh`. The overlay is `configs/overlay/dlrm/`
(`run-dlrm.sh`) plus `dlrm_agent-rv64.r3` (as `/dlrm/dlrm_agent-rv64`), the three `rmN-iris.img`, `/rdcycle`, and
`/dlrm/gate` (`configs/marshal/dlrm-d4r3/gate`); `dlrm-d4r3/SHA256SUMS` lists the staged files. The kernel is
built with `kernel-scounteren.patch` (S-mode `scounteren = 0x7`), because br-base otherwise traps user `rdcycle`.
`dlrm-local.json` / `local-marshal-build.sh` / `configs/overlay-local/` are the BOOM-only image.

## Files

| Path | What |
|---|---|
| `src/boom/dlrm_agent.c` | MegaBOOM Linux agent: `/dev/mem`-maps the image, gather + pool, quantize, two-slot mailbox to the accelerator; `-L` runs the BOOM-only baseline |
| `src/iris/dlrm_fw.c`, `Makefile` | accelerator firmware: hart 1 drives the copy-engine pulls, hart 0 runs the MLPs on `sw/llm-bm`'s VME int8 kernels and writes the logits back |
| `src/common/dlrm_mbox.h` | mailbox layout shared by both sides |
| `src/boom/imgcheck.c`, `rdcycle.c` | image checksum tool; `CYC <label> <rdcycle>` marker |
| `scripts/collect_dlrm.py`, `uartlog.py` | uartlogs → per-run tables (`results/runs/`) |
| `scripts/dlrm_model.py` | analytical model, fits and predictions (`results/model.*`) |
| `scripts/claims.py`, `verify.py` | CLAIMS.md rows; regression against `results/reference/` |
| `scripts/dlrm_gen.py`, `dlrm_check.py` | T1: data/weight images; output check against Spike golden and NumPy |
| `scripts/scrub_raw.py` | how the manager logs in `raw/` were scrubbed (AWS resource IDs, private IPs) |
| `configs/deeprecsys/` | DeepRecSys RM1–RM3 configs (MIT, copied from the upstream repository) |
| `raw/rmN-r3/`, `raw/rmN-local/` | the six final F2 runs: per-node `uartlog`, `memory_stats0.csv`, `heartbeat.csv`, `HW_CFG_SUMMARY`, `sim-run.sh`, plus the manager-side run logs |
| `hw-patches/` | RTL and bridge-driver patch for the MegaBOOM chiplet (moves to `hw/`) |

## Known gaps

- **Paper text, boot latency:** the paper says MegaBOOM boots Linux "with a link latency of 3072 cycles"; the runs
  used **3071** (`dlrm.boot_latency` fails until the text changes). The BOOM-only runs, which never use the link,
  ran at 3072.
- **`dlrm_agent-rv64.r3` cannot be rebuilt.** Its source was edited in place into the v3 agent, which adds a
  row-major kernel for the BOOM-only baseline (`local_setup` / `local_mlp`). The two binaries have identical symbols
  and sizes except `main`, where those functions are inlined. The r3 ELF is committed; the r3 runs also contain a
  BOOM-only pass with the older packed-layout kernel, which `dlrm_model.py` uses for RM1 (the faster kernel per
  config is the baseline).
- **The data images are not committed** (3.1 GB); they are regenerable and their SHA-256s are recorded.
- **The vendored DeepRecSys copy was a plain clone at `1383176a`** with no local edits that we know of;
  `third_party/fetch.sh` refetches it and checks the three configs.
- **Earlier runs are not included:** r1 and r2 (same accelerator firmware; a 5× slower BOOM quantizer) and their
  per-run tables; see PROVENANCE.md.
