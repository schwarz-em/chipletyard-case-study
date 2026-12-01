# Case study 1: GPT-OSS-20B decode on eight chiplets (FireSim, AWS F2)

The full GPT-OSS-20B model (24 layers, 32 experts with top-4 routing) decodes 40 tokens at batch size 1 on eight
copies of the ML accelerator chiplet, connected in a UCIe ring and simulated cycle-exactly on the eight FPGAs of one
f2.48xlarge.

- **Correct output.** All 40 tokens match Hugging Face fp32 greedy decoding (`MATCH 40 40` on every chip). The hidden
  state after the last layer is bit-identical on all chips at every step. The decoded text is in `results/answer.txt`.
- **169.1 M cycles per token** on rank 0, the critical path. All weights stream from HBM: the scratchpad holds no weights.

## Paper claims produced here

`make check` (T0) regenerates `results/` from `raw/` and writes `results/claims.tsv`. `scripts/claims.py`
computes every value below from the uartlogs.

| CLAIMS.md | Value | Computed from (rank 0 = `raw/chat1/model-c1.uartlog`) |
|---|---|---|
| `gos.tokens` | 40 | `TOTAL` line |
| `gos.image_gb` | 4.2 | `[loadmem] binary done: 4224729088 B`: the largest image (ranks 0-1). Ranks 2-7 are 3.99 GB |
| `gos.preload_min` | 10 | `[loadmem] ... in 578.6 s` (slowest chip; the eight chips load in parallel) |
| `gos.cycles_per_token_m` | 169.1 | mean of the 40 `STEP` lines |
| `gos.wall_per_token_min` | 4.3 | cycles per token ÷ FireSim effective target frequency |
| `gos.sim_mhz` | 0.66 | FireSim `Effective Target Frequency: 659.233 KHz` |
| `gos.total_cycles_b` | 6.95 | FireSim `PASSED after 6949171184 cycles` |
| `gos.wall_hours` | 2.9 | FireSim `Wallclock Time Elapsed: 10541.3 s`. This excludes the image preload. From the `Script started` to `Script done` stamps, the whole run took 3.09 h |
| `gos.phases` | Table tab:gptoss-phases | `PHASE` totals ÷ 40. B/cycle = rank 0's packed Q8_0 weight bytes per token ÷ phase cycles |

### Known differences from the paper's phases table

`results/gos.phases.txt` is computed from the logs at full precision. The paper's table, transcribed in
`expected/gos.phases.txt`, differs in four cells:

| Row | Paper | Logs | Cause |
|---|---|---|---|
| Classifier + argmax, B/cycle | 3.96 | 3.95 | the paper divided rounded values (81.5 MB / 20.6 M); 81,492,480 B / 20,610,832 cycles = 3.954 |
| QKV projection, B/cycle | 3.77 | 3.76 | likewise: 49.8 / 13.2 vs 49,766,400 / 13,227,615 = 3.762 |
| Output projection, B/cycle | 4.19 | 4.20 | likewise: 39.8 / 9.5 vs 39,813,120 / 9,485,165 = 4.197 |
| Other (attention, router, norm, RoPE), M cycles | 3.3 | 3.2 | the paper summed the rounded sub-phases (1.6 + 0.8 + 0.5 + 0.4); 1.550 + 0.843 + 0.456 + 0.380 = 3.229 |

## Setup

| | |
|---|---|
| Model | GPT-OSS-20B: 24 layers, alternating sliding and full attention; 32 experts, top-4; hidden 2880; vocabulary 201,088 |
| Weights | Q8_0: int8 weights with one fp32 scale per 32 weights (`models/gpt-oss/pack_gptoss.py`) |
| Prompt | the Harmony chat prompt "Explain in two sentences why the sky is blue." at low reasoning effort, 76 tokens. Its KV cache comes from HF and is not timed |
| Decode | 40 tokens, B = 1, free-running greedy |
| Parallelism | Megatron tensor parallelism, TP = 8 (described below) |
| Topology | 8-chip ring: port 1 of chip i connects to port 0 of chip i+1; port 2 is in loopback |
| Link | UCIe D2D bridge, `+d2d_latency=83` |
| HBM | FASED HBM2 FR-FCFS, one channel, 8-entry transaction queue (`configs/firesim/hbm2-FRFCFS-2000-OP-REFSB-1ch.conf`) |
| Copy engine | not used: hart 0 reads weights straight from DRAM through the L2-bypass alias |

How the model is split (TP = 8):
- **Attention:** each chip has 8 query heads and 1 KV head. `wo` is split by input columns and followed by an all-reduce.
- **Router:** replicated on every chip.
- **Experts:** the intermediate dimension (90 groups of 32) is split across chips. Ranks 0-1 get 12 groups each; ranks 2-7 get 11. `gate_up` is split by output rows, `down` by input columns, and an all-reduce follows.
- **Embedding:** replicated.
- **Classifier:** split by vocabulary (25,152 rows on rank 0), followed by a ring argmax.

## Hardware

| | |
|---|---|
| Chipyard config | `IrisStudy16MBWideMemMP128Dram6GN8P3FireSimConfig` at chipyard `study/iris-m7-n8` @ `a9c51f6b`. Copies are in `configs/chipyard/`; `hw/` has the commit |
| Platform config | `WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseF2PCIMConfig`, 35 MHz, `TIMING` build strategy |
| Build recipe / hwdb | `configs/firesim/config_build_recipes-entry.yaml`, `config_hwdb-entry.yaml` |
| AGFI | **`agfi-05fc7570d267529a7`**, the original N8P3 image (HWDB `f2_iris_study_16mb_m7n8p3_q8`) |
| FireSim | `sims/firesim` @ `8c002111`. It adds per-slot `simulation_inputs` and the `+loadmem-bin` image preload |

This image predates the Saturn and Shuttle fixes in the later image `agfi-0f2093c132824f011`. The run has two
guards: activation quantization uses scalar absmax (`-DQUANT_SCALAR_ABSMAX`), and `workload/check_vfmv.py` rejects
any live `vfmv.f.s`.

**Cross-check on the fixed image.** `raw/chat1-q32` is a rerun on `agfi-0f2093c132824f011` with a 32-entry HBM queue
(`configs/firesim/hbm2-FRFCFS-2000-OP-REFSB-1ch-q32.conf`); everything else is the same. Its parse is in `results-q32/`:
- tokens identical to the q8 run;
- mean 169,080,910 cycles per token, versus 169,081,423 for q8 (−0.0003%).

## Running each level

| Level | Command | Notes |
|---|---|---|
| T0 | `make check` | parses both runs and checks the raw logs against their SHA256SUMS |
| T1, ELFs | `make workload` (`workload/build.sh`) | rebuilds `model-c{1..8}.riscv` from `sw/llm-bm` with GCC 16 (`env/TOOLCHAIN.md`) and checks them against `workload/SHA256SUMS`; verified bit-identical |
| T1, images | `models/gpt-oss/README.md` | eight images of 4.0-4.2 GB, `20b-chat1-tp8-r{0..7}.img`; SHA-256s are in `workload/SHA256SUMS` |
| T2 | `configs/firesim/` | see below |

T2 setup:
1. Copy the 8 ELFs to `deploy/iris-bins-m7model/` and the 8 images to `deploy/workloads/iris-m7-model/`.
2. Install `configs/firesim/iris-m7-model.json`, the hwdb entry and `config_runtime_m7-model.yaml`.
3. Run `CHIPYARD=<checkout> configs/firesim/iris-run-keep-m7n8.sh iris-configs/config_runtime_m7-model.yaml m7-model`.
4. Terminate the run farm afterwards.

`configs/firesim/reaper-model.sh` runs on the F2 host and kills all eight slots if any chip prints a watchdog line
or stays silent for 45 minutes. It did not fire in either run.

## Files

| | |
|---|---|
| `raw/chat1/model-c{1..8}.uartlog` | the paper's run, one FireSim uartlog per chip (node k-1 = rank k-1) |
| `raw/chat1-q32/` | the fixed-image, 32-entry-queue rerun |
| `scripts/parse_e2e.py` | uartlogs → `tokens.csv`, `layers.csv`, `phases.csv`, `collectives.csv`, `summary.json`, `answer.txt`. With `models/gpt-oss/gpt-oss-20b` present it re-decodes the answer; otherwise it keeps the committed `answer.txt` |
| `scripts/claims.py` | `results/claims.tsv`, `results/gos.phases.txt` |
| `workload/` | `build.sh`, `MANIFEST.txt` (as recorded at build time), `SHA256SUMS` (ELFs and images), `check_vfmv.py` |
| `configs/` | the Chipyard and FireSim configs as run |

The per-step log lines (`XH`, `TOK`, `LCYC`, `COLL`, `STEP`, `PHASE`, `TOTAL`, `MATCH`) are documented at the top
of `sw/llm-bm/src/gptoss_model.c` and in `scripts/parse_e2e.py`.
