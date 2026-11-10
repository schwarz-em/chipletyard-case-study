# Case Study Plan: On-Chip SRAM vs. Off-Chip Bandwidth for LLM Decode

Status: draft, 2026-11-03. No code written yet. Each milestone gets its own plan in `plans/M<n>.md`, and each is reviewed before any code for that milestone is written.

**Deadline: 2026-11-17.** Prioritize fast-running work. Multi-chiplet runs use F2: firesim-aws has tested the UCIe bridge FPGA<->FPGA on F2 and it works (2026-11-07). F2 FPGA<->FPGA builds need the F2-specific FPGA-to-FPGA communication PR merged; earlier builds failed without it. **The study must be multi-chiplet (user, 2026-11-07).** A single-chiplet study is not an acceptable fallback. If the full llama2.c path can't make it to multi-chiplet runs in time, fall back to a **simpler workload on multiple chiplets** instead (workload to be chosen with the user).

Scope note: area and iso-area accounting are out of scope. Results will be compared against high-level simulators, not against PD numbers.

## 1. Question and hypothesis

In a multi-chiplet system, which helps more: more on-chip SRAM, or more die-to-die (D2D) or HBM bandwidth when the workload is memory-bound LLM decode?

**Hypothesis.**
- **Weights fit in aggregate SRAM:** decode is limited by SRAM bandwidth plus the latency of small collectives. Adding off-chip bandwidth buys almost nothing.
- **Weights spill:** per-token time is roughly `max(resident_bytes / SRAM_BW, spilled_bytes / min(DRAM_BW, D2D_BW))`, assuming spilled layers are prefetched while resident layers compute. Past the knee, off-chip bandwidth helps only until it reaches the DRAM bandwidth.
- **Contention:** weight-prefetch traffic contends with KV-cache reads and inter-chiplet traffic. That contention makes the spilled regime worse than the simple max() predicts.

The deliverable is a set of measured curves, each compared against an analytical model's prediction.

## 2. Workload: llama2.c (real model, real kernel math)

- **Source:** Karpathy's `llama2.c`. Use the int8 path (`runq.c`) as the reference implementation.
- **Model:** a Llama layer (RMSNorm, RoPE, MHA/GQA, SwiGLU).
- **Checkpoints:** the TinyStories family (260K / 15M / 42M / 110M). Exact dimensions need to be verified from the checkpoint headers.
- **Precision:** int8 weights with group-wise scales, matching `runq.c`. This needs to match what the matrix unit and Saturn support (see open questions).
- **Correctness check:** with greedy (argmax) sampling, the token stream from FireSim must match a host run of the same binary logic exactly. This is the first gate before measuring anything.

### Verified model dimensions (from checkpoint headers, 2026-11-03)
| Model | dim | hidden | layers | heads / kv_heads | vocab | seq_len | params | emb/cls share | int8 bytes read/token | KV @ seq_len (fp32) |
|---|---|---|---|---|---|---|---|---|---|---|
| stories260K | 64 | 172 | 5 | 8 / 4 | 512 | 512 | 0.26M | 13% | ~0.3 MB | 0.66 MB |
| stories15M | 288 | 768 | 6 | 6 / 6 | 32000 | 256 | 15.2M | 61% | 17.1 MB (GS=32) | 3.5 MB |
| stories42M | 512 | 1376 | 8 | 8 / 8 | 32000 | 1024 | 41.7M | 39% | 46.9 MB (GS=32) | 33.5 MB |

Notes:
- All three use a shared embedding/classifier.
- The int8 bytes figure includes the Q8_0 scales: 1 float per 32 weights, so +12.5%. Both models must use GS=32 (see `plans/M0.md` Results, item 1).
- The KV cache is fp32 in `runq.c`. At full context, stories42M's KV cache is about the same size as its weights.

### Known distortions in tiny models (report these explicitly)
- **Embedding/classifier dominates.** In stories15M, the 32000x288 classifier is about 9.2M of the 15M parameters. Its GEMV is the largest weight read per token. Report results both with and without the classifier, and treat its placement as an explicit mapping choice.
- **Small d_model (288–768).** The GEMVs are small and tensor-parallel all-reduces are a few hundred bytes to a few KB. Communication will be latency-bound.
- **Report scale-free ratios** so readers can extrapolate to large models:
  - weights : SRAM
  - KV : weights
  - bytes per token : DRAM bandwidth
  - FLOPs per byte

## 3. Software port (bare metal)

Do not boot Linux. At about 3 MHz, booting takes roughly 10 or more minutes of wall clock per run.

1. Strip `runq.c` down to a bare-metal `forward()`:
   - no `mmap` and no file I/O
   - weights preloaded into DRAM
   - a static arena allocator
   - prompt token IDs hard-coded instead of running the tokenizer on-target. Detokenize on the host from the printed token IDs.
2. **Weight loading:** use FireSim's DRAM preload (loadmem) rather than loading the ELF over TSI. Pushing tens of MB over TSI at 3 MHz would dominate runtime. Verify which load path the multi-chip harness supports.
3. **Kernels:**
   - **Batch-1 decode is GEMV, not GEMM.** The existing matrix-unit GEMM kernels mostly apply to batch > 1 (and to prefill). Batch-1 GEMV runs on Saturn: an int8 dot-product reduction streaming weights from SRAM.
   - Plan for both: a Saturn GEMV path, plus the matrix-unit GEMM path when batch ≥ 4 or so.
   - Attention (QK^T, softmax, AV) and the elementwise ops (RMSNorm, RoPE, SiLU) go on Saturn.
4. **Weight placement and movement:**
   - A placement table maps each tensor to (chiplet, SRAM | DRAM).
   - Spilled tensors are streamed into an SRAM staging buffer by DMA, double-buffered one layer ahead.
   - Compute only ever reads SRAM, so the "spill cost" is exactly the DMA traffic, which is clean to account for.
   - **Software-limited capacity knob:** one bitstream with maximum SRAM, where the runtime is told to use only C bytes. This sweeps SRAM capacity without rebuilding.
5. **Multi-chiplet mapping (decode):**
   - **Primary: tensor parallel.** Split heads and MLP columns across N chiplets. Each layer needs an all-reduce or all-gather of a d_model vector over D2D.
   - **Secondary: pipeline parallel by layer.** At batch 1 this leaves bubbles, but it has less D2D traffic. It's a useful contrast for the connectivity question.
   - **KV cache:** resident in local SRAM if it fits after weights, otherwise in DRAM. This is a placement-policy knob.
6. **Instrumentation:**
   - `rdcycle` timestamps per phase (each GEMV, attention, collective, DMA wait).
   - Per-token totals, dumped over UART at the end of the run.
   - FireSim AutoCounter on the DRAM controller and on D2D link utilization, if it's available.

## 4. Hardware configuration

### 4.1 Chiplet: Iris parameters (decided)
Homogeneous chiplets, each an Iris-type SoC. The parameters below are taken from `iris/src/Iris.scala` (`IrisConfig`, iris commit `0d5ab69`):

| Block | Iris parameter |
|---|---|
| Compute tiles | 2× Shuttle, each with Saturn VLEN=256, DLEN=128, `VectorParams.opuMxParams` (OPU + MX) |
| Per-Shuttle TCM | 128 KB, 2 banks; tile beatBytes = 16 |
| DMA tile | Rocket + Saturn `dmaParams` (VLEN=256, DLEN=256), a memcpy-only vector unit |
| SBUS | 256-bit, Constellation NoC (bidirectional torus, 7 nodes), 500 MHz uncore |
| SBUS scratchpad | testchipip `WithScratchpad`, 128 KB, 2 banks at `0x5_8000_0000` |
| L2 | inclusive, 512 KB, 4 ways, 4 banks |
| D2D | chiplet router + 2× UCIe ports (16 lanes) |

- **Matrix unit datatypes.** These were checked across saturn-vectors branches:
  - `opu-fp8` (the branch Iris pins, `4956f75`): OPU int8×int8→int32, plus FP8 E4M3/E5M2 → fp32 accumulate (when `useMxOPU`). `mxParams` also adds BF16/OFP8 vector FMA.
  - `vme` (`536774b`, updated 2026-10-30): same datatypes, plus a RISC-V VME subset (Xsfmm v0.6.6 encodings), mixed E4M3/E5M2 operands, and an IREE mmt4d kernel.
  - `new_opu_integrated` (2025): int8 only.
  - `master`, `p3109`: **no OPU**.
  - **int8 weights with int32 accumulation is supported everywhere OPU exists, and it matches `runq.c`'s Q8_0 scheme. Use it.** FP8 is a possible later variant.
- **Saturn pin:** use the user's fork branch `schwa/multichip-gemm-bump` (`346ccd1c`). It pins saturn `f716212` ("success merging saturn with fp8 types"), which is on `opu-fp8` and 12 commits behind its tip. Stock `chipyard-study-1` is on saturn `master`, which has **no OPU**, so the study builds from that fork branch.
- **Existing kernels:** `tests/opu-mt-gemm/` on that branch:
  - int8 GEMM using the OPU through `bme.h` macros (`OPMVINBCAST`, `VOPACC`, `VMV_VR`), with int32 C
  - multichip variants over UCIe (Saturn DMA, mempress) and K-sweep scripts
- **Spike does not implement the OPU instructions.** No BME/OPACC symbols in the conda Spike. So Spike can verify only the scalar and standard-RVV code. OPU kernels are verified in single-chiplet RTL sim on small unit tests (VCS is fine at that size) and then in FireSim.
- **Porting Iris into Chipyard/FireSim:** the Iris FireSim config is `IrisFiresimConfig` in `ucb-bar/chipyard` @ `a583f44` (sparse copy in `third_party/chipyard-iris/`). It differs from iris `0d5ab69`: 8-B SBUS, no UCIe, and DRAM is a functional RAM behind 16-bit serial-TL with no FASED. M1 finding 13 has the table. M2 starts from it, takes the bus tweaks and UCIe from iris `0d5ab69`, and moves memory to an AXI `ExtMem` port with the HBM model. Things to decide in the HW milestone plan:
  - Drop Tacit tracing (not needed).
  - Keep the Constellation NoC, or swap it for a standard crossbar (simpler).
  - Replace the serial-TL backing memory with the FireSim HBM model.
  - Use `chipyard-chiplet`'s UCIe/router collateral.

### 4.2 Memory: HBM per chiplet
- Each chiplet has its own HBM, using the FASED `HBMModel` from `tamzidrazzaque/firesim` branch `investigation/hbm2-fixed-work` @ `d326263` (sparse copy in `third_party/hbm-firesim/`).
  - Build configs: `HBM2FRFCFS16GBDualPC` or `HBM2FRFCFS16GBQuadChannel` (`sim/midas/src/main/scala/configs/FASEDTargetConfigs.scala`).
  - Runtime timings: `sim/custom-runtime-configs/hbm2-FRFCFS-2000-OP-REFSB-5bridge.conf` (HBM2-2000, 5 single-channel instances, so it pairs with DualPC).
- **Bandwidth is 8 B/cycle per memory channel**: one AXI beat per cycle, with Iris's 8-B MBUS. The HBM bandwidth points are therefore 1 / 2 / 4 memory channels = 8 / 16 / 32 B/cycle (M1 finding 1). QuadChannel doesn't add bandwidth (one shared AXI port).
- The timings are in 1 GHz memory-clock cycles. **Iris runs at 1 GHz in FireSim** (decided 2026-11-04), as does the UCIe bridge, so no retiming is needed.
- "Off-chip BW" therefore means two separate knobs: local HBM bandwidth, and D2D bandwidth to other chiplets. No chiplet reads another chiplet's HBM in the baseline mapping.

### 4.3 FPGA mapping and sizing the SRAM ("as much as will fit")
- **One chiplet per FPGA.**
  - Local option: 5× xb10 (Corigine MimicTurbo GT, **VU19P**), which gives N ≤ 5.
  - AWS option: F2 (**VU47P**, quota 8), which gives N ≤ 8.
- **The SRAM limit is FPGA on-chip memory per chiplet.** These figures are from memory of Xilinx datasheets, so verify them:
  - VU19P: about 9.5 MB BRAM + 11 MB URAM
  - VU47P: about 9 MB BRAM + 34 MB URAM
  - The Iris SoC itself uses a few MB, since its caches, TCMs and register files map to BRAM/LUTRAM. FireSim's host-side logic also needs some.
- **Order of magnitude:** probably about 8–16 MB of scratchpad per chiplet on the xb10, and more on F2. A quick synthesis sweep of the scratchpad size answers this exactly. If the same bitstream config has to run on both platforms, the xb10 is the binding limit.
- **Model consequence:** with N = 4 and about 8–16 MB/chiplet (32–64 MB aggregate), stories15M-int8 (about 15 MB) fits comfortably and stories42M-int8 (about 42 MB) sits near the knee. That's good: the knee falls inside the hardware range, and the software capacity knob sweeps across it.
- For comparison, stock Iris has about 1 MB of on-chip SRAM (2×128 KB TCM + 128 KB scratchpad + 512 KB L2). The study chiplet is "Iris with a much bigger scratchpad."

### 4.3b D2D link: UCIe FireSim bridge (in progress, `chipyard-chiplet` branch `ucie-bridge`)
From `chipyard-chiplet/UCIE_BRIDGE_PLAN.md` and `UCIE_LINK_MODEL_RESULTS.md`:
- **`UcieLinkModel`:** no-PHY `UcieTL` plus a rate limiter (0.5 frames/cycle) plus a constant latency. It's calibrated against the PHY RTL to an **83-cycle one-way latency at 1 GHz** (44 at 500 MHz). An isolated remote load RTT is about 184–190 cycles. The model matches the RTL within about ±2% except for the concurrent-copy case (about 5.5%).
- **Latency knobs:** the `+d2d_latency` plusarg (wire/package latency, a runtime knob, so no rebuild) and `phyLatency` (a model param).
- **Cross-FPGA links (F2, firesim-aws 2026-11-07):** the current Iris AGFIs (4/8/16 MiB, `study/iris-m2-f2pcim`) are multi-FPGA capable; no rebuild is needed.
  - **What's in them:** firesim PR #1921 (bidirectional FPGA-managed PCIM streams, `BaseF2PCIMConfig`), chipyard PR #2394's bridge-driver changes, and firesim-aws's port of the D2D link driver to that stream API (chipyard-iris `42a797cc`). Both PHY-less UCIe ports go through `WithD2DLinkBridge`.
  - **Pushed 2026-11-07 (from storev, schwarz-em forks only):**
    - chipyard `study/iris-m2-f2pcim` @ `158010b7`: PR 2394 cherry-pick, D2D driver port, firesim bump.
    - firesim `study/hbm-f2pcim` @ `3c481f48`: PR 1921 merge, HBM2 1-channel conf registers.
    - chipyard `ucie-bridge-aws` @ `4c3a2225`: the 2-FPGA UCIe test branch.
    - testchipip `ucie-bridge-aws` @ `5831f1a`. That chipyard branch's `.gitmodules` still points testchipip at ucb-bar; fetch from schwarz-em/testchipip before `submodule update`.
  - **F2 synth-script fix:** `patches/aws-fpga-f2-read-synthesis-xdc.patch`, for aws-fpga-firesim-f2 `79128663`. Apply it **uncommitted** in `sims/firesim/platforms/f2/aws-fpga-firesim-f2`: the build host clones that repo at the local commit and rsyncs uncommitted files over. Without it, the URAM scratchpad lands in BRAM.
  - **How tokens travel:** FPGA -> host DMA -> named FIFO -> host DMA -> FPGA. It's cycle-exact at the bridge latency, but **all nodes must be on one host**: N=2 runs on an f2.12xlarge and N=3 on an f2.48xlarge (fits the 256-vCPU quota).
  - **Runtime setup:** `no_net_config`, one `default_hw_config`, and plusargs `+d2d_fifodir=/tmp +d2d_latency=83 +d2d_peer_<node>_<link>=<peer>:<link>`, with every unused link set to `=loopback`. The node id is the last octet of `+macaddr0` minus 2. Optional per-link latency: `+d2d_latency_<node>_<link>`.
    - N=2: `0_0=1:0 1_0=0:0`.
    - N=3 ring: `0_1=1:0 1_0=0:1 1_1=2:0 2_0=1:1 2_1=0:0 0_0=2:1`.
  - **Software:** each chip programs its chiplet-router table for the UCIe window `0x8_0000_0000-0x28_0000_0000`, as `tests/d2d-test.c` does.
  - **Tested so far:** only `UCIeFireSim4GiBDRAMConfig`, N=2 (d2d-test PASS, `agfi-0777e211d7da5f61c`). Nothing has run yet on an Iris AGFI.
- **Important for this study:** the measured Saturn DMA one-way rate is 0.18 beats/cycle. That's set by about 32 requests in flight divided by a ~175-cycle RTT, not by the 0.5 frames/cycle link limit, which never binds. So the effective D2D bandwidth today is **latency × outstanding-request limited**. For the connectivity sweep, the number of outstanding requests per link (and the number of links/DMA engines) has to be a knob alongside the link rate. Otherwise "more lanes" changes nothing, and the study mismeasures connectivity.

### 4.4 Bandwidth knobs (from cheapest to most expensive to change)

| Knob | Change mechanism | Rebuild? |
|---|---|---|
| SRAM capacity used | runtime parameter | no |
| HBM latency (timings, page policy, refresh) | HBM model runtime config (`+mm_*`) | no |
| HBM bandwidth (memory channels × 8 B/cycle) | `WithNMemoryChannels(k)`; throttling below that at runtime via tBL/tCCD is unverified (M2) | yes, unless throttling works |
| D2D wire latency | `+d2d_latency` plusarg | no |
| D2D PHY latency, link rate | `UcieLinkModelParams` | yes |
| D2D outstanding requests (DMA/TL in-flight) | RTL config | yes |
| D2D width/lanes, # links | RTL config | yes |
| # chiplets | RTL config | yes |

Design the sweep so that most points vary only the no-rebuild knobs.

### 4.5 Known D2D issue to fix first
- `ucie_bandwidth.md` noted `maxInflight = 1` on PBUS. The newer measurements (4.3b) show Saturn DMA getting about 32 requests in flight, but bulk throughput is still RTT-bound at 0.18 beats/cycle.
- Before the connectivity sweep: characterize the achieved bandwidth against in-flight depth, and make sure some config actually reaches the link-rate limit.

## 5. Experiments

Baseline sweep:
- Model ∈ {stories15M, stories42M} (int8), with and without the classifier. stories110M is dropped (deadline). stories260K is unusable with `runq.c` (hidden_dim=172 isn't a multiple of GS=64, giving silently wrong results), so stories15M is the bring-up model.
- Aggregate SRAM capacity used ∈ 4–6 points, chosen so weights/SRAM ∈ {0.5, 0.9, 1.1, 1.5, 2, 3}.
- HBM bandwidth ∈ 3 points: 1 / 2 / 4 memory channels (8 / 16 / 32 B/cycle). Preferably one 4-channel build throttled at runtime, if M2 shows that works.
- Context length ∈ {short, long} so the KV cache goes from negligible to comparable with the weights.
- Mapping ∈ {TP, PP}.
- **Chiplet count per model** (M1 finding 12). The heads must split evenly, and each chiplet's `wo` input slice must be whole GS=32 groups:
  - **stories15M:** baseline **N=3** (2 heads per chiplet, 96 = 3 groups). N=4 is a comparison point (aligned, 1.33× head imbalance). N=2 and N=6 misalign `wo` (4.5 and 1.5 groups), so they're model-only.
  - **stories42M:** baseline **N=4**, plus N=2 and N=8 (N=8 needs F2).
- Batch ∈ {1, 4, 16}, which shows where the workload stops being memory-bound and the matrix unit takes over.

Connectivity sweep (needs rebuilds, so keep it small): D2D lanes/links ∈ 2–3 points at a few selected capacity points (all-fit, at the knee, heavily spilled).

Metrics:
- tokens/s (target clock)
- time breakdown: compute, SRAM stall, DMA wait, collective
- DRAM bandwidth utilization
- D2D utilization
- deviation from the analytical model

## 6. Analytical model (build first, alongside the port)

A small Python model, with per-chiplet SRAM/DRAM/D2D bandwidths and latencies as inputs. For each tensor it computes bytes moved per token and where they come from. It predicts per-token time under (i) no overlap and (ii) perfect overlap.

It serves three purposes:
- choose sweep points around the knee
- sanity-check the measurements
- extrapolate to 7B-class models, where FireSim can't go

## 7. Simulation budget (rough)

- **stories15M int8:** about 15 MB read per token.
  - All in SRAM across 4 chiplets at about 64 B/cycle each: about 60K cycles/token, which is about 20 ms wall time at 3 MHz.
  - Heavily spilled at about 16 B/cycle of DRAM per chiplet: about 250K cycles/token, about 80 ms wall time.
- **A run of about 64 generated tokens** takes seconds to tens of seconds of decode, plus setup (preload and initial SRAM fill).
- **Conclusion:** the dominant costs are bitstream builds and FireSim infrasetup/runworkload cycles (with the 1–2 minute FPGA settle time between them), not decode itself. Batch many sweep points into one workload invocation where possible, for example looping over capacity and DRAM configs inside one binary when the knob is software-side.

## 7b. Stretch: stories110M for realism (decided 2026-11-06: revisit if time allows)

Experts flagged realism: stories15M and 42M are tiny. The worst distortion is the classifier, which is about 53% of 15M's weights, versus about 2% of a 7B model. stories110M (dim 768, hidden 2048, 12 layers, 12 heads, int8) is closer.

- **Size:** weights 123 MB; the classifier is 27.6 MB (22%).
- **Clean splits:** N = 2, 3, 4, 6. The 12 heads divide evenly, and every `wo` slice is GS-aligned. N = 8 gives 1.5 heads per chiplet, uneven but aligned.

| N | Shard per chiplet | SRAM per chiplet for ratio 1.1 | for ratio 0.5 |
|---|---|---|---|
| 4 | 31 MB | 28 MB | 62 MB |
| 6 | 21 MB | 19 MB | 41 MB |
| 8 | 15 MB | 14 MB | 31 MB |

- **Ratios above 1** are always reachable: the capacity knob restricts SRAM in software. Ratios below 1 need F2-sized scratchpads (VU47P, about 34 MB URAM) and N ≥ 6.
- **Cost:**
  - golden runs on Spike (M0 dropped 110M for speed: 256 steps × 3 prompts)
  - a 123 MB blob in FireSim DRAM (fits in 1 GiB ExtMem)
  - decode speed: needs M3 kernels; the scalar path is far too slow at this size
- The M1 model can run it today via `Workload.from_config`.

## 8. Milestones

1. **M0:** Get the host reference running. Run `runq.c` (or a stripped copy) on x86 with greedy sampling, record golden token streams, and port it to the bare-metal structure (still on the host).
2. **M1:** Write the analytical model, then choose the model size and sweep points from it. Plan and results: `plans/M1.md` (**DONE 2026-11-03**; see Results finding 1 before the HW milestone).
3. **M2:** Run on a single chiplet with the scalar path in FireSim, checking that the golden tokens match. Plan: `plans/M2.md` (**rev 2 draft for review 2026-11-06**, written to be handed off; includes the approved Iris FireSim config fixes and the 1 GHz clock).
4. **M3:** Add Saturn GEMV and elementwise kernels, plus the matrix-unit path for batch > 1. Re-check correctness. Plan: `plans/M3.md` (**gates 0–4 pass 2026-11-07**; **gate 5 (F2) passes 2026-11-08** on the pass-through-gate AGFIs. B=1 matmul 8.6 MAC/cycle; measured HBM stream 4.4 B/cycle; M1 rerun shows a B=1 knee at weights/SRAM ≈ 1).
5. **M4:** Add SRAM placement, the DMA double-buffered spill path, and the capacity knob. Plan: `plans/M4.md` (**DONE 2026-11-08**: all gates pass, including the F2 B=1 capacity sweep on the 4/8/16 MiB pass-through-gate AGFIs).
6. **M5:** Run multi-chiplet TP over UCIe: stories15M at N = 3 (its clean split), or stories42M at N = 2 if a 2-FPGA bring-up comes first (stories15M at N = 2 misaligns `wo`), after the maxInflight fix and link characterization. Plan: `plans/M5.md` (**approved 2026-11-08; DONE 2026-11-08**, all gates 0-7 pass, see its Results log: 15M at N = 3, direct-push all-reduce, per-chip blobs; D2D depth is measured, not rebuilt).
7. **M6:** Port one GPT-OSS layer (20B, then 120B) with real weights and activations; single-chip and N = 3/4 TP capacity sweeps at two HBM bandwidths, on the m6 hardware (32-B port, HBM queue 32, 128 outstanding, FASED fix, 6 GiB DRAM). Plan: `plans/M6.md` (**approved 2026-11-09**). First F2 tests of the m6 images: `plans/M6-first-tests.md`.
8. **M7:** Architectural experiments (`plans/RTL_MOTIVATION.md` rev 3: dynamic expert caching E7, EP vs TP E8, E1/E2/E5 on GPT-OSS, the kernel-rate lever), compared against the analytical model and the high-level simulators. Plan: `plans/M7.md` (**draft for review 2026-11-10**: whole-20B decode at N = 4, EP vs TP, N = 8 and D2D latency, balanced bigger chiplet).

## 9. Open questions

Machine: the study runs on **storev** (not harp). `/scratch` has 1.5 TB free as of 2026-11-03. Other machines are possible later.

Resolved (2026-11-03):
- **SoC:** Iris parameters (see 4.1).
- **HBM:** per chiplet, with homogeneous chiplets.
- **FPGAs:** 1 chiplet per FPGA, on xb10 (×5) or F2 (×8).
- **Memory blocks:** testchipip scratchpad. If a standalone DMA is needed, use the Iris Rocket + Saturn DMA tile.
- **Area:** out of scope.

Still open:
- **Deferred (software workaround), 2026-11-07:** RVV `vfmv.f.s` hangs hart 0 on the IrisStudy **FireSim** build (HBM metasim; VCS `IrisStudyRTLConfig` is fine), so the F2 bitstreams are probably affected. Found by study-M4. Repro: `llm-bm/build/m4/metasim/dbg/fs_micro1.riscv`. Workaround: `vmv.x.s` + `fmv.w.x` (`vfirst_f32` in `kernels_rvv.c`). Check every FireSim binary with `objdump -d | grep vfmv.f.s`. The df651e3 FPGA binaries with VME kernels (tiny-vme-B3, 15M-vme-B4, kernel_rates) are affected; bypass_test and 15M-ref-short are not. The RTL fix can wait (user).
- **Deferred (not a blocker), 2026-11-06:** Saturn `vme` column-pattern tile reads (`sf.vtmv.v.t`, column) fail in RTL on `IrisStudyRTLConfig`. 6 checks in `benchmarks/vme-directed`; they pass on Spike, and int8/fp8 matmuls and row-pattern moves pass in RTL. Possibly exposed by the 32-B tile port/SBUS; to confirm, rerun on `VMEV256D128MxShuttleConfig`. M3 avoids column reads. Details: `plans/M3.md` Risks, logs in `results/m3/`.
- ~~GEMM kernels~~: resolved. They're on `schwa/multichip-gemm-bump` (`opu-fp8`-lineage saturn, BME encodings). See 4.1.
- ~~HBM model location~~: found (§4.2). Still open for M2: whether runtime timings can throttle per-channel bandwidth. Clock: 1 GHz, decided.
- **Iris FireSim config (M1 finding 13, fixes approved 2026-11-04):** re-enable `WithIrisBusTweaks` (32-B SBUS; the as-is 8-B SBUS gives 0.32–0.76× in the model) and replace the serial-TL `SerialRAM` with AXI `ExtMem` plus FASED HBM.
- ~~Inter-FPGA D2D~~: resolved. The UCIe FireSim bridge (4.3b), latency set by `+d2d_latency`, works FPGA<->FPGA on F2 (2026-11-07) with the F2 FPGA-to-FPGA PR merged.
- **L2 bypass (decided in M1 D5):** weight/KV streams use `WithExtMemSbusBypass`; the M2 config must include it. The L2 stays at 512 KB.
- ~~Scratchpad reach~~: decided (M1 D2). Saturn computes only from its TCM, and the Saturn-DMA tile copies weights in from the scratchpad or HBM. Still to verify in M3/M4: the DMA tile can write the Shuttle TCMs at full rate.
