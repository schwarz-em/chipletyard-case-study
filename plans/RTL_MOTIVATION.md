# Experiments that motivate RTL-level chiplet simulation

Status: draft, 2026-11-06; **rev 2 with measured parameters 2026-11-07**; **rev 3 (E0 measured, GPT-OSS workload) 2026-11-09**. Read rev 3 first. Derived from the M1 analytical model (`tools/perfmodel`). The model's numbers come
from nominal and assumed parameters (`tools/perfmodel/params/iris_nominal.yaml`), so everything below is a
hypothesis to test, not a result.

## Goal

The study should show that simulating chiplets in RTL (the Chipyard chiplet extension on FireSim) is worth it
compared with cycle-level component models (gem5, booksim, DRAMSim, and similar) glued together.

An experiment motivates RTL simulation only if both of these hold:

1. **The abstract model and RTL are likely to disagree.**
2. **The disagreement changes a design decision.**

If RTL just matches the model, the result is a validation, not a motivation. So the tests target places where
the model made a simplifying assumption, or where it shows several subsystems interacting.

**The baseline to beat.** Report every RTL point next to two perfmodel estimators:

- `perfect`: each resource is a bandwidth, collectives cost a fixed latency. This is the abstraction that
  high-level chiplet simulators use.
- `pipelined`: a discrete-event schedule of DMA, compute and collectives.

## Rev 2 (2026-11-07): the hypotheses with measured parameters

The table below (M1 section) came from nominal rates. M3 measured the kernels in RTL and the HBM stream in a FireSim metasim (`iris_measured.yaml`). `tools/perfmodel/hypotheses.py` recomputes every hypothesis under three parameter sets; full output is in `results/m1-hypotheses/hypotheses.md`. stories15M, B = 1, ctx 256, `pipelined` estimator unless noted:

| | nominal | measured | measured + fast attention (what-if) |
|---|---|---|---|
| Matmul B = 1 | 16 MAC/cycle/tile × 2 tiles | 8.6 MAC/cycle, 1 tile | same |
| HBM → TCM stream | 8 B/cycle | **4.4 B/cycle** (32 outstanding × ~232-cycle effective RTT) | same |
| Attention | formula | 141 cycles per head-step | 30 (not measured) |
| All-fit tok/s, N = 1 | 1127 | 311 | 461 |
| H1: SRAM gain, ratio 0.5 vs 3 (1 HBM channel) | 2.36× | 1.42× | 1.86× |
| H1: same with 4 channels | 1.19× | 1.42× (channels don't help) | 1.86× |
| H1: same with 4 channels and 128 outstanding | 1.00× | 1.01× | 1.01× |
| H3: all-fit compute / DMA utilization | 0.89 / 0.77 | 1.00 / 0.20 | 1.00 / 0.30 |
| H3: top phases, all-fit | cls 38%, attn 30% | attn 41%, cls 33% | cls 49%, w13 14%, attn 13% |
| H4: knee (< 95% of all-fit) | 0.85 | 1.1 | 0.85 |
| `perfect` vs `pipelined`, ratio 1.1 | 884 / 829 | 311 / 292 | 461 / 347 (33% apart) |
| `perfect` vs `pipelined`, ratio 2 | 560 / 547 | 311 / 237 (31% apart) | 332 / 270 |
| H5: 15M at 8 MiB/chiplet, N = 1 → 6 | 543 → 4194 (7.7×) | 236 → 555 (2.4×) | 269 → 1318 (4.9×) |
| H6: 4× D2D latency, N = 6 all-fit | −24% | −4% | −9% |
| H6: 16× D2D bandwidth, N = 6 | +6.6% | +0.8% | +2.0% |
| H7: B = 16, ratio 3 vs all-fit | −0.6% | 0% | 0% |
| E1: TP comm share, 42M N = 2 (all-fit / ratio 2) | 5% / 6% | 1% / 3% | 2% / 4% |
| E4: TP vs PP tok/s, 42M N = 2 all-fit | 819 vs 513 | 195 vs 153 | 305 vs 214 |

**What changed:**
- **H1 is wrong as stated, and in a way that argues for RTL.** The HBM stream is capped by the copy engine's 32 outstanding requests times the round trip, not by the channel width. Adding HBM channels does nothing; raising outstanding depth does everything. A component model fed "8 B/cycle per HBM channel" is 1.8× optimistic, and only the integrated system (mempress + bypass crossbar + FASED) shows it. Measured, not hypothetical: `results/m3/metasim-hbm`.
- **H3 holds and is stronger:** all-fit decode is compute-bound. The surprise is attention: at ctx 256 the current kernel (141 cycles per head-step) is the largest phase.
- **The attention kernel decides several conclusions.** With a vectorized-over-timesteps attention (~30 cycles per head-step, a what-if), the SRAM gain goes from 1.42× to 1.86× and the knee from 1.1 to 0.85. The multi-chip scaling (H5) and the D2D latency effect (H6) roughly double. Fixing attention before the FPGA sweeps is the cheapest way to make the study's question sharper.
- **H5 is no longer superlinear.** Compute dominates, so more chiplets help sublinearly.
- **H6, E1, E5 are weaker.** Communication is 1–4% of the step, and 4× D2D latency costs at most ~4–9% at N = 6. E1's contention effect could still show up in collective latency, but it would move throughput by little.
- **E4 is robust:** TP beats PP by 1.3–1.4× everywhere. A flip would need ~10× larger per-collective overhead than modelled.
- **New and strong for E6: the abstract `perfect` estimator and the `pipelined` one disagree by ~30% in the spilled regime** (311 vs 237 at ratio 2, measured params; 461 vs 347 at ratio 1.1 with fast attention). `perfect` says SRAM doesn't matter until ratio ~3; `pipelined` says it does from ~1.1. That's a design-decision-changing disagreement between two levels of abstraction, and RTL settles it. It's single-chiplet, so it doesn't wait for multi-FPGA.

**Revised priorities (single chiplet first, since it's ready sooner):**
1. **E0 (new): the copy-engine cap.** The measured HBM stream (4.4 vs 8 B/cycle) and its outstanding-depth dependence. A rebuild with `MemPressMaxOutstandingReqs` 128 is the one HW knob that the model says changes the SRAM-vs-BW answer (1.4–1.9× → 1.0×).
2. **E6 on one chiplet: `perfect` vs `pipelined` vs FPGA over weights/SRAM** (M4 + the 16 MiB bitstream, which is building).
3. **Attention kernel fix** (M3 follow-up), because it moves H1/H4/H5/H6.
4. Multi-chip E2 and E3 next. E3 is more interesting now: effective D2D (~1.5 B/cycle at 32 outstanding) vs effective HBM (4.4) is a 3× gap, not 5×. Then E1/E4/E5, which the measured model expects to be small.

## Rev 3 (2026-11-09): E0 measured, H1 nearly settled, GPT-OSS becomes the vehicle

### E0 corrected: the HBM cap was FASED's queue, then the memory port, not the copy engine
Rev 2 attributed the 4.4 B/cycle stream to the copy engine's 32 outstanding requests. The E0 metasim (`results/m6/e0-metasim/README.md`) shows that's wrong. Results are for 256 KiB dram→spad:

| Variant | B/cycle |
|---|---|
| baseline | 4.42 |
| 128 outstanding (MP128 + FASED limit 128) | **4.42**: no change |
| 4 HBM channels | 7.77 |
| HBM queue 32 (1 channel) | 7.72 |
| queue 32 + 128 outstanding | 7.89 |
| 32-B memory port + queue 32 | 10.70 |
| 32-B port + queue 32 + 128 outstanding ("m6") | **13.69** (spad→dram 13.75) |

- **First limit: FASED's HBM model** is built with an 8-entry scheduler window and transaction queue. Four channels "help" only because they bring four times the queue space.
- **Second limit: the chiplet's AXI4 memory port**, 64 bits wide (8 B/cycle).
- **F2 agrees with metasim.** Test 1 (`results/m6/stream-f2/`):
  - m6 streams at 13.7 B/cycle, cycle-exact with metasim;
  - the old `_cg` image at about 4.2 B/cycle (61083 cycles for 256 KiB), the first F2 measurement of the path every M3–M5 run used.
- **The argument for RTL gets stronger:** the limit sat in a place no component model would have represented. A model fed "8 B/cycle per channel", or "outstanding × RTT", is wrong in both cases, and the fix (queue depth, port width) is invisible at that level.
- **A second RTL-only finding came with it.** The 32-B port made FASED insert a host-side width converter. rocket-chip's AXI4ToTL with a non-power-of-2 `maxFlight` then mislabels AXI IDs, and F2's out-of-order host DRAM swaps read data between them. The result: whole 32-B beats corrupted, nondeterministically. Metasim with in-order host memory never shows it (`results/m6/hbm-investigation/README.md`). The fix is in FASED (`maxFlight` rounded up to a power of 2). The fixed image is being built.

### H1 on m6: SRAM capacity stops mattering at B = 1
- **Measured on the old hardware.** M4 on `_cg` (4.4 B/cycle), stories15M, B = 1:
  - all spilled: 4.27M cycles/token;
  - 16 MiB resident: 2.33M cycles/token.

  That's a **1.8×** gain from SRAM.
- **Predicted for m6.** The model (`params/iris_m6.yaml`: hbm_bytes 13.7, hbm_rtt 96, dma_outstanding 128) gives 1.97M vs 1.94M cycles/token, about **1.0×**. The m6 F2 capacity sweep waits for the fixed image.
- **Why:** at B = 1, int8 weights are about 1 byte per MAC. The GEMV kernel consumes about 8.6 B/cycle (8.6 MAC/cycle, M3), so HBM at 13.7 B/cycle out-runs compute. Double-buffered staging already overlaps the DMA with compute. Once HBM is faster than the kernel, resident SRAM only saves DMA time that was already hidden.
- **Resident weights are not free (H2).** Compute reads only the TCM, so resident weights are still copied spad→TCM, at about 31 B/cycle, by the same copy engine.
- **What this means for the study's question:** SRAM capacity is worth something only while HBM bandwidth is below what the kernel consumes. The ratio of **kernel rate to HBM bandwidth** decides the answer, not either one alone.
- **Two consequences:**
  1. Every M6 sweep should run at two bandwidth points. The same m6 image with the 8-entry runtime HBM conf should fall back to about 4.4 B/cycle, but that's unmeasured for the 32-B port, so check it in metasim first.
  2. **A faster GEMV kernel (an M7 lever) makes decode memory-bound again,** and SRAM matters again. It's the same mechanism as rev 2's attention what-if, but on the phase that carries most of the bytes.

### The workload moves to one GPT-OSS layer (plans/M6.md)
stories15M (15 MB) fits in a 16 MiB scratchpad, so its capacity curve is mostly the classifier. M6 runs one real layer of gpt-oss-20b, then 120b, with:
- real weights at Q8_0;
- real input activations and KV, dumped from Hugging Face on storev's CPU;
- three routing modes: `model` (the layer's own router), `fixed` and `uniform` (best- and worst-case bounds);
- the classifier as its own piece.

The changes to this document's hypotheses:
- **Capacity is per layer.** Decode reads each weight once per token. Between two uses of layer *l*, nearly the whole model streams through, so a cache smaller than the model gets no hits. The best static policy pins a fixed subset, and a one-layer run gets C_chip / L of it.
  - For 20B on 16 MiB that's about 0.67 MiB per layer, against 142 MB read per token.
  - So the single-chip curve at real SRAM sizes will be near-flat whatever the bandwidth.
  - M6 also sweeps hypothetical larger per-layer budgets, labelled as such.
- **H5 (multi-chip scaling) gets more interesting.** With TP over N chips, each holds 1/N of the layer, so the same per-chip SRAM covers N times more of it. M6 runs N = 3 (M5's direct all-reduce) and N = 4 (a new ring all-reduce over neighbours only).
- **E1, E2 and E5 move to GPT-OSS.** Their stories42M setup is replaced. Each layer has two 11.5 KB all-reduces against 142 MB of weight streaming at B = 1, so E1's contention case (a collective while HBM streams) is the natural regime.

### New experiments (M7 candidates)
- **E7. Dynamic expert caching vs static placement.**
  - **Why caching can work for MoE but not for dense models:** a token uses 4 of 32 (or 128) experts per layer. Between two uses of the same expert, only the *active* weights of other layers stream through, not the whole model. If routing has locality (hot experts, repeats across tokens), an LRU or router-triggered prefetch into SRAM can hit, where a dense model can't.
  - **What the model assumes:** static placement only.
  - **What RTL adds:** the hit rate depends on real routing, and the swap cost depends on the same copy engine and HBM path as the stream (H2). Whether a swap can be hidden behind the router's decision latency is a timing question.
  - **Runs:** `model` routing against the `fixed` and `uniform` bounds, with static placement (M6) vs a dynamic expert cache.
- **E8. Expert parallelism vs tensor parallelism for MoE.**
  - **The two options:**
    - TP (M6): every chip reads 1/N of each chosen expert, which balances the work.
    - EP: whole experts per chip. At B = 1 the 4 chosen experts land unevenly, so some chips idle while others stream up to 4 experts. No communication happens inside an expert.
  - **This is the most natural E2 setup:** the imbalance comes from real routing, not an artificial handicap. The step time is set by the most-loaded chip, and the barrier wait exposes it.
  - **What the model assumes:** balanced SPMD.
  - **Runs:** N = 4, both mappings, B ∈ {1, 4}, real routing.

### Revised priorities
1. **Fixed m6 image validated; the M6 GPT-OSS layer port, single chip and N = 3/4** (plans/M6.md). This covers H1 at two bandwidths, H4, H5 and E6.
2. **The m6 stories15M capacity sweep** (test 2 in `plans/M6-first-tests.md`), to confirm H1's ≈ 1.0× on hardware.
3. **M7:** E7 and E8, then E1/E2/E5 on GPT-OSS, and the kernel-rate lever.

## What the model predicts (M1)

Plots are in `results/m1/` and `results/m1-explore/`. The newer ones are produced by
`tools/perfmodel/explore.py`.

| # | Hypothesis | Evidence |
|---|---|---|
| H1 | At B=1, SRAM is worth something only while HBM is slower than the scratchpad-to-TCM DMA path. That path is also 32 B/cycle, so with 4 HBM channels and 128 outstanding DMA requests, capacity barely matters. | `exchange_rate.png`, `tok_vs_capacity_B1_dma128.png` |
| H2 | In the spilled regime, one DMA engine streams both scratchpad and HBM data. The step time is therefore about `resident/32 + spilled/8`, not the `max()` in PLAN.md §1. Past the knee the DMA is 95% or more busy. | `bottleneck.png`, `dma_engines.png` |
| H3 | At B=1 with everything resident in SRAM, decode is close to compute-bound, not SRAM-bandwidth-bound. Compute is busy 89% of the step and DMA 77%; the biggest costs are the classifier GEMV and fp32 attention. | `phases.png`, `flip.csv` |
| H4 | The knee comes at weights/SRAM ≈ 0.75–0.9, not 1.0, because the KV cache (about 20% of weights at ctx=256) leaves SRAM first. | `tok_vs_capacity_*.png` |
| H5 | At a fixed SRAM per chiplet, adding chiplets helps superlinearly. stories15M at 8 MB/chiplet and HBM 8: about 520 tok/s at N=1, 4200 at N=6. | `vs_n.png` |
| H6 | D2D bandwidth barely matters: ≤7% over a 16× range. D2D latency matters some: 4× latency costs up to about 25% at N=6–8. | `tok_vs_d2d.png`, `d2d.csv` |
| H7 | At B≥8 the KV cache no longer fits and fp32 attention dominates. Weight SRAM capacity stops mattering. | `batch.png`, `tok_vs_capacity_B16_dma32.png` |

The model's own sensitivity table (`sensitivity.csv`) shows which assumptions move results most:

| Assumption | Effect on throughput |
|---|---|
| 8-B SBUS (stock IrisConfig) | 0.34× |
| Single staging buffer instead of double buffering | ≈ 0.6× |
| One shared SBUS | ≈ 0.65× at all-fit |
| Weight streams going through the L2 | ≈ 0.5× when spilled |

So the FireSim configuration (32-B SBUS, DMA bypassing the L2) has to be confirmed before trusting any
comparison.

## Recommended experiments, in priority order

### E1. A collective while weights stream in from HBM (contention across the chip boundary)

- **What the model assumes.** An all-reduce costs a fixed latency per step (D2D one-way latency plus an
  assumed 200 cycles of software overhead). It competes only for the DMA engine, and only with a fixed
  priority.
- **What RTL includes.** In the spilled regime the local DMA is busy 95% or more of the step streaming
  weights (H2). The neighbor's all-reduce data arrives as remote writes into the *local* scratchpad and SBUS,
  competing with that stream. Flag polling adds more traffic on top.
- **Runs.** stories42M, N=2. Its 8 heads split evenly; stories15M at N=2 misaligns `wo`. Measure all-reduce
  latency in three settings:
  1. alone (microbenchmark);
  2. inside decode, everything resident in SRAM;
  3. inside decode, weights/SRAM ≈ 2, HBM at 1 channel.
- **Model prediction to beat.** Communication is 4–13% of the step, and its latency doesn't depend on
  load.
- **Why it motivates RTL.** A standalone NoC or link simulator never sees the DMA and HBM traffic, so it
  can't produce collective latency that grows with memory load.

### E2. Synchronization and stragglers under asymmetry

- **What the model assumes.** TP is SPMD with two barriers per layer, and step time is the slowest chiplet's
  time. Abstract simulators usually produce no run-to-run variance.
- **What RTL includes.** Per-chiplet variance from HBM row misses and refresh; uneven shards (stories42M's
  hidden dimension of 43 groups never splits evenly); and the cost of polling.
- **Runs.** N=2 or 3, with one chiplet deliberately handicapped: either less SRAM (it spills while the others
  don't) or fewer HBM channels. Measure each chiplet's barrier wait time per layer, and how it varies from
  step to step.
- **Model prediction to beat.** The maximum of the per-chiplet times.
- **Why it motivates RTL.** Synchronization overhead and its distribution emerge from real software running
  on real hardware. It's the cleanest synchronization story.

### E3. Spill to a neighbor's SRAM vs to local HBM (the multi-chip version of the main question)

- **The question.** When one chiplet's weights don't fit, should the overflow live in another chiplet's SRAM
  (over UCIe) or in local HBM?
- **What the answer depends on.** Effective D2D bandwidth, which is limited by outstanding requests: with 32
  outstanding 8-B requests and a 175-cycle round trip, that is about 1.5 B/cycle, against 8 B/cycle for one
  HBM channel. That number is set by outstanding-transaction limits, link-layer credits and the bridge
  implementation. RTL determines it exactly; an abstract link model takes it as an input.
- **Model work.** Add `d2d` as a spill source in `mapping.place` and `_tasks`. This is a small change and not
  done yet.
- **Why it motivates RTL.** The design decision (pool SRAM across chiplets or spill to HBM, and indirectly TP
  vs PP) turns on a number that only RTL gives you.

### E4. TP vs PP crossover

- **The trade-off.** TP runs many small collectives whose cost is mostly latency. PP runs one point-to-point
  transfer per stage, but at B=1 its stages run one after another.
- **Runs.** stories42M, N=2, both mappings, with everything resident and with weights spilled. Both mappings
  already exist in the model.
- **Model prediction to beat.** The ranking depends on per-collective software and synchronization overhead.
  `coll_sw_overhead` is an assumed 200 cycles.
- **Why it motivates RTL.** If RTL flips the ranking the model predicts, that is a direct demonstration that
  fidelity changes a mapping decision.

### E5. Sensitivity to D2D latency

- **Runs.** Two latency settings of the UCIe link model at the largest N available.
- **Model prediction to beat.** Up to about 25% loss for 4× latency at N=6–8 with everything in SRAM; nearly
  nothing at N=2.
- **Why.** It checks the model's slope directly. It's cheap if link latency is a parameter you can change.

### E6. Headline figure: abstract-model error vs RTL

- **What to plot.** The error of the `perfect` estimator against RTL over (N, weights/SRAM), using the points
  from E1–E4.
- **Hypothesis.** The error is small for one chiplet with everything in SRAM, and largest for several
  chiplets in the spilled regime, where DMA, HBM, D2D and synchronization all interact.
- **Why.** This one figure is the argument for an RTL chiplet simulator.

## What to deprioritize

- **D2D bandwidth sweeps.** The model is flat (H6). Not worth running unless RTL shows a reason to.
- **B ≥ 8.** It is limited by fp32 attention compute on each chiplet, so there is no multi-chip story (H7).
- **Spill-policy variants** (`cls_first`, `last_layers_first`, `small_first`). They change throughput by
  about ±5% in the model.

## Practical notes

- **Single-chiplet fallback.** If multi-FPGA isn't ready, the single-chiplet runs still cover H1–H4, which is
  the memory-contention half of the story. E1–E5 need at least two chiplets.
- **Minimal single-chiplet set.** stories15M, B=1, ctx=256, weights/SRAM ∈ {0.5, 1.1, 2–3}, HBM at 1 and 4
  channels. Use the per-phase `rdcycle` timestamps to test H3.
- **With only N=2,** use stories42M.
- **Model extensions needed.**
  - A neighbor-SRAM spill path (for E3).
  - An abstract-baseline column in the sweep output (the `perfect` estimator, plus optionally a variant with
    no DMA sharing). Every RTL point then has a matching prediction to compare against.
- **Known bug.** In `sweep.py`, `r.update(hbm_bytes=hbm)` overwrites the HBM-traffic column in `curves.csv`
  with the HBM bandwidth setting.
