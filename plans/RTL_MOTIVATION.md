# Experiments that motivate RTL-level chiplet simulation

Status: draft, 2026-11-06. Derived from the M1 analytical model (`tools/perfmodel`). The model's numbers come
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
