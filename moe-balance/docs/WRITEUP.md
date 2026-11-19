# Balancing hot MoE experts across chiplets: why the schedule needs RTL fidelity

*LBA case study for Chiplet Factory (ISCA 2027). Data from 2026-11-13 (L83, L160, L300). Detailed logs: [`dev-log.md`](dev-log.md), [`LBA-plan.md`](LBA-plan.md). Paths below are relative to `moe-balance/`.*

## 1. The argument

In a mixture-of-experts layer with experts spread across chiplets, each decode step routes most of its tokens to a few "hot" experts. The chiplet that owns those experts sets the step time. Idle chiplets can help by pulling part of a hot expert's weights over the die-to-die (D2D) link and computing on them. Whether that pays, and how much to offload, depends on how fast a helper can pull weights compared with how fast the expert kernel consumes them.

The pull rate is not the link's nominal bandwidth. It comes from the copy engine, router, UCIe controller and memory controller working together, and so does the kernel's real consumption rate. A planner built on a typical analytic model (nominal bandwidth plus a fixed per-hop latency) gets this ratio wrong. A planner calibrated on cycle-accurate RTL gets it right. When the link gets slower, the best schedule changes, and an analytic model does not notice.

Chiplet Factory runs the generated RTL of every chiplet at FPGA speed, with the link latency configurable. That is what lets these decisions be measured before tape-out.

## 2. Schedules and what the models predicted

**How work is split.** A helper is always a ring neighbour of the owner.

- **Row split** (the main mechanism). The helper streams a fraction f of the expert's intermediate dimension in 32 KiB chunks and computes all k tokens on that slice, computing one chunk while the next arrives. The owner computes the remaining 1 − f. Partial outputs are summed at the owner. f moves in steps of 1/15.
- **Token split.** The helper pulls the whole expert and computes some of the tokens.

**Schedules.** Every schedule is deterministic, is computed per step, and uses that step's routing. The three planners run the same algorithm, water-filling over row and token split. They differ only in the cost model they plan with.

| Schedule | Code ID | What it is |
|---|---|---|
| **No balancing** | P0 | Each chip computes its own experts. Experts are placed by routing frequency, 4 per chip. This is the baseline. |
| **Link-blind planner** | P1 | Treats moving weights over the link as free. |
| **Analytic-model planner** | P1a | Uses the cost model an architect would build without RTL:<br>• 16 B/cycle link plus 2L per hop<br>• no in-flight limit and no owner contention<br>• kernel rates from small-shape microbenchmarks (8.6 MAC/cycle at k = 1) |
| **RTL-calibrated planner** | P2 | Uses costs measured on the RTL (F2 microbenchmarks):<br>• pull rate by link latency and chunk size (13.7 / 10.9 / 6.0 / 3.3 B/cycle at 1 hop for L = 32 / 83 / 160 / 300)<br>• the exposed first chunk and the request/grant round trip (about 2L + 140 cycles)<br>• the owner's HBM shared between its own stream and its helpers<br>• the real-shape expert rate (5.6 MAC/cycle; 6.25 B/cycle of weights at k = 1) |
| **Fixed split 2/15 … 8/15** | F-r1-{2,4,6,8} | Fixed rule: every expert on a chip above mean load gives 2/15 to 8/15 of its rows to a neighbour. |
| **Fixed token split** | F-tok | Fixed rule: every such expert gives half its tokens to a neighbour, which pulls the whole expert. |

The fixed schedules are the yardstick. The fastest one at each point is the **best fixed** schedule. Code IDs appear only in the code, plans and logs.

Both cost models were frozen before the runs and were not refit afterwards:
- `models/v2/` for L83 and L160;
- `models/v3/` for L300, which adds the L300 link microbenchmarks (pull rate and round trip) measured before the run.

v3 reproduces the L83 and L160 plans byte for byte.

**Predictions.** These are means over the executed points, as step time relative to no balancing. Predicted values come from the frozen models, before any run.

| L | B | RTL-calibrated model: its own plan | RTL-calibrated model: analytic planner's plan | RTL-calibrated model: best fixed | Analytic model: its own plan |
|---|---|---|---|---|---|
| 83 | 2 | 0.694 | 0.723 | 0.766 | 0.660 |
| 83 | 4 | 0.738 | 0.763 | 0.822 | 0.733 |
| 83 | 8 | 0.769 | 0.784 | 0.837 | 0.773 |
| 160 | 2 | 0.702 | 0.728 | 0.779 | 0.660 |
| 160 | 4 | 0.747 | 0.770 | 0.825 | 0.733 |
| 300 | 2 | 0.791 | 0.930 | 0.849 | 0.660 |
| 300 | 4 | 0.798 | 0.899 | 0.865 | 0.733 |

The RTL-calibrated model predicted that:
- balancing cuts step time by 20–31%, shrinking as the link slows;
- its own planner beats every fixed schedule;
- the analytic planner's schedules are 2–4% slower at L83 and L160, and 13–18% slower at L300.

The analytic model predicts identical results at all three latencies. At its nominal 16 B/cycle, a slower link barely changes its costs.

## 3. Experimental setup

**Hardware (FireSim on AWS F2).**
- **Image:** `agfi-0f2093c132824f011` (HWDB `f2_iris_study_16mb_m7n8p3_fix_q8`), post-route WNS +0.061 ns and WHS +0.010 ns.
- **Topology:** 8 chiplets on a bidirectional ring of UCIe D2D links. The link latency is set at run time with `+d2d_latency` to 83 cycles (measured on our UCIe controller), 160 or 300 cycles.
- **Each chiplet:**
  - hart 0: Shuttle + Saturn vector unit + VME matrix engine (OPU), which runs the expert kernels;
  - hart 1: Rocket driving the mempress copy engine, which does every bulk remote pull;
  - local HBM modelled by FASED with a 32-entry transaction queue (q32).

**Workload.**
- **Model:** real GPT-OSS-20B MoE weights (MXFP4 converted to int8 Q8_0). Hidden and intermediate size 2880; 32 experts, top-4; 4 experts per chip. Layers 22, 4 and 15.
- **Routing:** the model's own teacher-forced routing on 8 Wikitext-103 test articles (`routing-skew/20b/route_ids.npy`), replayed as decode steps (4 steps per layer and batch size, starting at token 200 with a stride of 37). Batch B = 2, 4, 8 at L83, and B = 2, 4 at L160 and L300.
- **Every schedule runs on every step.** That is 9 schedules × 3 layers × 4 steps × number of batch sizes, so 324 plan-steps at L83 and 216 each at L160 and L300 (756 in all). A schedule's step time is the slowest chip's completion time.
- **Correctness:** every chip checks its experts' outputs against an fp64 host reference after each plan.

**Artifacts.**
- Benchmark: `../sw/llm-bm/bench/moe_bal.c` (plan executor).
- Per-chip data images: `lba-c{1..8}.img` (not committed; 350 MB each), built by `scripts/pack_lba.py`; SHA-256 in `workload/IMAGES.SHA256SUMS`.
- Plans: `plans/v4/` (L83, L160) and `plans/v5/` (L300), exported by `scripts/lba.py export`.
- L300 link microbenchmarks: `../eval/d2d-pull/raw/{sizes,link}-L300-q32/`.
- ELFs: rebuilt bit for bit by `workload/build.sh` (`moe_bal-L83-*`, `moe_bal-L160m-*`, `moe_bal-L300m-*`).
- Logs: `raw/phase4run-L{83,160,300}/c{1..8}.uartlog`.
- Analysis: `scripts/lba_phase3.py`, writing `results/phase4.csv`. Figures: `scripts/lba_figs.py`, writing `results/figs/` (copies in `docs/figs/`).

**Run health.**
- All three runs completed with no hangs or watchdog timeouts.
- 3,078 + 1,683 + 1,683 output checks ran. All pass except a fixed set of expert/step cases (63, 36 and 36 checks), which fail identically under every schedule and at every latency.
- Spike reproduces those failures bit for bit, and each is exactly one int8 rounding flip of an activation sitting within 10⁻⁵ of a rounding boundary (fp32 on chip vs fp64 on the host). They are not a hardware or data-movement error, and they don't affect timing.

## 4. Results

![Measured step time per planner](figs/fig1-step-time.png)

*Figure 1. Measured MoE step time relative to no balancing, lower is better. Each dot is one (layer, step); the thick line is the mean. With no balancing, the mean step time is 7.2 / 10.0 / 15.2 M cycles at B = 2 / 4 / 8.*

The full numbers are means over layers and steps, relative to no balancing:

| L | B | Link-blind | Analytic | **RTL-calibrated** | Best fixed | Best executed | RTL-calibrated vs best fixed | Analytic plan vs RTL-calibrated plan | RTL-calibrated model error | Analytic model error |
|---|---|---|---|---|---|---|---|---|---|---|
| 83 | 2 | 0.717 | 0.733 | **0.716** | 0.793 | 0.708 | 0.903 | +2.4% | +8.7% | −28.8% |
| 83 | 4 | 0.758 | 0.775 | **0.762** | 0.835 | 0.752 | 0.913 | +1.7% | +9.6% | −23.2% |
| 83 | 8 | 0.784 | 0.800 | **0.783** | 0.846 | 0.776 | 0.925 | +2.2% | +15.3% | −19.0% |
| 160 | 2 | 0.759 | 0.770 | **0.744** | 0.817 | 0.736 | 0.916 | +3.5% | +5.6% | −32.3% |
| 160 | 4 | 0.786 | 0.806 | **0.772** | 0.846 | 0.765 | 0.914 | +4.4% | +9.4% | −26.2% |
| 300 | 2 | 1.063 | 1.050 | **0.825** | 0.895 | 0.819 | 0.929 | +27.3% | +7.9% | −49.0% |
| 300 | 4 | 1.003 | 0.983 | **0.829** | 0.895 | 0.823 | 0.928 | +18.6% | +9.7% | −37.2% |

- "Best executed" is the fastest of all 9 schedules at each step, then averaged.
- "Model error" is predicted step time over measured, minus 1, for that model's own plan.

![Fixed row splits vs link latency](figs/fig2a-fixed-splits.png)

*Figure 2a. Speedup over no balancing of the fixed row splits. Each gives the same fraction of every expert on an overloaded chip to a ring neighbour. Shown as a geometric mean over the 12 layer/step points, against the offloaded fraction, for the three link latencies (darker = slower link). The shaded band is slower than no balancing.*

![What the RTL-calibrated planner chose](figs/fig2b-p2-choices.png)

*Figure 2b. The offload fraction the RTL-calibrated planner chose for each active expert (experts with at least one token), over all executed steps, at the three link latencies, with its measured speedup over no balancing.*

## 5. Analysis: how the results support the argument

**1. Balancing hot experts pays on real routing, but only with the right model (Figure 1).**
- The RTL-calibrated planner cuts the MoE step by 22–28% at L83 and L160, and still by 17% at L300.
- It beats the best fixed schedule by 7–10% at every latency.
- It is within 0.6–1.4% of the fastest schedule executed at each point.
- Its own model predicted these gains closely: 0.69–0.80 predicted against 0.72–0.83 measured.

**2. The right schedule depends on link performance, and L300 crosses the turning point (Figures 2a and 2b).** The turning point is where the link's pull rate falls to the expert kernel's weight consumption rate, 6.25 B/cycle for a one-token expert. The 1-hop pull rate is 10.9 B/cycle at L83, 6.0 at L160 and 3.3 at L300, so L83 is above it, L160 is at it, and L300 is well below it.
- **Fixed splits fall apart past the turning point.** At L83 every fixed row split helps (1.03–1.24×). At L160, 8/15 is break-even (0.99×). At L300, only 2/15 still helps (1.09–1.10×): 4/15 is break-even, and 8/15 drops to 0.71–0.73×, well below no balancing. Token split goes from 0.85–0.88× at L83 to 0.60–0.61× at L300.
- **The RTL-calibrated planner adapts.** It keeps more experts entirely local as the link slows: 18% → 24% → 44% of active experts at B = 2, and 38% → 42% → 57% at B = 4. Its share of hot-expert work offloaded drops from 30% to 28% to 18% at B = 2. It gives up some gain (1.41× → 1.35× → 1.22× at B = 2) but never loses.

The finding is about link performance *relative to the base SoC*, not about any particular latency. A faster compute engine consumes weights faster, so the same turning point would appear at a shorter link latency.

**3. An analytic model misreads the hardware, and past the turning point it is worse than doing nothing (Figures 3 and 4).**

![Prediction vs measurement](figs/fig3-prediction.png)

*Figure 3. Predicted vs measured step time for all 756 executed plan-steps, under each frozen model. Mean absolute error over all schedules: RTL-calibrated model 13% / 9% / 7%, analytic model 21% / 26% / 36% at L83 / L160 / L300.*

![Analytic plan vs RTL-calibrated plan](figs/fig4-planner-gap.png)

*Figure 4. How much slower the analytic-model planner's schedule is than the RTL-calibrated planner's: measured on F2 (blue) and as the analytic model itself predicts it (orange). Mean of per-step ratios, so it differs slightly from the table, which uses ratios of means.*

- **Its error grows as the link slows.** The analytic model under-predicts its own schedules' step time by 19–29% at L83, 26–32% at L160 and 37–49% at L300, because it assumes 16 B/cycle pulls, no owner contention, and a kernel 1.5× faster than the real-shape kernel. The RTL-calibrated model stays within +6–15% at every latency, and its error does not grow with L.
- **It is blind to the link.** The analytic model predicts the same relative step time (0.660 at B = 2, 0.733 at B = 4) at all three latencies. On the hardware its schedules go from 0.73 to 0.77 to 1.05 of no balancing at B = 2.
- **Past the turning point its schedules lose to doing nothing.** At L300, B = 2, the analytic planner's schedule is 5% *slower* than no balancing, and 27% slower than the RTL-calibrated planner's. At B = 4 it barely helps (0.98) and is 19% slower than the RTL-calibrated schedule. The link-blind planner does the same (1.06 and 1.00).
- **It is confidently wrong.** At every point the analytic model rates its own schedules faster than the RTL-calibrated planner's: by 2–4% at L83 and L160, and by 8–15% at L300, exactly where they are 19–28% slower on the hardware. The RTL-calibrated model, by contrast, predicted the analytic schedules would be 13–18% slower at L300.

The gap is small (2–4%) while the link outruns the kernel. It becomes decisive once the link falls behind it. Where exactly that happens depends on how the copy engine, router, UCIe controller and HBM behave together, which only the RTL shows. That is the case for evaluating chiplet schedules on the real RTL.

**Limits of this result.**
- **Helpers are limited to ring neighbours.** Concurrent bulk pulls over two or more hops deadlocked the D2D fabric, a hazard that itself only surfaced on the full RTL. With farther helpers, the model predicted larger gains for the RTL-calibrated planner (down to 0.55 of no balancing) and a wider gap to the analytic planner.
- **Three link latencies, one base SoC.** The turning point is bracketed: at L160 the link is at the kernel's consumption rate, and at L300 it is far below it. The next test is L32 with the kernel throttled to emulate faster compute, which should reproduce L160's or L300's decisions at a shorter latency and show that the ratio, not the latency, is what matters.
- **L300 is a stress point, not a product link.** It stands in for a slower or narrower link, or equivalently for a faster compute engine on today's link.
- **Simplifications.** The MoE input is a stand-in (the layer's block input, RMS-normalised), and attention is not modelled.
