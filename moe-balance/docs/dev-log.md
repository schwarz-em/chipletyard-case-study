# LBA results (plans/LBA.md)

## Phase 0 (2026-11-12): GQA-shared paged attention kernel
**Setup:**
- `llm-bm/bench/attn_gqa_bench.c`, kernel `llm-bm/src/attn_gqa.c`, ELF sha256 b6a914d9….
- F2 image agfi-0f2093c132824f011 at q32. The same ELF ran independently on all 8 nodes; results are bit-identical. Logs are in `phase0-kernel/`.
- One kv group (8 q heads, head size 64). The timing is the second of two back-to-back runs.

| T | OLD `k_attention`, KV in DRAM | NEW, blocks in DRAM | NEW, blocks in TCM |
|---|---|---|---|
| 64 | 71.7 (0.89) | 60.7 (1.05) | 60.4 (1.05) |
| 512 | 98.4 (0.65) | 48.8 (1.31) | 45.4 (1.40) |
| 2048 | 141.1 (0.45) | 53.9 (1.18) | **43.8 (1.46)** |

Each cell is cycles per (q head, timestep), with unique-KV B/cycle in brackets.

- **Correctness:** both kernels match the double-precision reference (relative error ≤ 1.1e-5) at every T. Spike agrees.
- **Speed:** at T = 2048 the new kernel is 3.2× faster than untiled `k_attention` and 2.6× faster than M6's tiled kernel (112).
  - 43.8 cycles is within 1.4× of the 32-cycle FMA floor (DLEN 128).
  - Unique KV is consumed at 1.46 B/cycle when blocks are in the TCM. That's the staged design: hart 1 copies blocks into the TCM, from local or remote HBM.
- **Cached DRAM is slower at long T** (53.9 at 2048): 1 MiB of blocks doesn't fit the 512 KiB L2.
- **Short sequences pay a fixed cost per block** (60 cycles at T = 64): the softmax and the setup of each pass are amortized over fewer timesteps.
- **Untimed time is large:** the run took 211M cycles in total, against 4.8M timed. The rest is the double-precision reference and the scalar data packing. That doesn't affect the timings.

**For the plan (rev 2 numbers):** R_attn ≈ 1.46 B/cycle.
- A pull overlapped with compute is hidden at every measured L and hop count; the minimum pull rate is 2.98.
- Pull time as a fraction of compute time, when not overlapped:

  | L | 1 hop | 2 hops | 3 hops | 4 hops |
  |---|---|---|---|---|
  | 32 | 11% | 11% | 12% | 13% |
  | 83 | 13% | 15% | 21% | 27% |
  | 160 | 24% | 26% | 37% | 49% |

## Routing skew in GPT-OSS-20B decode batches (2026-11-12, host only)
`tools/lba_route_stats.py` on `models/dumps/20b/route_ids.npy`: teacher-forced routing of 8 wikitext-103 passages, all 24 layers, steps t = 64..1055. Each step takes B tokens from B different passages; B = 16 reuses each passage at a second position. 'uniform' is random top-4 at the same B. Chip imbalance is max/mean chip time with 8 chips × 4 experts (expert e on chip e // 4) and M3 rev-4 int8 matmul rates.

| B | routing | kmax median / p90 / max | share k>=2 / k>=4 / k>=8 | chip imbalance median / p90 | busiest chip same as last step |
|---|---|---|---|---|---|
| 1 | model | 1 / 1 / 1 | 0.00 / 0.00 / 0.00 | 2.00 / 4.00 | 0.43 |
| 1 | uniform | 1 / 1 / 1 | 0.00 / 0.00 / 0.00 | 2.00 / 4.00 | 0.19 |
| 2 | model | 2 / 2 / 2 | 0.37 / 0.00 / 0.00 | 2.77 / 3.62 | 0.39 |
| 2 | uniform | 1 / 2 / 2 | 0.12 / 0.00 / 0.00 | 2.09 / 3.00 | 0.14 |
| 4 | model | 3 / 4 / 4 | 0.63 / 0.15 / 0.00 | 2.20 / 2.94 | 0.46 |
| 4 | uniform | 2 / 3 / 4 | 0.33 / 0.00 / 0.00 | 1.95 / 2.43 | 0.13 |
| 8 | model | 6 / 8 / 8 | 0.81 / 0.44 / 0.06 | 1.98 / 2.72 | 0.55 |
| 8 | uniform | 3 / 4 / 7 | 0.61 / 0.05 / 0.00 | 1.57 / 1.89 | 0.12 |
| 16 | model | 12 / 16 / 16 | 0.92 / 0.70 / 0.35 | 1.89 / 2.72 | 0.66 |
| 16 | uniform | 5 / 6 / 10 | 0.86 / 0.29 / 0.00 | 1.37 / 1.56 | 0.12 |

Caveat: one domain (Wikitext-103, i.e. Wikipedia articles). B = 16 pairs two positions of the same passage, which may inflate its skew.

## Phase 0, rev 4 (2026-11-12): one GPT-OSS-20B expert at the real shape
**Setup:**
- `llm-bm/bench/expert_rate.c`, run on F2 with q32. Each node is independent (all-loopback links). Logs are in `phase0-expert/`.
- Q8_0 weights in DRAM, packed as 34,560-byte chunks (one 32-row block × 30 activation groups).
- Hart 1 (mempress) streams the chunks through the L2-bypass alias into a 3-slot TCM ring while hart 0 runs the VME kernels.
- STREAM is the staged expert, including bias, SwiGLU and quantize. COMPUTE uses the same chunks already resident in the TCM. COPY is the copies alone.
- fI is the number of intermediate units kept (a row split of fraction fI/2880).

Each cell gives STREAM cycles and the weight data rate (bytes ÷ cycles), at k tokens on the expert.

| fI (f) | COPY B/cycle | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 | k=12 | k=16 |
|---|---|---|---|---|---|---|---|---|---|
| 2880 (1.00) | 12.8 | 4.48M / 6.25 | 6.28M / 4.46 | 8.18M / 3.42 | 10.18M / 2.75 | 14.15M / 1.98 | 18.19M / 1.54 | 26.14M / 1.07 | 34.39M / 0.81 |
| 1440 (0.50) | 12.7 | 2.29M / 6.12 | 3.21M / 4.36 | 4.20M / 3.34 | 5.22M / 2.68 | 7.28M / 1.92 | 9.35M / 1.50 | 13.46M / 1.04 | 17.71M / 0.79 |
| 704 (0.24) | 12.5 | 1.16M / 5.92 | 1.64M / 4.18 | 2.16M / 3.17 | 2.69M / 2.55 | 3.76M / 1.82 | 4.83M / 1.42 | 6.99M / 0.98 | 9.19M / 0.74 |

- **The expert is compute-bound at every k.** STREAM is within 0.1-2.7% of COMPUTE, and local copies run at 12.5-12.8 B/cycle.
- **The weight data rate the expert needs** is 6.2 B/cycle at k = 1, 4.5 at k = 2, 3.4 at k = 3 and 2.7 at k = 4, falling to 0.8 at k = 16. A row slice keeps nearly the same rate per byte: f = 0.5 is 2-3% less efficient and f = 0.24 is 5-9% less (fixed costs per call).
- **The kernel at the real shape runs at 5.6 MAC/cycle at k = 1 and 11.6 at k = 16.** The small-shape kernel_rates table (M3 rev 4: 8.6 and 16.3) overstates it by 1.4-1.5×. The RVV GEMV (`VME_MIN_B=2`, nodes 5-8) is slower at k = 1: 2.5 MAC/cycle.
- **Against remote pull rates (32 KiB chunks, q32):**
  - k = 1 is link-bound at L83 from 3 hops (6.32 and 5.01) and at L160 at every distance (5.50 down to 2.77).
  - k = 2 is link-bound only at L160 from 3 hops.
  - k = 3-4 sits at the edge at L160, 4 hops (2.77).
  - k ≥ 6 is hidden everywhere.

  So the region where the link decides is k ≤ 3 at L ≥ 83. That's where hot experts land at B = 2-8 (results above).
- **Correctness:** the first run's single relative check failed at some (k, fI) points. The failing points depended on the build, and the check was too strict: a quantization rounding flip, measured relative to outputs near zero. The full shape passes on Spike with a split check (gate_up alone; down fed the kernel's own quantized activation). An F2 confirmation (`phase0-expert-chk/`) is running.
- **RVV build at fI 1440:** `maxrel inf` on F2, a suspected bug in the sliced RVV GEMV path. That path is unused by default (`VME_MIN_B=1`), and the confirmation run retests it.

## Phase 0 host model, first predictions (2026-11-12)
`tools/perfmodel/lba.py predict --layers 22 4 15 --steps 8` writes `predict.csv`.
- Layers 22, 4 and 15 have the highest, median and lowest skew at B = 8 under frequency-balanced placement.
- The planners share one search (water-filling on an L8 norm of chip loads, up to 32 moves). Only their cost models differ (see the file header).
- **Every plan is scored under P2's model.** That is the best prediction available before Phase 3, and it favours P2 by construction. The F2 sweep is the real test.

Mean MoE step time relative to P0 (no balancing), over 3 layers × 8 steps. Each cell gives the P1 / P1a / P2 ratios.

| L | B | freq placement | id placement |
|---|---|---|---|
| 32 | 2 | 0.648 / 0.656 / 0.548 | 0.564 / 0.536 / 0.469 |
| 32 | 4 | 0.674 / 0.680 / 0.637 | 0.493 / 0.501 / 0.474 |
| 32 | 8 | 0.678 / 0.697 / 0.673 | 0.522 / 0.531 / 0.519 |
| 32 | 16 | 0.722 / 0.732 / 0.723 | 0.558 / 0.563 / 0.557 |
| 83 | 2 | 0.653 / 0.661 / 0.550 | 0.567 / 0.542 / 0.471 |
| 83 | 4 | 0.676 / 0.687 / 0.638 | 0.494 / 0.501 / 0.475 |
| 83 | 8 | 0.680 / 0.697 / 0.674 | 0.522 / 0.531 / 0.519 |
| 83 | 16 | 0.722 / 0.733 / 0.724 | 0.559 / 0.564 / 0.557 |
| 160 | 2 | 0.818 / 0.730 / 0.575 | 0.686 / 0.611 / 0.485 |
| 160 | 4 | 0.762 / 0.739 / 0.649 | 0.549 / 0.541 / 0.480 |
| 160 | 8 | 0.722 / 0.717 / 0.677 | 0.551 / 0.550 / 0.523 |
| 160 | 16 | 0.743 / 0.745 / 0.726 | 0.562 / 0.571 / 0.559 |

**What the model predicts:**
- **H1: balancing pays.** P2 cuts the MoE step by 27-45% against frequency-balanced placement and by 44-53% against placement by id. Frequency placement alone leaves most of the per-step skew.
- **H7: the analytic planner loses where the RTL effects bind.**
  - At B = 2, P1a's plans are 20% slower than P2's at L32 and L83, and 27% slower at L160.
  - At B = 16 the planners are within about 1-2%.
  - The link-oblivious P1 is 42% slower than P2 at L160, B = 2.
- **Where P1a's loss comes from at L32:** at L32 the link barely binds, yet P1a still loses 20% at B = 2. Its small-shape kernel rates (1.4-1.5× too fast) and its missing owner contention (one puller halves the owner's HBM stream) cause it there. An ablation should split the gap by effect.
- **H2: P2's own result barely moves with L** (0.548 → 0.575 at B = 2). That's because it changes its decisions: shorter reach, other chunk sizes, smaller slices. The planners that don't adapt lose more as L grows. The decision maps per point are in `predict.csv`.

### Ablation: which RTL effect costs the most if it's missing (2026-11-12)
Same setup as above (frequency placement, layers 22/4/15, 8 steps each). The planner uses P2 with one component replaced by its analytic version, and every plan is scored under the full P2 model. Values are mean step time relative to P0.

| L | B | P2 | nominal link (16 B/cycle + 2L/hop) | no owner contention | small-shape kernel rates | P1a (all three) |
|---|---|---|---|---|---|---|
| 32 | 2 | 0.548 | 0.619 | 0.658 | 0.641 | 0.656 |
| 32 | 4 | 0.637 | 0.637 | 0.646 | 0.752 | 0.680 |
| 83 | 2 | 0.550 | 0.623 | 0.656 | 0.641 | 0.661 |
| 83 | 4 | 0.638 | 0.640 | 0.645 | 0.752 | 0.687 |
| 160 | 2 | 0.575 | 0.765 | 0.663 | 0.662 | 0.730 |
| 160 | 4 | 0.649 | 0.734 | 0.647 | 0.758 | 0.739 |

- **Each effect alone costs 13-33% at B = 2.**
  - **Link model:** costs 13% at L32 and L83, and 33% at L160. Its cost grows with latency, as the study argues.
  - **Owner contention:** costs about 15-20% at every L.
  - **Kernel rates:** cost about 15-17%.
- **At B = 4,** contention barely matters (~1%), the link matters only at L160 (13%), and the kernel rates still cost about 18%.
- **The effects don't simply add.** P1a, with all three wrong, sometimes does better than with one wrong, because the errors partly cancel (optimistic compute vs optimistic link). A model wrong in several ways can look right on average and still pick wrongly at specific points.

## Phase 0 correctness: vector stores leave stale scalar L1 lines on hart 0 (2026-11-12; worked around in our code)
Across 7 F2 runs (`phase0-expert*/`), the staged expert's down-projection output was wrong in a few elements at k = 1/4 (once at k = 16).
- Deterministic per ELF, identical on every node.
- The failing (k, fI) points depend on what ran before, and on any code change.
- Spike is clean at the full shape.

**Ruled out:**
- The kernel arithmetic: weights read directly from DRAM give the same results.
- Stale DRAM after the weight refill: STALEDRAM = 0.
- Hart-0/hart-1 flag false sharing: aligning the flags didn't help.
- Copy-engine completion: mempress waits for write acks, and VERIFY found 0 bad slots.
- Ring-slot release order: releasing a chunk later made it worse.

**What fits** (LBA0i, `phase0-expert-q/`): the down projection reads `hq`, which `k_quantize_q8` (RVV vector stores) rewrites just before the VME segment loads (`vlsseg8e8`) read it. Gate_up reads `xq`, written once at startup, and never fails.

| Variant | Failing checks (of 9) |
|---|---|
| control | 3 (identical to LBA0f) |
| poison `hq` before the quantize (scalar stores) | 3, including **the first k = 16 failure, dn error 91.7** |
| scalar loads of every `hq` line after the quantize | 4 |
| a 20k-cycle wait after the quantize | **0** |

**First reading (superseded):** a vector-store → VME-load ordering gap. LBA0k (`phase0-expert-l1/`, 8 nodes, q32, L83) contradicts it.

| LBA0k variant | Failing checks (of 9) |
|---|---|
| no poison, L1 scrub (256 KiB of scalar loads) before the check | **0** |
| poison, scrub after the poison and before the check | 1 (k 1 fI 2880, dn 0.0726) |
| poison, scrub before the check only | 4 (dn up to 90) |
| control (chk2) | 3, byte-identical to LBA0f |

**Current reading:**
- Hart 0's scalar L1 is not updated or invalidated when hart 0's own vector unit (a separate TileLink client in the Shuttle tile) writes the same lines.
  - The Shuttle L1 here is 8 KiB, 2-way, random replacement.
  - Vector and VME accesses don't go through it.
- Two consequences:
  1. **Stale clean lines.** Scalar loads of a vector-written buffer can return old data. Without poison, the kernel's output was right. Only the check's scalar view of `hq` was stale. All non-poison "failures" (LBA0c–LBA0j) were check artifacts.
  2. **Dirty lines written back over vector data.** Scalar stores to a buffer (the poison) can later be evicted on top of what the vector unit wrote, and the VME then reads the wrong data. The real kernels never scalar-store `hq`, so this only shows up under poison.
- The earlier "fixes" fit this reading:
  - A wait or a relayout changes which stale lines survive, because replacement is random.
  - Scalar loads after the quantize make it worse: they cache lines that the next quantize makes stale.
- s2's one residual failure means a scrub doesn't make "scalar store, then vector store" safe. The 256 KiB scrub is 64 misses per set, so lines shouldn't survive it. The likely cause is a poison writeback still in flight that lands after the vector store.
- Most likely root cause, not proven: the L2 doesn't probe or invalidate the Shuttle L1 on writes from the same tile's vector unit.

**Rules for LBA code (`moe_bal.c`):**
1. Hart 0 never scalar-stores into a buffer that the vector unit or VME writes or reads (activations, `hq`, outputs, weight slots). Initialize these with vector stores.
2. Scalar reads of vector-written data (checks, sums) happen only outside timed regions, after `l1_scrub()` (256 KiB of scalar loads, then `fence`).
3. Cross-hart control data (flags, plans, counters) is scalar-only and 64-B aligned. The vector unit never touches it.
4. The smoke test includes a run with poison written by vector stores.

**Scope (not acted on):**
- Any M6/M7 code that scalar-reads a vector-written buffer could read stale data, if that line was scalar-cached earlier and survived in the 8 KiB L1. Examples: argmax over logits, router top-k, scalar softmax.
- The same goes for scalar stores (memset, init) into buffers that are later vector-written.
- Checks that compare against a golden would catch large errors but maybe not a few elements.
- It may explain the p2-base-n8 one-step wrong RECX (results/m6/fixcheck-f2/n8p3fix-followup/).
- Timings in this README are unaffected (cycle counts don't depend on values).
- The expert timings and LBA0k cycle counts agree within 1% across variants.

## Models v2: round trip and relay added (2026-11-12)
- **LBA1l** (`results/d2dpull/README.md`) measured the request/grant round trip and relay. It's in `link_table()`; P2 now relays when the measured relay rate beats the far helper's direct pull.
- **Predictions** (`predict-v2.csv`, frequency placement, under P2's model) are unchanged from v1 for P2. P2's plans rarely give one expert two helpers on the same path: 2 of 79 helper slices in a sample at L83 and L160, B = 2.
  - So relay is a measured option the planner almost never needs for this trace at B ≤ 16. It may matter more for P3, or with replicas.
  - Scoring P1a's plans with relay included moves P1a at L83, B = 2 from 0.661 to 0.631 of P0. P2 stays at 0.550.
- **Frozen:** `results/lba/models/v2/`. This is the model Phase 3 is predicted with. v1 is kept for the record.

## Phase 3, first attempt: the D2D fabric deadlocks under concurrent multi-hop pulls (2026-11-13)
- **LBA3, L83:** every chip passed P0 of the first step, then all 8 stalled in P1 (logs in `phase3-L83/`).
- **LBA3d** (`phase3-debug/`, watchdog build: layer 22, B = 2, step 0, P0 then P1) reproduces it.
  - Each helper's copy engine is stuck on a remote weight pull after its first 3 chunks: c3 ← chip 7 (4 hops), c4 ← chip 8 (4 hops), c5 ← chip 2 (3 hops).
  - The owners wait for those helpers' partials.
  - c6's hart 0 goes silent outside any watchdog, probably a memory access blocked behind the wedge.
  - All P0 checks pass.
- **Context:** P1 is the first workload with several concurrent pulls of 3-4 hops in both ring directions. Earlier microbenchmarks only had pulls at most 2 hops away, or one multi-hop pull at a time.
- **Leading theory: our route programming (`d2d_port` in `include/d2d.h`).**
  - For the opposite chip (4 hops) the tie always goes right, so a request and its response travel opposite halves of the ring. One 4-hop transaction then holds buffers all the way round, and a few at once can deadlock the ring.
  - The test is **LBA3c** (`bench/d2d_pull.c -DCYCLE_ONLY`): every chip pulls at once from d = 1..4 hops away. Run A uses the default routing; run B uses the opt-in symmetric tie `-DD2D_TIE_SYM`, which leaves the default unchanged for M6/M7.
- **LBA3c result** (`results/d2dpull/cycle-{A,B}-L83/`): the tie-break theory is **wrong**.
  - Default routing and symmetric ties fail identically.
  - All 8 chips pulling 1 MiB at once from the chip 1 hop away passes, both directions, at 10.8 B/cycle each.
  - All 8 pulling at once from 2 hops away (same direction, no ties involved) never completes on any chip; every copy times out.
  - So when every router forwards bulk traffic for its neighbour, the forwarding dependencies wrap around the ring and deadlock. That's a property of the D2D forwarding path (router or bridge buffers, no deadlock avoidance), not of route programming.
  - Single multi-hop flows, fan-in to one owner and the relay tests never close such a cycle, which is why Phase 1 passed.
  - Implication: bulk multi-hop transfers are only safe if the set of concurrent flows can't close a cycle. Neighbour (1-hop) transfers never forward.

## Phase 3 (v4, neighbours only): L83 — `phase4run-L83/`, `phase4-L83.csv`

Full lean set: B 2/4/8, layers 22/4/15, 4 steps, 9 plans. 324 plan-steps, no hang, 3.755 G cycles.
Means over (layer, step); "vs best fixed" = plan / fastest of {P0, F-*} measured.

| B | P0 | P1 | P1a | P2 | P2 vs best fixed | P2 vs best executed | P2-model err | P1a-model err |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 0.717 | 0.733 | 0.716 | 0.903 | 1.010 | +8.7% | -23.7% |
| 4 | 1 | 0.758 | 0.775 | 0.762 | 0.913 | 1.014 | +9.6% | -19.9% |
| 8 | 1 | 0.784 | 0.800 | 0.783 | 0.925 | 1.009 | +15.3% | -15.8% |

The P2 model over-predicts by 9–15%; the P1a model under-predicts by 16–29% and its plans are 2–2.5% slower than P2's.

**Check FAILs (63 of 3078) are numerics, not hardware.** They occur in c1 (L4 e21 / L15 e28, step 2, every B) and c2 (L15 B8 s1 e22). Each has the same maxerr in all 9 plans. Spike reproduces it bit for bit. The error equals the effect of one Q8 rounding flip of hact: the element sits within 5e-7 to 3e-5 LSB of the .5 boundary, so the kernel's fp32 h and the host's fp64 h round differently. The predicted flip effect is 3.93e-3 / 2.43e-3 / 6.37e-3 of rms; measured is 3.93e-3 / 2.43e-3 / 6.37e-3. The 2e-3 max-norm tolerance is too tight for a requantized pipeline. Timing is unaffected. (Check: `scratchpad chkflip.py`, logic described here.)

## Phase 3 (v4): L160, reduced to B 2/4 — `phase4run-L160/`, combined `phase4.csv`

216 plan-steps, no hang. The c1 check FAILs are the same Q8-flip cases as L83, with the same maxerr.

| L | B | P1 | P1a | P2 | P2 vs best fixed | P2 vs best executed | P2-model err | P1a-model err |
|---|---|---|---|---|---|---|---|---|
| 83 | 2 | 0.717 | 0.733 | 0.716 | 0.903 | 1.010 | +8.7% | -23.7% |
| 160 | 2 | 0.759 | 0.770 | 0.744 | 0.916 | 1.011 | +5.6% | -26.8% |
| 83 | 4 | 0.758 | 0.775 | 0.762 | 0.913 | 1.014 | +9.6% | -19.9% |
| 160 | 4 | 0.786 | 0.806 | 0.772 | 0.914 | 1.008 | +5.6% | -20.8% |

Link sensitivity: fixed options relative to P0 (mean), and how often each is the best fixed option.
- B2:
  - F-r1-4: 0.813 → 0.846
  - F-r1-8: 0.927 → **1.026** (now a loss)
  - F-tok: 1.18 → 1.29
- B4:
  - F-r1-8: 0.983 → 1.029
- P2 offloads less at L160 (B2: offloaded share 0.303 → 0.282).
- P1a plans vs P2 plans (measured): L83 2.4%/1.7% slower (B2/B4), L160 3.5%/4.4% slower.
