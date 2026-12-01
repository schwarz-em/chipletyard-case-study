# LBA: Load balancing hot experts across chiplets

Status: **rev 4, approved 2026-11-12.** D1, D2, D4 and D6 as recommended. D3: real GPT-OSS-20B weights. D5: no attention contrast; the study and paper cover MoE experts only.

Rev 4 refocuses rev 3 on the case for RTL-level fidelity:
- it adds an aims section;
- it adds a planner built from a typical analytic model;
- it adds a measured best per point to score the planners against.

The attention version (rev 2) is in `plans/LBA-attention-rev2.md`; its link data carry over.

This is the ISCA case study for Chiplet Factory. It builds on:
- `results/d2dpull/README.md`: remote pull rate vs hops, link latency and chunk size; the owner-side cost;
- `results/lba/README.md`: routing skew in GPT-OSS-20B decode batches.

## Aims
**What the study shows:**
1. **On real routing, the best way to balance hot experts changes with chiplet-specific hardware.** Link latency (32 → 160 cycles per hop) and distance (1-4 hops) decide:
   - whether to help a hot expert at all;
   - how to split it;
   - how far away the helper can be;
   - how large its chunks should be.
2. **A planner calibrated from cycle-accurate microbenchmarks picks the right option and predicts step time closely.** A planner built from a typical analytic model (nominal link bandwidth plus a fixed per-hop latency) picks wrongly in the latency-bound region, and by a measurable cost.
3. **So a platform that runs the generated RTL at FPGA speed with configurable link latency is what exposes and settles these decisions before tape-out.** That platform is Chiplet Factory.

**Why RTL fidelity is needed.** The decisions turn on effects that come from how the copy engine, router, UCIe controller and memory controller behave together. A bandwidth-and-latency model misses each one:

| Effect | Typical analytic model | Measured on RTL (F2) | Decision it moves |
|---|---|---|---|
| Remote pull rate | Link bandwidth (~16 B/cycle) at any distance | Lowest of source, link, and data in flight over the round trip. q32 HBM: 13.8 → 3.0 B/cycle from L32 1 hop to L160 4 hops | Helper distance; help or not |
| Round trip | 2L per hop | About 2L+35 for the first hop and 2L+10 per extra hop, plus the remote memory's access time. HBM pulls fall off sooner than scratchpad pulls (10.9 vs 13.4 at L32, 4 hops) | Where the distance cliff sits |
| Per-transfer cost | None, or one fixed latency | Depends on size: at L83, 4 KiB loses 40-45% against 1 MiB, 32 KiB about 10% | Chunk size for streaming and stealing |
| Several helpers on one owner | Bandwidths add | At q32 (L32) the owner's HBM channel delivers about 12-14.5 B/cycle in total, split about evenly among the owner and its pullers. The owner's own stream drops from 13.3 to 6.0 / 4.2 / 4.8 B/cycle with 1 / 2 / 4 pullers. At q8 the owner lost at most 8% | How many helpers per hot expert; the speedup cap for one hot expert (about 13.8 B/cycle ÷ its data rate); replicas vs pulls |
| Kernel data rate | Rates from small-shape microbenchmarks or datasheet peaks | kernel_rates at 256×288 gives 8.6 MAC/cycle at k = 1; M6's real-shape expert time implies roughly 3-4 B/cycle at k ≈ 1-2, about 2× lower. Phase 0 measures it | Whether a hot expert is link-bound at all |

Each of these can move a crossover by a hop or more, or change the token count at which helping stops paying.

## Question
With experts spread across chiplets (expert parallelism), a decode step's tokens pile onto a few experts, so the chip that owns them sets the step time. Idle chips can help by taking part of a hot expert's work, but they need that expert's weights, which live in the owner's HBM.

**When is helping worth it, how should the work be split, and how far away can the helper be? Do the answers change with D2D link latency? Which planner gets them right?**

**Sweep:**
- link latency L ∈ {32, 83, 160} cycles per hop: 83 is our UCIe controller (with a known perf bug), 32 a faster link, 160 a narrower one;
- helpers 1-4 hops away on the 8-chip ring;
- batch B ∈ {2, 4, 8, 16}, which sets how many tokens a hot expert gets.

Memory is fixed at FASED q32 and isn't swept; it isn't chiplet-specific.

## Why: routing is skewed
From `tools/lba_route_stats.py` on GPT-OSS-20B's teacher-forced routing: 8 Wikitext-103 passages, 24 layers, about 1,000 decode steps per layer.

| B | Tokens on the busiest expert (median / p90) | Chip imbalance, max/mean (median) | Busiest chip same as last step |
|---|---|---|---|
| 4 | 3 / 4 (random routing: 2 / 3) | 2.20 (random: 1.95) | 46% (random: 13%) |
| 8 | 6 / 8 (random: 3 / 4) | 1.98 (random: 1.57) | 55% (random: 12%) |
| 16 | 12 / 16 (random: 5 / 6) | 1.89 (random: 1.37) | 66% (random: 12%) |

Chip imbalance assumes 8 chips × 4 experts, with expert e on chip e // 4.

- **The skew is much stronger than chance.** One expert often takes most of the batch, and the busiest chip does about twice the average.
- **Hot experts partly persist from step to step.** That argues for both per-step balancing and replicas placed over time.
- **Training-time load balancing doesn't remove this.** It balances over large batches of the training mix, not within a small decode batch of one kind of text. Production systems replicate hot experts for the same reason (DeepSeek-V3's EPLB).
- **Scope:** one domain is enough to motivate balancing (user, 2026-11-12). Chat and code traces are optional (D4).

## Sanity check against prior work
We don't compare head to head with GPU systems; their hardware is too different (a switched NVLink fabric, where every peer is one equidistant hop). We use them to check that the study's assumptions and design make sense.

The closest is ISER-MoE (NVIDIA, arXiv 2611.09008, preprint, self-reported). It replicates hot experts per layer invocation, right after routing, with a replicated deterministic planner. Lina (ATC '23), DeepSeek's EPLB and FasterMoE (PPoPP '22) cover the rest.

- **Skew is real at inference, and of this size.** ISER-MoE reports max/mean rank load of 1.44 per iteration at EP8, and 1.13-2.51 per layer. Lina reports highly skewed popularity on real requests. Our 1.9-2.2 at decode batch sizes is in range; it's higher because batches are small.
- **Moving weights after routing is viable.** ISER-MoE and FasterMoE's shadowing both do it. Their test for whether a copy can be hidden is compute per copied byte against compute rate over link bandwidth. That's our data-rate comparison inverted, and it uses nominal link bandwidth: exactly the assumption the fidelity table above tests.
- **A copy needs something to hide behind.** ISER-MoE hides it behind DeepSeek's shared expert and the receiver's own work, and says there's little headroom without a shared expert.
  - GPT-OSS has no shared expert, and an idle helper has no work of its own. So a whole-expert copy before compute would be exposed.
  - **Design consequence:** the main mechanism is row split streamed in chunks. The helper computes chunk i while pulling chunk i+1.
- **The owner's outbound path is the bottleneck when several helpers pull from it.** ISER-MoE spreads it with scatter plus multicast.
  - Our analogue is the owner's serving limit.
  - **Design consequences:** P2 models it, and relay along the ring is an option.
- **Replicas across steps are left open.** ISER-MoE replicas live for one invocation, although 74-78% of selections recur in the next iteration. Option 4 tests reuse.
- **What prior work doesn't cover:** distance (hops and link latency), decode with few tokens per expert (ISER-MoE says the generation phase is untested), and splitting within an expert.

## Why the link matters: data rate
What decides it is the **data rate**: the bytes of remote data the work needs per cycle of its own compute.
- **Below the pull rate:** the copy engine fetches ahead, the link is hidden, and distance barely matters.
- **Above it:** the helper runs at link speed, so latency and hops set the cost.

| Work | Data rate (B/cycle) | Source |
|---|---|---|
| Expert FFN, k tokens on the expert (int8 weights; rates from kernel_rates 256×288, TCM) | k=1: 8.6, k=2: 5.2, k=4: 3.3, k=8: 1.9, k=16: 1.0 | M3 rev 4 |
| Expert FFN at the real shape, k ≈ 1-2 (estimate) | about 3-4 | M6 B = 4: about 108M cycles of experts per layer step |

Remote pull rates at q32 (B/cycle):

| L | chunk | 1 hop | 2 hops | 3 hops | 4 hops |
|---|---|---|---|---|---|
| 32 | 1 MiB | 13.75 | 13.74 | 12.57 | 10.87 |
| 32 | 32 KiB | 13.13 | 12.92 | 11.93 | 9.56 |
| 83 | 1 MiB | 10.86 | 9.60 | 7.09 | 5.41 |
| 83 | 32 KiB | 9.66 | 8.57 | 6.32 | 5.01 |
| 160 | 1 MiB | 6.05 | 5.69 | 3.95 | 2.98 |
| 160 | 32 KiB | 5.50 | 5.09 | 3.62 | 2.77 |

- **An expert with a few tokens is near or above the pull rates at L ≥ 83,** so whether and how far to help depends on L.
- **An expert with many tokens is below them,** so helping pays at any L.
- **The main risk:** the real expert kernel's rate decides how big the link-sensitive region is. Phase 0 measures it at the real shape before anything else is built.

## Model and sizes
- **GPT-OSS-20B MoE layer:** hidden 2880, intermediate 2880, 32 experts, top-4.
- **One expert:** gate_up (5760 × 2880) and down (2880 × 2880), about 24.9M int8 weights. With Q8_0 scales that's about **26.4 MB**.
- **Per chip:** 4 experts per layer, about 106 MB.
- **Tokens:** each token's activation is 2880 × 4 B = 11.5 KB going in. Its output is the same size coming back.

## Ways to balance a hot expert (owner O, helper H at h hops)
1. **No balancing (EP baseline):** O computes all k tokens.
2. **Token split:** H pulls the whole expert (26.4 MB) and computes k_H of the tokens; O computes the rest.
   - H's data rate is that of k_H tokens, which is small, so this is link-bound unless k_H is large.
3. **Row split, streamed (the main mechanism):** H pulls a fraction f of the expert, the matching slices of the gate_up rows and the down columns, and computes **all k tokens** on that slice. O computes the other 1 − f. Outputs are summed at O.
   - H pulls its slice in chunks of C KiB and computes each one while the next arrives, so only the first chunk is exposed.
   - H's data rate is that of the full k, so it hides behind compute at a smaller k than token split does.
   - **Relay variant:** when two helpers share a direction on the ring, the nearer one forwards each chunk to the farther one.
4. **Replica:** hot experts from recent steps are copied ahead of time to a chosen helper's HBM, for example during attention. They're then used like a local expert, with work split as in 2 or 3.
   - The cost is copy-engine time, HBM space, and pulls wasted when the prediction misses.
5. **Distance-limited stealing (dynamic):**
   - O cuts its hot experts into row chunks.
   - Idle chips within R hops request chunks through single-writer flag slots, and O grants them between its own chunks.
   - Sweep R ∈ {1, 2, 4} and the chunk size.

## Planners and the measured best
All planners are deterministic and replicated on every chip; the routing is known on every chip after the router. The cost models are **frozen before Phase 3**: written to `results/lba/models/` with their parameters, and never refit to the runs they predict.

- **P0:** no balancing.
- **P1, link-oblivious:** water-filling over options 2 and 3 with remote weights treated as free; nearest helper first. This is a lower bound on planning, not the comparison that matters.
- **P1a, analytic:** the same water-filling with a typical analytic cost model:
  - nominal link bandwidth (16 B/cycle) plus a fixed latency of 2L per hop per transfer;
  - no in-flight limit, no size-dependent per-transfer cost, and no owner serving limit;
  - expert rates from the small-shape kernel_rates table (M3 rev 4), the way `tools/perfmodel` uses them.

  It is the model an architect would build without RTL, and the comparison that carries Aim 2.
- **P2, RTL-calibrated:** the same water-filling with costs from the F2 microbenchmarks:
  - the measured pull rate by L, hops and chunk size;
  - the exposed first chunk;
  - the owner's measured serving limit, shared by its helpers;
  - the measured expert rate at the real shape (Phase 0);
  - activation dispatch and the partial-sum return.

  It picks the option, the helper, f, C, or "don't help".
- **P2+R:** P2 plus replicas of last step's hot experts.
- **P3:** option 5 (stealing), with R and C chosen by P2's model.
- **Static baseline, frequency-balanced placement:** experts assigned to chips by routing frequency from the trace (M7 D2), with no per-step balancing.

**Measured best (the yardstick for Aims 1-2).** At each (L, B, layer), the run also executes the fixed options directly:
- row split with a helper at h ∈ {1, 2, 3, 4} hops;
- f ∈ {1/4, 1/2};
- C ∈ {16, 64, 256} KiB;
- token split with the nearest helper;
- no help.

The fastest of these is the **measured best**. It's a bounded sweep, not an exhaustive one; Phase 0's host model prunes options that can't win. A planner's **decision error** is its step time over the measured best's. Its **prediction error** is predicted step time against measured.

## Hypotheses
- **H1. Balancing pays on real routing.** P2 against P0, at B = 4-16, should cut the MoE layer's time substantially. The chip imbalance of 1.9-2.2 bounds the gain. Frequency-balanced static placement recovers only part of it, because the skew moves between steps.
- **H2. The measured best changes with L.** At small k (B = 2-4), helping at 3-4 hops pays at L32 and doesn't at L160, the useful reach shrinks, and the best chunk grows. At B ≥ 8, hot experts hide the pull at every L.
  - The size of this region depends on the expert kernel's rate (Phase 0 gate).
- **H3. P2's choices match the measured best within a few percent at every point.** P2's prediction error is within about 10%.
- **H4. Row split beats token split** whenever the helper would take fewer than all of the tokens.
- **H5. Replicas pay when hot experts persist** and copy-engine slack exists (during attention). Mispredictions cost little at L32 and more at L160.
- **H7 (the fidelity claim). P1a picks differently from the measured best where RTL effects bind:**
  - L ≥ 83 with 3-4 hops, small chunks, or several helpers on one owner;
  - its choices cost measurably more than P2's there;
  - its prediction error is large there (it is optimistic about far helpers).
  - At L32 with near helpers, P1a and P2 agree. That shows where a simple model is enough and where it isn't.

## Phases and gates
- **Phase 0. Expert kernel at the real shape and the models** (one chip on F2, through firesim-aws).
  - One expert FFN, 5760 × 2880 and 2880 × 2880 Q8_0, with weights streamed from local HBM into the TCM by hart 1.
  - Timed at k ∈ {1, 2, 3, 4, 6, 8, 12, 16} tokens, as a whole expert and as f = 1/2 and f = 1/4 row slices.
  - Use the existing VME and RVV Q8 kernels (`kernels_vme.c`; M6's expert path). Check against the reference kernel on Spike first.
  - **Gate:** if the data rate at k ≤ 2 is below about 3 B/cycle, H2 shrinks to L160 at 3-4 hops; report that and decide whether to speed up the expert kernel first (as M7 W4 would).
  - **Host model** `tools/perfmodel/lba.py`: replays the routing trace through P0-P3 and P1a.
    - It writes predictions for every (L, B, layer) to `results/lba/predict.csv`.
    - It picks the layers (D2).
    - It prunes the fixed-option sweep.
    - It lists the points where P1a and P2 disagree, which are where H7 is tested.
  - Both models are frozen here.
- **Phase 1. Link data.**
  - **Running now:** chunk sizes 4 KiB-1 MiB at L ∈ {32, 83, 160}, and the owner-side cost at q32.
  - **Added:**
    - the request/grant round trip for P3;
    - fan-in at q32 (2 and 4 helpers pulling from one owner at 1-2 hops), since the owner limit is one of the fidelity effects;
    - relay throughput (a 1-hop helper forwarding chunks to a 2-hop helper).
  - Protocol code is smoke-tested first.
- **Phase 2. `bench/moe_bal.c`** (8 chips, MAP = n8).
  - Router init first, then the hello delay.
  - Real GPT-OSS-20B Q8 weights for the chosen layers, packed per chip with `tools/pack_gptoss.py` (each chip's 4 experts per layer, about 106 MB per layer per chip) and loaded through the data-image path M6/M7 use. Confirm the load size and time on F2 for 3 layers (about 320 MB per chip) in the Phase 2 smoke test.
  - Routing replayed from the trace; activation dispatch over D2D.
  - Options 1-5, the fixed-option sweep, and planners P0-P3 and P1a, each selected per window.
  - Every output is checked against the unbalanced run and against the host reference for the same layer and tokens (tolerance per M6's rule).
  - Metasim smoke test at a tiny shape (2 chips, small experts).
- **Phase 3. F2 sweep** (q32, the same AGFI, no RTL change):
  - MoE: L ∈ {32, 83, 160} × B ∈ {2, 4, 8, 16}, about 3 layers and 8 steps each.
    - Each run holds all planners plus the pruned fixed-option sweep.
    - About 12 runs, or about 24 if the sweep must be split across runs to fit the cycle budget.
- **Phase 4. Write-up:**
  - **Decision map:** the measured best option, helper distance and chunk size against L, h and k (Aim 1).
  - **Per planner:** step time, decision error and prediction error, P1a vs P2 (Aim 2, H7).
  - **For each fidelity effect in the table above:** where it changed a decision.

## Decisions
- **D1. Expert placement for the baseline.**
  - Recommended: report both contiguous-by-id and frequency-balanced static placement. Balancing is measured against the stronger one.
- **D2. Layers.**
  - Recommended: 3 layers picked from the trace by skew (high, median, low) in Phase 0's host model, each replayed for 8 steps.
- **D3. Weights: real GPT-OSS-20B Q8 weights** (user, 2026-11-12), packed per chip and loaded as M6/M7 do.
- **D4. Routing traces.**
  - Recommended: Wikipedia only for now (enough to motivate).
  - Option: also dump chat and code prompts with `tools/dump_gptoss.py` (CPU only) to show the range.
- **D5. Attention: out of scope** (user, 2026-11-12). The study covers MoE experts only.
- **D6. Relation to M7 W2 (EP vs TP).**
  - `moe_bal.c` is standalone. If W2's EP code lands first, reuse its dispatch; otherwise W2 could reuse this.

## Log
- **2026-11-12, rev 2 Phase 0 (attention kernel): done.** `ag_block` runs at 43.8 cycles per head-timestep, 2.6× faster than M6's kernel (`results/lba/README.md`). Not used by rev 4.
- **2026-11-12, routing skew measured** (`results/lba/README.md`, `tools/lba_route_stats.py`). This led to rev 3 (the user: one skewed prompt type is enough to motivate balancing).
- **2026-11-12, Phase 1 (rev 2 gaps) on F2:** chunk sizes and owner-side cost at q32 for L ∈ {32, 83, 160}. Still useful under rev 3.
  - **Done (48/48 PASS, `results/d2dpull/README.md`, "LBA Phase 1").** 32 KiB chunks reach 88-97% of the 1 MiB rate at every L; 4 KiB chunks lose 38-53% at L ≥ 83.
  - At q32 the owner's HBM channel (12-14.8 B/cycle in total) is shared about evenly by the owner and its pullers, at any L. One puller halves the owner's stream. This caps the speedup for one hot expert and favours replicas.
  - Still to add (rev 4): the request/grant round trip, fan-in beyond 4 pullers at 2+ hops, and relay throughput.
- **2026-11-12, prior-work check added** (ISER-MoE, Lina, EPLB, FasterMoE), used as a sanity check, not as a head-to-head baseline (user). It made streamed row split the main mechanism, added relay and the owner's outbound limit to P2, and framed replicas across steps as the open question.
- **2026-11-12, rev 4:** refocused on the case for RTL fidelity.
  - Added Aims and the fidelity table.
  - Added P1a (analytic model), the measured-best sweep, decision and prediction error, and H7.
  - Phase 1 adds fan-in and relay.
- **2026-11-12, rev 4 approved.** D3: real weights. D5: attention dropped from the study. The other decisions as recommended.
- **2026-11-12, Phase 0 (rev 4).**
  - **Expert at the real shape** (`bench/expert_rate.c`, F2): compute-bound locally. It needs 6.25 / 4.46 / 3.42 / 2.75 B/cycle of weights at k = 1 / 2 / 3 / 4, and 0.81 at k = 16. That's 5.6 MAC/cycle at k = 1, 1.5× below the small-shape table P1a uses. So the link-sensitive region is k ≤ 3 at L ≥ 83.
  - The first F2 check was too strict (int8 rounding flips against outputs near zero). The split check passes the full shape on Spike, and the F2 confirmation is running.
  - **Layers (D2):** 22 / 4 / 15.
  - **Host model** (`tools/perfmodel/lba.py`, `results/lba/predict.csv`), all plans scored under P2's model:
    - P2 cuts the MoE step by 27-45% against frequency placement.
    - P1a's plans are 20-27% slower than P2's at B = 2, and within 1-2% at B = 16.
    - P1 is 42% slower at L160, B = 2.
  - **Next:**
    - an ablation of P2's components (link table, owner contention, kernel rates), to split the P1a gap by effect;
    - freezing the models;
    - then Phase 1's remaining microbenchmarks and Phase 2.
- **2026-11-12, ablation** (`results/lba/README.md`). Planning with one component analytic costs, at B = 2:
  - link: 13% at L ≤ 83 and 33% at L160;
  - owner contention: 15-20%;
  - kernel rates: 15-17%.

  At B = 4 only the kernel rates (18%) and the link at L160 (13%) matter. The errors partly cancel in P1a.
- **2026-11-12, Phase 0 correctness: resolved for LBA** (`results/lba/README.md`; LBA0c-LBA0k, 9 F2 runs).
  - Hart 0's vector stores don't invalidate its 8 KiB scalar L1. The dn "failures" came from the check reading stale scalar lines: with an L1 scrub before the check, the result is 9/9 PASS without poison. The kernel and the timings were right.
  - Scalar-dirty lines can be written back on top of vector data.
  - Rules for `moe_bal.c`:
    - no scalar stores into vector buffers;
    - scrub before any scalar read of vector data;
    - flags scalar-only and 64-B aligned;
    - a smoke test with poison written by vector stores.
  - M6/M7 risk reported to the user; their code is untouched.
- **2026-11-12, models v1 frozen** (`results/lba/models/v1/`: params.json with source-log SHA256s, plus a copy of lba.py; `LBA_FROZEN=...` reruns from it). v2 will be frozen after the remaining Phase 1 microbenchmarks, before Phase 3.
- **2026-11-12, Phase 1 done** (LBA1l, 24/24 PASS, `results/d2dpull/README.md`).
  - Request/grant round trip: about 2L + 140 at 1 hop, plus about 2L + 10 per extra hop; +27-62% while the peer pulls.
  - Relay: 0.76-0.91 of the slower leg. It beats a direct 4-hop pull by 1.5-1.6× at L ≥ 83, and ties at 2 hops.
  - Remote loads hit in hart 0's L1 (the D2D window is cached), so remote polling is not allowed.
  - Fan-in beyond 4 pullers dropped: P2's plans never use more than 3 per owner.
  - **Models v2 frozen** (`results/lba/models/v2/`). P2 relays rarely; its predictions are unchanged.

## Deferred work (not part of LBA; user 2026-11-12: write down, do later)
- **Audit M6/M7 code (`llm-bm/src/gptoss.c`, `stage_gos.c` and the kernels) for two cache hazards on the study image.** Read-only first; no changes without the user.
  1. **Vector stores leave stale scalar L1 lines on hart 0** (`results/lba/README.md`; memory `saturn-vstore-vload-hazard`). Look for:
     - scalar reads of buffers that RVV or VME code wrote (argmax over logits, router top-k, scalar softmax or norms, checks, xpoint dumps);
     - scalar stores (memset, init, poison) into buffers that vector code later writes or reads.
  2. **Hart 0's L1 caches the D2D window** (RREAD = 4 cycles, `results/d2dpull/README.md` LBA1l). Look for:
     - scalar loads of remote addresses (polling, reading partial sums or KV from another chip);
     - whether any vector or VME load of a remote address can hit stale lines.
  - **For each hit, record:** the buffer, the writer and reader paths, whether the line could have been scalar-cached earlier, and whether the existing golden or xpoint check would catch a few wrong elements.
  - **Candidate explanations to test:** the p2-base-n8 one-step wrong RECX (`results/m6/fixcheck-f2/n8p3fix-followup/`), and the g9 corruption ([[iris-g9-staging-stall]]).
  - **RTL follow-up (user's call):** check whether the L2 probes the Shuttle L1 on Puts from the same tile's vector unit, and whether the D2D window's PMA marks it cacheable.
- **2026-11-12, Phase 2 built** (user: "keep going"). Smoke tests so far: Spike PASS, the 2-chip metasim is at firesim-aws.
  - **`tools/pack_lba.py` → `models/lba/lba-c{1..8}.img`** (layout `llm-bm/include/lba_img.h`), loaded at 0x8400_0000 per chip:
    - each chip's 4 experts per layer (frequency placement), exact Q8 from MXFP4, in a split-friendly layout: 15 slices of 192 intermediate units, so every row split is one contiguous range of 34,560-B chunks for gate_up and one for down;
    - the replayed steps (routing from `route_ids.npy`, the same tokens as lba.py);
    - fp64 host references per expert and step.
  - **Deviation 1, MoE input:** the dumps hold only the block input, so the MoE input is a stand-in, the block input x_in through the layer's post-attention RMSNorm. Timing doesn't depend on the values; the check compares against the reference for the same inputs.
  - **Deviation 2, executable grid (models v3):** C is fixed at one chunk (about 32 KiB) and f moves in 1/15 steps (both v2 values were finer). This costs P2 almost nothing in prediction (0.548 → 0.549 at L32, B = 2). It also drops the chunk-size sweep (C ∈ {16, 64, 256} KiB) from the measured best. LBA Phase 1 showed 32 KiB within 3-12% of 1 MiB.
  - **Fixed options (the measured-best yardstick):** row split at h ∈ {1, 2, 3, 4} hops with f ∈ {4/15, 8/15}, or token split to a 1-hop helper. Each is applied to every expert on chips above the mean load. Predicted 0.67-0.84 of P0, against P2's 0.55-0.73, so the analysis also reports the best over all executed plans.
  - **`lba.py export` → `results/lba/plans-v3/plans-L{32,83,160}.h`:** 13 plans (P0, P1, P1a, P2, 9 fixed) × 3 layers × 4 B × 8 steps = 1248 per L. That predicts about 19-20 G cycles per L before checks.
  - **`bench/moe_bal.c`:** a plan executor.
    - Hart 1 runs an op list: activation pulls, weight chunks into a 3-slot TCM ring, then partial pulls.
    - Hart 0 computes help items first, then its own items, then merges.
    - Flags are monotonic per step (stored remotely, polled locally, 64-B lines).
    - Cache rules: buffers are vector-only or scalar-only. Bias, SwiGLU, quantize and the adds are RVV in the bench, because the kernels_ref versions are scalar code on vector-written buffers. The check runs after an L1 scrub.
    - Spike (small shape): P0 with hart 0 alone and with hart 1 as the copy engine, both 12/12 PASS, maxerr about 5e-7 of rms.
  - **Not yet:** P2+R (replicas) and P3 (stealing), which need on-chip protocol work beyond plan execution. They come after the F2 sweep of the host-planned plans.
- **Deferred-audit addition:** `k_bias_add`, `k_swiglu_clamp` and `k_axpy` (kernels_ref.c) compile to scalar loops, and `gptoss.c` runs them on hb and y, which the VME just wrote. `k_quantize_q8` memsets all-zero groups with scalar stores. Add these to the M6/M7 audit above.
- **2026-11-12, Phase 2 smoke tests pass.**
  - **LBA2s:** 2-node F2 at the tiny shape (no n8 metasim exists on the build host, and a metasim would take 5-18 h). 69/69 MBCHK PASS over P0, row split and token split, with helpers in both directions (`results/lba/phase2-smoke/`).
  - **Real chip-1 image on Spike** (one P0 step, expert 11, k = 2, 810 chunks): PASS, maxerr 4.6e-6 of rms.
  - **Images:** `models/lba/lba-c{1..8}.img` (331-334 MiB). The 24 F2 ELFs are in `llm-bm/build-n8-mbal/`.
  - **Next:** size the Phase 3 sweep against the measured F2 rate.
- **2026-11-13, Phase 3 blocked by a ring deadlock; resumed with neighbour-only helpers** (`results/lba/README.md`).
  - LBA3 (L83) hung at the first plan with distant helpers.
  - LBA3c: all 8 chips pulling at once from 2 hops away deadlocks the ring, with either tie-break; 1-hop concurrent pulls are fine.
  - **User decision: neighbours only.** Every bulk transfer is 1 hop (`lba.py` MAXHOP = 1; fixed options F-r1-{2,4,6,8}/15 and F-tok).
  - Plans `results/lba/plans-v4/`, ELFs `llm-bm/build/bench/lba4/`.
  - Predicted (lean subset, under P2's model): P2 at 0.69-0.78 of P0, against 0.55-0.73 with 4-hop helpers. P1a is now within about 4% of P2 at B = 2 and about 1% at B = 8, so H7 has less room.
  - The "how far to reach" question is out of scope on this fabric.
- **2026-11-13, write-up framing (user: reviewers may call the latencies unrealistic).**
  - **State the finding as a turning point in a ratio, not a latency:** balancing decisions change where the helper's pull rate (link bandwidth, round trip, in-flight depth) falls to the kernel's weight consumption rate (compute speed, expert shape).
  - **Our numbers, 1 hop at q32:**
    - pull rate 13.7 / 10.9 / 6.0 B/cycle at L32 / 83 / 160;
    - the expert consumes 6.25 B/cycle at k = 1;
    - the local HBM stream runs at 12.8 B/cycle.
  - **Faster engines move the turning point to smaller L.** With about 2.2× compute, L32 behaves like L160 does today, as long as HBM keeps up (above about 12.8 B/cycle, owners become memory-bound first).
  - **Plot results against pull ÷ consumption,** with L as the knob, and keep L83 as the measured anchor.
  - **Say "link performance", not latency alone:** at small L the limit is bandwidth.
  - **The fidelity argument survives at any L:** the analytic model gets the ratio wrong through the kernel rate (8.6 vs 5.6 MAC/cycle) and owner contention.
  - **Deferred test (not now):** emulate faster compute by throttling the kernel's work per chunk, and run at L32. Check that it reproduces L160's decisions.

### 2026-11-13 — LBA4 L83 done
- 324 plan-steps, no hang. Means over (layer, step):
  - P2 at 0.72/0.76/0.78 of P0 (B 2/4/8) and 0.90–0.93 of the best fixed option.
  - P2 is within 1.4% of the best executed plan.
  - P1a's plans are 2–2.5% slower.
  - Model error: P2 +9–15%, P1a −16–29%. See results/lba/README.md.
- 63 check FAILs are single Q8 rounding flips (fp32 vs fp64 near a .5 boundary), confirmed on Spike and by the predicted flip magnitude. Not a hardware problem. A later tolerance fix (allow a 1-LSB hact flip) is optional.
- L160 reduced (B 2/4) is running.

### 2026-11-13 — LBA4 L160 done; farm stopped
- Results: see results/lba/README.md. P2 at 0.74/0.77 of P0 (B2/4), within 1.1% of the best executed plan.
- The schedule shifts with link performance:
  - F-r1-8 goes from a 7% gain to a 3% loss (B2).
  - P2 offloads less.
  - The plan-quality gap of the simple P1a model grows from about 2% to about 4%.
- Phase 3 is complete for the lean scope. Deferred: L32 / compute-throttle, check-tolerance fix.

### 2026-11-13 — LBA5: L300 (user: see if the turning point becomes clearer)
- **L300 link microbenchmarks (F2, all PASS):**
  - 1-hop pull rate 3.0 B/cycle at 32 KiB and 3.3 at 1 MiB.
  - Idle round trip 741 / 1351 / 1965 / 2571 cycles at 1–4 hops.
- **Models v3 frozen** (`results/lba/models/v3`): v2 plus the L300 tables. It reproduces the plans-v4 L83/L160 plans byte for byte. `lba.py` now reads the latency list from LBA_LS.
- **Plans and ELFs:** plans-v5 (L300); ELFs `llm-bm/build/bench/lba5` (B 2/4, 4 steps).
- **Run:** 216 plan-steps, no hang, 2.41 G cycles. Same 36 benign check FAILs as L160.
- **Result: L300 is past the turning point.**
  - The analytic planner's schedules are 1.05 / 0.98 of no balancing (B 2/4), 27% / 19% slower than the RTL-calibrated planner's.
  - The RTL-calibrated planner reaches 0.825 / 0.829 and keeps 44–57% of experts local.
  - Fixed split 8/15 drops to 0.71×.
  - See `results/lba/WRITEUP.md` (now L83/L160/L300) and `results/lba/figs/`.
