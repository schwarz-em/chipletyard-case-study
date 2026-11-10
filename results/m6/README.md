# M6 results: one GPT-OSS layer on the study chiplet (FireSim F2)

Plan: `plans/M6.md`. All numbers below are F2 target cycles: D1 image `f2_iris_study_16mb_m6d1` (agfi-03368b7c40f7f38c6, 16 MiB scratchpad, 6 GiB DRAM). The runs use the final ELFs (tiled attention, `vfirst` through memory, hart-1 watchdog), and every layer point runs 1 warm-up step + 3 timed steps (`hang-workaround.md`). Inputs are real: wikitext-103 test articles, with the HF teacher-forced hidden states and KV at position 2048 (and 128 for b1).

- HBM confs: q32 = 13.7 B/cycle; q8 = 4.21 B/cycle (F2 1 MiB stream).
- C is the scratchpad budget for this layer's weights. Placement P0 puts attention first, P1 hottest experts first.
- Status: **draft**. Gates 5-6 are done (b3 partial: see below). Gate 9 (N = 4) is complete.

## Gates
| gate | result |
|---|---|
| 0a / 0b | PASS (m6fix cycle-identical; +loadmem-bin at 9.3 MB/s) |
| 1 | semantics exact (fp64 9e-7 vs HF); Q8 layer output within the Q8 bound; top-4 agreement 271/272 (20B), 268/272 (120B) (`gate1/`) |
| 2 | PASS: Spike staged runs identical to unstaged (`gate2/`) |
| 3 | metasim (hbm-investigation, Ifix, pre-fix ELFs). Expert-only: ROUTE identical to Spike; RECX x[0] 1 ulp off (-15.072598 vs -15.0725975), sum\|x\| identical, so it passes the gate 4-6 rule (Saturn reduction order), not bit-exact. Attention-only: no output after PLACE for 10 h (killed at 14.6 h), probably the hart-0 wedge (untiled attention, no watchdog). Superseded by gates 4-6 on F2; not rerun (user: long runs go to F2, not metasim) |
| 4 | PASS: placement points bit-identical; sum\|x\| within 5.7e-5 of Spike (`gate4-f2/`) |
| 5 | 73 points: 0 FAIL/XDIFF (`gate5-f2/points.csv`). b3 is partial: it hung twice on q8, and 4 points from b3r pass (`points-b3r-partial.csv`); C = 0 and C = 4 MiB route model/fixed are missing |
| 6 | complete: 27 points, 0 FAIL/XDIFF (`gate6-f2/points.csv`, `points-d4.csv`) |
| 9 | N = 4 ring, 20B L13, final kernels. q8: 8/8 points, XH identical on all chips, sum\|x\| within 9.6e-5 of the single-chip golden (`gate9-f2/q8/`). q32: points 0-3 clean, then it hung at point 4 step 2 (rank 0 went silent; the other ranks waited in all-reduce 38). The rerun with C reversed (`n4r`) ran C = 16 MiB and 8 MiB clean (`gate9-f2/q32r/`): 8/8 points, 0 bad |
| 8 | PASS on the gate-8 ELFs (N=3, N=4 ring); predates the hang fixes (`gate8-f2/`) |

Correctness rule (gates 4-6):
- Points of one F2 run that differ only in placement must be bit-identical, and they are, at every point.
- Each point must be within 1e-3 (sum\|x\|, same experts) of the Spike golden. F2 can't be bit-identical to Spike, because Saturn orders `vfredusum` differently (as in M4). Max sum_rel is 9.6e-5. The classifier is bit-identical.

## Per layer-step (FWD cycles, B = 1, pos 2048, model routing, P0)

| layer | conf | C = 0 | C = 0.67 MiB | C = 16 MiB | gain at 16 MiB | model at C = 0 |
|---|---|---|---|---|---|---|
| 20B L13 (full) | q32 | 33.89M | 33.85M | 33.86M | 0.1% | x0.997 |
| 20B L13 (full) | q8 | 51.34M | 51.25M | 49.26M | 4.0% | x1.001 |
| 20B L12 (sliding) | q32 | 19.83M | — | 19.83M | 0 | x0.998 |
| 20B L12 (sliding) | q8 | 37.30M | 37.22M | 35.23M | 5.6% | x1.004 |
| 120B L19 (full) | q32 | 34.10M | — | 34.11M | 0 | x1.002 |
| 120B L19 (full) | q8 | 51.60M | 51.52M | 49.55M | 4.0% | x1.005 |
| 120B L18 (sliding) | q8 | 37.39M | 37.30M | 35.31M | 5.6% | x1.004 |
| classifier | q32 | 75.03M | — | 75.05M | 0 | x0.996 |
| classifier | q8 | 155.26M | — | 153.19M | 1.3% | x1.000 |

- **q32 is compute-bound.** The copy engine keeps ahead and WAIT is 0, so capacity buys nothing.
- **At q8 the layer is stream-bound** (about 142 MB of weights per step), and each resident MiB saves about 0.12M cycles.
- **Attention is 14.65M cycles per step at pos 2048,** whichever HBM conf. That's about 112 cycles per head-timestep with the tiled kernel; the sliding layer takes 0.63M.

## Placement and routing (q8, B = 1, L13)
- Experts-first (P1) with **model** routing on 20B L12 (sliding) matches attention-first: 35.22M at 16 MiB, against 37.30M at C = 0 (b3r).
- Experts-first (P1) with **model** routing gains nothing on the 20B L13 tokens (a2: HBM bytes stay at 141.9 MB at every C). The hottest experts over the whole dump aren't the ones these 17 tokens pick.
- On the 120B L19 tokens they are picked: d2 at 16 MiB saves 16.8 MB per step and 4.0%.
- **Fixed** routing (experts 0-3) never hits the hot set under P1 (a3 flat).
- **Uniform** routing hits it in proportion (a4r: 1.4% at 16 MiB).
- **Attention-first (P0) gives the steady 4%,** because attention weights are touched every step.

## B = 4
- At B = 4, q8 and q32 run alike: 167M (model routing), 112M (fixed), 205M (uniform) per step. Attention (59.2M) and the expert matmuls dominate, and capacity changes nothing.
- The model is 2-7% high here (it overestimates the distinct experts' matmul cost at B = 4). The 120B B = 4 point is within 1%.

## Per token (20B, B = 1, pos 2048, model routing: 12 full + 12 sliding layers + classifier)
| conf | C = 0 | 16 MiB spread over 24 layers (0.67 MiB each) | 16 MiB in every layer (384 MiB chip) |
|---|---|---|---|
| q32 | 719.7M | ~719.6M | 719.4M |
| q8 | 1218.9M | 1216.9M (-0.16%) | 1169.1M (-4.1%) |

120B (18 full + 18 sliding + classifier), q8: 1757.1M at C = 0; 1754.1M at 0.67 MiB per layer (-0.17%; 16 MiB over 36 layers is only 0.44 MiB each).

**One chip's 16 MiB scratchpad is negligible for GPT-OSS-20B,** whose weights are about 13 GB: 0.16% per token at q8, and nothing at q32. The SRAM lever only matters when the per-layer budget grows by orders of magnitude, through multi-chip (gate 9, M7) or much larger SRAM.

## N = 4 tensor-parallel (gate 9, 20B L13, pos 2048, model routing, P0; FWD = max over chips per step)
| conf | B | C = 0 | 4 MiB | 8 MiB | 15.5 MiB/chip | gain |
|---|---|---|---|---|---|---|
| q8 | 1 | 12.49M | 11.98M | 11.68M | 11.47M | 8.2% |
| q8 | 4 | 41.01M | 40.94M | 40.92M | 40.92M | 0.2% |
| q32 | 1 | 8.51M | 8.51M | 8.51M | 8.51M | 0 |
| q32 | 4 | 40.82M | 40.83M | 40.81M | 40.80M | 0 |

- **With 4 chips the per-chip weight stream is a quarter,** so the 15.5 MiB per chip (62 MiB in all) covers a bigger share of the layer. At q8, B = 1, the gain is 8.2%, against 4.0% on one chip.
- **q32 is compute-bound at N = 4 too:** flat at every C.
- **B = 4 is compute-bound** (attention and expert matmuls), so capacity changes nothing there, as on one chip.
- **The TP model is high:** about 7% at B = 1 and 18% at B = 4 (q32 B = 1 runs 9% under it). The collective and per-shard compute terms need recalibrating on these points; that is left for M7.

## Model vs F2
- Single-sequence points are within 0.3-1.4% (mostly <0.5%), after recalibrating attention on the final kernel (`tools/perfmodel/params/gptoss_layer.yaml`).
- The 4-sequence points: 7% high for 20B with model and uniform routing, 2.3% with fixed, and 1% for 120B.
- Predictions: `predict-gos.csv`.

## Known issues
- **F2 hart-0 wedge:** see `hang-workaround.md` and `diag3/README.md`. The root cause is open (RTL); M7 needs a metasim/waveform reproduction.
- **Gate 8 ran on pre-fix ELFs** (untiled attention, 17 steps). Its numbers aren't comparable with the tiled kernel here, so it needs a rerun with the final code.
