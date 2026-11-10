# M6 model predictions: one GPT-OSS layer + classifier (plans/M6.md S5)

`tools/m6_predict.py` → `predict-gos.csv` (540 rows: 504 single-chip layer rows = 252 per placement policy, 8 TP rows for the gate-8 point, 28 classifier). Model code: `tools/perfmodel/gptoss.py`; tests: `tools/perfmodel/tests/test_gptoss.py`. Kernel costs calibrated on the gate-8 F2 run (N = 3 TP, `results/m6/gate8-f2`); gate 4/5 not yet run.

## What the model does

| Piece | How it is modelled | Status |
|---|---|---|
| Chunks, packed bytes | `place.c place_chunking` port (split along n: 4 row blocks × 10 groups = 46080 B at n = 2880; router 48384/48384/6912) | exact; tests match the binary's `DMA` counters (C = 0: 141,937,920 / attention 29,859,840 / router+expert 28,097,280; C = 4 MiB: 4,193,280 sp + 137,744,640 HBM; attention-only C = 2 MiB: 2,073,600 + 27,786,240) |
| Placement (D4, `-P`) | `place_priority` port, column `place`. 0: wq wk wv wo, experts by descending pick count over all dumped tokens of the layer (ties by id; gate_up then down), router. 1: experts first, then wq wk wv wo, router. Stops at the first chunk that doesn't fit | exact (test: `-P 1 -C 16 MiB` on L13 = GU(5) 364/405 chunks, nothing else, as the binary's `-X 1`). The same order for all routing modes (the image's `expert_order`) |
| Staging | discrete-event `timing._simulate`: every chunk (resident: spad→TCM, spilled: HBM→TCM) through the 2-slot ring in compute order; expert chunks can't start before the router's top-k ends (`Task.fence`, `stage_post_experts`); each step starts with the ring full (the next prefix is queued during the experts) | as M4/M5 |
| Routing | fixed: 0–3. uniform: the binary's xorshift64, seed 1, same draw sequence (incl. warm-up step), so the same expert sets as the run. model: HF router picks `route_ids.npy[layer, b, pos]` for passages b < B at the 16 timed tokens | `experts_mean` = mean distinct experts per step |
| Expected bytes (`*_exp`) | spilled attention + router + Σ_e P(e used)·spilled(e). uniform: P = 1 − (1 − 4/E)^B. model: p_e = per-token pick frequency over all 8 × 2112 dumped tokens, union under independence 1 − (1 − p_e)^B | analytic; `hbm_bytes` is the simulated mean over the 16 timed steps |
| Steps | 17 steps at pos0..pos0+16 (`--ntok 17`); step 0 = warm-up; FWD = mean of steps 1..16 (min/max in `fwd_min`/`fwd_max`). Attention over min(pos+1, 128) (sliding, layer 12) or pos+1 (full, layer 13) | |
| Matmul compute | M4 `matmul_macs` table (B=1 8.49, B=4 12.59 MAC/cycle) × a chunk-shape scale from gate 8: 0.906 for split chunks (P = 4 row blocks × 10-group slices: gate_up 7.71, qkv 7.63 MAC/cycle) and 0.742 for one-row-block chunks (P = 1, n = 960–1536: down 6.22, wo 6.38). Single-chip shapes are all P = 4 except the router | B=1 measured on F2 (TP shards); B=4 assumes the same scale |
| Attention | 209 cycles per (seq, q head, timestep): gate 8 chip 1, 10.30M per step / 24 heads / ~2057 timesteps (chip 3: 196). K/V come from DRAM through the caches, ~512 B per head-timestep ≈ 2.45 B/cycle | measured at full attention, ctx ~2049. For the sliding layer and pos 128 (≤ 145 timesteps) it is extrapolated and probably high: the K/V of a head group (≤ 145 × 512 B) may stay in cache (M4 in-TCM: 39–58) |
| Small ops | rmsnorm, quant, residual: M3 measured RVV slopes. From gate 8 (scalar kernels; fits from chip 1 vs chip 3): bias 16.9, rope 20.3, clamped SwiGLU 147 cycles per element (the rest of the eltwise phase), RoPE tables 4900 cycles/step. axpy = bias and top-k 20/element are assumed; 230 cycles per op | eltwise fits chip 1's 1.167M per step exactly by construction |
| HBM | q32: 13.7 B/cycle (`iris_m6.yaml`, F2). q8: 5.11 B/cycle (`iris_m6_q8.yaml`, metasim 41984 B in 8222 cycles) | measured |
| TP (`piece` = layer-tpN, `tp`) | rank 0's shard as `pack_gptoss.py --tp N` writes it (N = 3: 24 q heads, 3 KV, 30 of 90 groups; N = 4: 16 q heads, 23 groups); router replicated; two all-reduces of 2880 fp32 (after wo, after the MoE sum; they replace the residual adds): direct push for N = 3, ring for N = 4, M5 collective costs (`iris_measured.yaml`). Rank 0 is the critical path. Gate-8 point only: L13 pos 2048, B = 1, model routing, C ∈ {0, 15.5 MiB} per chip | |
| C | per-layer `-C`; `C_chip_MiB` = L × C (L = 24 for 20B). Classifier: its own binary, C is the chip's | |
| bound | `memory` if FWD > 1.05 × hart-0 compute busy (hart 0 waits on staging > 5% of the step), else `compute` | |

## Gate 8 check (N = 3 TP, F2)

| 20B L13 pos 2048, B=1, model routing, q32 | F2 (chip 1, steps 1..16) | model (rank 0) |
|---|---|---|
| FWD, C = 0 | 17.76M | 17.72M |
| FWD, C = 15.5 MiB | 17.77M | 17.72M |
| HBM bytes per step, C = 0 / 15.5 MiB | 48,625,920 / 35,858,880 | 48,625,920 / 35,858,880 (exact) |
| attention / gate_up / down / eltwise | 10.30 / 2.87 / 1.78 / 1.17M | 10.32 / 2.88 / 1.76 / 1.17M |
| qkv / wo / comm | 0.72 / 0.69 / 0.07M | 0.72 / 0.70 / 0.04M |

The phase rates were fitted to this run, so the FWD agreement is a consistency check, not a validation. q8 at N = 3: 21.15M (C = 0) and 20.26M (15.5 MiB), memory-bound. **N = 4 (ring) prediction:** 12.52M at q32 (both C), 15.07M / 14.29M at q8.

## Key numbers (20B, single chip, cycles per step, place = 0)

| Point | q32 C=0 | q32 C=16 MiB | q8 C=0 | q8 C=16 MiB |
|---|---|---|---|---|
| L13 full, pos 2048, B=1 (all routings) | 46.76M compute | 46.76M compute | 58.16M memory | 56.82M memory |
| L13 full, pos 128, B=1 | 21.08M compute | 21.08M compute | 32.48M memory | 31.14M memory |
| L12 sliding, pos 2048, B=1 | 20.96M compute | 20.96M compute | 32.35M memory | 31.01M memory |
| L13 full, pos 2048, B=4 fixed / model / uniform | 165.6 / 230.6 / 270.0M | same | same (compute) | same |
| classifier B=1 | 75.3M compute | 75.3M | 128.0M memory | 126.7M memory |
| classifier B=4 | 203.1M compute | 203.1M | 203.1M compute | 203.1M |

L13 pos 2048 B=1 q32 phases: attention 27.52M, gate_up 8.63M, down 4.31M, eltwise 2.62M, qkv 1.92M, wo 1.53M; the rest ~0.2M.

## Findings to check on F2

1. **At q32 the layer is compute-bound at every C** (B = 1 matmuls consume ~8.7 B/cycle < 13.7), so the capacity curve is flat. At q8 the C = 0 → 16 MiB gain is 2–4% (B = 1): the weight stream is memory-bound but attention (DRAM K/V, not staged) is a fixed term. At B = 4 both confs are compute-bound.
2. **For C ≤ 16 MiB per layer, routing doesn't change B = 1 results.** Attention is first in the D4 order and is 28.5 MiB, so no expert chunk is ever resident in the M6 C list; all three modes read 4 spilled experts. Routing matters only through the B = 4 union (fixed 4, model ~8–10, uniform ~13.4 distinct experts) and for hypothetical C > 28.5 MiB per layer (`m6_predict.py --caps 32 64 128 256 384`: at q8, B = 1, L13 pos 2048, model routing reaches 50.5M at 128 MiB and 47.2M at 384 MiB vs 53.5M fixed and 54.8M uniform at 128 MiB; fixed loses to model because experts 0–3 are not the hottest of layer 13).
3. **Attention at pos 2048 is 59% of the single-chip B = 1 q32 step** (209 cycles per head-timestep, measured), and 58% at N = 3. It reads K/V from DRAM at ~2.45 B/cycle, not through the staging path, so SRAM capacity doesn't touch it. Short-context attention (sliding layer, pos 128) is extrapolated from the long-context rate.

## Experts first (`place` = 1)

At ≤ 16 MiB per layer only part of the hottest expert fits (20B: 16 MiB / 46080 B = 364 of GU's 405 chunks; L12: expert 17, L13: expert 5), so experts-first trades a guaranteed saving (attention, read every step) for a saving only on steps that pick that expert.

| 20B, FWD at C = 16 MiB/layer (P0 / P1) | model | fixed | uniform |
|---|---|---|---|
| L13 pos 2048, B=1, q8 | 56.82M / 57.74M | 56.82M / 58.16M (= C 0) | 56.82M / 57.99M |
| L12 pos 2048, B=1, q8 | 31.01M / 31.00M | 31.01M / 32.35M (= C 0) | 31.01M / 32.27M |
| L13 pos 128, B=1, q8 | 31.14M / 31.12M | 31.14M / 32.48M (= C 0) | 31.14M / 32.31M |
| any layer, B=1, q32 | flat (compute-bound) | flat | flat |
| any layer, B=4, q32 and q8 | identical (compute-bound) | identical | identical |

- **B = 1, q8:** experts-first never beats attention-first in the M6 C list. With model routing it ties when the hottest expert is picked on nearly every timed step (L12's expert 17 is picked by 96% of all tokens; L13 pos 128 also ties) and loses at L13 pos 2048, where expert 5 is used in about 5 of the 16 timed steps (mean HBM bytes 136.7 MB vs 125.2 MB). Fixed routing (experts 0–3) never reads the resident expert, so P1 = C 0. Uniform reads it with P = 4/32 per step, so P1 is close to C 0.
- **B = 4:** compute-bound at both confs, so placement doesn't change FWD; P1 still cuts HBM bytes, e.g. uniform 389.4 MB (P0) vs 399.8 MB (P1) at L13.
- **q32:** compute-bound everywhere; placement doesn't matter.
- Experts-first pays off only once C holds several whole hot experts (`--caps` above 16 MiB).

## Not modelled
- Per-chunk kernel overhead beyond the gate-8 chunk-shape scales.
- Skew between the two 24-head chips at N = 3 (F2 comm 73.5k per step vs 44k modelled).
- DRAM contention between the KV reads (hart 0) and the copy engine.
- The 16 MiB clamp: the binary clamps `-C` to the scratchpad, so `--caps` above 16 MiB is hypothetical only.
