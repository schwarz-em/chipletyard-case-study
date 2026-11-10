# M6 model predictions: one GPT-OSS layer + classifier (plans/M6.md S5)

`tools/m6_predict.py` → `predict-gos.csv` (532 rows: 504 layer = 252 per placement policy, + 28 classifier). Model code: `tools/perfmodel/gptoss.py`; tests: `tools/perfmodel/tests/test_gptoss.py`. Written before any gate-4/5 F2 run.

## What the model does

| Piece | How it is modelled | Status |
|---|---|---|
| Chunks, packed bytes | `place.c place_chunking` port (split along n: 4 row blocks × 10 groups = 46080 B at n = 2880; router 48384/48384/6912) | exact; tests match the binary's `DMA` counters (C = 0: 141,937,920 / attention 29,859,840 / router+expert 28,097,280; C = 4 MiB: 4,193,280 sp + 137,744,640 HBM; attention-only C = 2 MiB: 2,073,600 + 27,786,240) |
| Placement (D4, `-P`) | `place_priority` port, column `place`. 0: wq wk wv wo, experts by descending pick count over all dumped tokens of the layer (ties by id; gate_up then down), router. 1: experts first, then wq wk wv wo, router. Stops at the first chunk that doesn't fit | exact (test: `-P 1 -C 16 MiB` on L13 = GU(5) 364/405 chunks, nothing else, as the binary's `-X 1`). The same order for all routing modes (the image's `expert_order`) |
| Staging | discrete-event `timing._simulate`: every chunk (resident: spad→TCM, spilled: HBM→TCM) through the 2-slot ring in compute order; expert chunks can't start before the router's top-k ends (`Task.fence`, `stage_post_experts`); each step starts with the ring full (the next prefix is queued during the experts) | as M4/M5 |
| Routing | fixed: 0–3. uniform: the binary's xorshift64, seed 1, same draw sequence (incl. warm-up step), so the same expert sets as the run. model: HF router picks `route_ids.npy[layer, b, pos]` for passages b < B at the 16 timed tokens | `experts_mean` = mean distinct experts per step |
| Expected bytes (`*_exp`) | spilled attention + router + Σ_e P(e used)·spilled(e). uniform: P = 1 − (1 − 4/E)^B. model: p_e = per-token pick frequency over all 8 × 2112 dumped tokens, union under independence 1 − (1 − p_e)^B | analytic; `hbm_bytes` is the simulated mean over the 16 timed steps |
| Steps | 17 steps at pos0..pos0+16 (`--ntok 17`); step 0 = warm-up; FWD = mean of steps 1..16 (min/max in `fwd_min`/`fwd_max`). Attention over min(pos+1, 128) (sliding, layer 12) or pos+1 (full, layer 13) | |
| Matmul compute | M4 measured `matmul_macs` (B=1 8.49, B=4 12.59 MAC/cycle, 256×288 packed, 9 groups/row ≈ the 10-group slices here) | measured, not at these shapes |
| Attention | 52 cycles per (seq, head, timestep) = M4's 39 at head_dim 48 × 64/48; KV read in place from DRAM, bound below by unique KV bytes / 8 B/cycle (never binds here) | **assumed** (`params/gptoss_layer.yaml`) |
| Small ops | rmsnorm, quant, residual, swiglu: M3 measured slopes; bias / axpy 0.7, rope 2.0, top-k 20 cycles per element; RoPE tables 6400 cycles/step; 230 cycles per op | bias/axpy/rope/top-k **assumed** |
| HBM | q32: 13.7 B/cycle (`iris_m6.yaml`, F2). q8: 5.11 B/cycle (`iris_m6_q8.yaml`, metasim 41984 B in 8222 cycles) | measured |
| C | per-layer `-C`; `C_chip_MiB` = L × C (L = 24 for 20B). Classifier: its own binary, C is the chip's | |
| bound | `memory` if FWD > 1.05 × hart-0 compute busy (hart 0 waits on staging > 5% of the step), else `compute` | |

## Key numbers (20B, cycles per step, place = 0)

| Point | q32 C=0 | q32 C=16 MiB | q8 C=0 | q8 C=16 MiB |
|---|---|---|---|---|
| L13 full, pos 2048, B=1 (all routings) | 21.98M compute | 21.98M compute | 34.93M memory | 33.41M memory |
| L13 full, pos 128, B=1 | 15.59M compute | 15.59M compute | 28.54M memory | 27.02M memory |
| L12 sliding, pos 2048, B=1 | 15.56M compute | 15.56M compute | 28.51M memory | 26.99M memory |
| L13 full, pos 2048, B=4 fixed / model / uniform | 68.5 / 116.0 / 144.7M | same | same (compute) | same |
| classifier B=1 | 68.2M compute | 68.2M | 128.0M memory | 126.5M memory |
| classifier B=4 | 184.1M compute | 184.1M | 184.1M compute | 184.1M |

L13 pos 2048 B=1 q32 phases: gate_up 7.82M, down 3.91M, attention 6.85M, qkv 1.74M, wo 1.39M; the rest ~0.3M.

## Findings to check on F2

1. **At q32 the layer is compute-bound at every C** (B = 1 GEMV consumes ~9.6 B/cycle < 13.7), so the capacity curve is flat. At q8 the C = 0 → 16 MiB gain is 4–5% (B = 1). At B = 4 both confs are compute-bound.
2. **For C ≤ 16 MiB per layer, routing doesn't change B = 1 results.** Attention is first in the D4 order and is 28.5 MiB, so no expert chunk is ever resident in the M6 C list; all three modes read 4 spilled experts. Routing matters only through the B = 4 union (fixed 4, model ~8–10, uniform ~13.4 distinct experts) and for hypothetical C > 28.5 MiB per layer (`m6_predict.py --caps 32 64 128 256 384`: at q8, B = 1, L13 pos 2048, model routing reaches 26.2M at 128 MiB and 22.5M at 384 MiB vs 29.6M fixed and 31.1M uniform at 128 MiB; fixed loses to model because experts 0–3 are not the hottest of layer 13).
3. **Attention at pos 2048 is 31% of the B = 1 q32 step** under the assumed 52 cycles per head-step. This is the least certain term; gate 3's attention-only run (`-o 1`) calibrates it.

## Experts first (`place` = 1)

At ≤ 16 MiB per layer only part of the hottest expert fits (20B: 16 MiB / 46080 B = 364 of GU's 405 chunks; L12: expert 17, L13: expert 5), so experts-first trades a guaranteed saving (attention, read every step) for a saving only on steps that pick that expert.

| 20B, FWD at C = 16 MiB/layer (P0 / P1) | model | fixed | uniform |
|---|---|---|---|
| L13 pos 2048, B=1, q8 | 33.41M / 34.45M | 33.41M / 34.93M (= C 0) | 33.41M / 34.74M |
| L12 pos 2048, B=1, q8 | 26.99M / 26.97M | 26.99M / 28.51M (= C 0) | 26.99M / 28.41M |
| L13 pos 128, B=1, q8 | 27.02M / 27.00M | 27.02M / 28.54M | 27.02M / 28.35M |
| any layer, B=1, q32 | flat (compute-bound, ≤ 1.6k cycles apart) | flat | flat |
| any layer, B=4, q32 and q8 | identical (compute-bound) | identical | identical |

- **B = 1, q8:** experts-first never beats attention-first in the M6 C list. With model routing it ties when the hottest expert is picked on nearly every timed step (L12's expert 17 is picked by 96% of all tokens; L13 pos 128 also ties) and loses at L13 pos 2048, where expert 5 is used in about 5 of the 16 timed steps (mean HBM bytes 136.7 MB vs 125.2 MB). Fixed routing (experts 0–3) never reads the resident expert, so P1 = C 0. Uniform reads it with P = 4/32 per step, so P1 is close to C 0.
- **B = 4:** compute-bound at both confs, so placement doesn't change FWD; P1 still cuts HBM bytes, e.g. uniform 389.4 MB (P0) vs 399.8 MB (P1) at L13.
- **q32:** compute-bound everywhere; placement doesn't matter.
- Experts-first pays off only once C holds several whole hot experts (`--caps` above 16 MiB).

## Not modelled
- A per-chunk kernel call overhead beyond the measured end-to-end matmul rate (405 + 207 chunks per expert).
- DRAM contention between the KV reads (hart 0) and the copy engine.
- The 16 MiB clamp: the binary clamps `-C` to the scratchpad, so `--caps` above 16 MiB is hypothetical only.
