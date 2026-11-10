# M6 gate 1: hosted C reference layer vs Hugging Face (2026-11-09)

Setup:
- Model: gpt-oss-20b, layers 12 (sliding, window 128) and 13 (full).
- Inputs: real S4 dumps (tools/dump_gptoss.py). HF transformers 5.22.2, fp32 CPU, eager attention, teacher-forced over 8 wikitext-103 test articles × 2112 tokens.
- Image: tools/pack_gptoss.py, Q8_0. Experts use an exact MXFP4 → Q8_0 conversion (int8 = 2·fp4, scale 2^(s-128)), checked bit-equal to HF's dequantized experts. bf16 tensors use llama2.c quantize_q80.
- Runs: 4 sequences × 17 tokens at pos0 = 128 and 2048, KV for 0..pos0-1 from the dump (`tools/gos_gate1.py`).

| Layer | pos0 | x_out rel. err max / mean | update (x_out - x_in) rel. err max / mean | top-4 agree |
|---|---|---|---|---|
| 13 full | 128 | 1.25e-2 / 9.4e-3 | 4.8e-2 / 3.3e-2 | 68/68 |
| 13 full | 2048 | 7.95e-2 / 1.07e-2 | 2.3e-1 / 3.3e-2 | 67/68 |
| 12 sliding | 128 | 6.2e-3 / 4.4e-3 | 2.0e-2 / 1.4e-2 | 68/68 |
| 12 sliding | 2048 | 6.5e-3 / 5.1e-3 | 2.8e-2 / 1.9e-2 | 68/68 |

Top-4 agreement: 271/272 = 99.6% (pass, ≥ 99%).

The plan's x_out bound (≤ 1e-2) fails on layer 13. The error comes from Q8_0 itself, not from a bug. Error attribution comes from a NumPy fp64 layer (`tools/gos_numpy_ref.py`; numpy-L1{2,3}.txt), L13 at pos0 = 2048:

| Weights | Activations | rel. err max / mean |
|---|---|---|
| exact | exact | 9.4e-7 / 4.7e-7 (layer semantics match HF: sinks, NeoX/YaRN RoPE, clamped SwiGLU, router) |
| Q8 | exact | 7.8e-3 / 5.0e-3 |
| exact | Q8 | 1.25e-2 / 7.7e-3 |
| Q8 | Q8 | 1.68e-2 / 9.2e-3 (ideal Q8; above 1e-2 already) |

- **C vs ideal Q8:** the C reference agrees with the fp64 Q8 layer to ~1e-3 at the first step, and 1e-5 to 1e-6 on some tokens; the rest is fp32 vs fp64 rounding flipping int8 activation rounding. After the first step the gap grows only because NumPy reads HF's K/V for the earlier timed positions, while C uses its own.
- **The 7.95e-2 outlier** is the one token where a near-tie in router logits picks a different 4th expert.
- **Q8_0 activations (llama2.c runq-style, per 32 values)** are the larger error source on layer 13.

Proposed revised gate 1:
- semantics: fp64, no quantization, ≤ 1e-5 (met: 9.4e-7 and 4.1e-6);
- the C reference agrees with the ideal Q8 layer;
- top-4 agreement ≥ 99% (met).

The Q8-vs-HF error itself is reported, not gated. A Q8 weight/activation format finding is input for M7's weight-format question (plans/M6.md Risks).
