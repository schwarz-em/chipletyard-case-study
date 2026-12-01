# MoE expert-popularity skew (GPT-OSS-20B routing)

Source of the paper's MoE load-balancing claim: "a single expert in layer 22 of GPT-OSS-20B is selected by 94% of tokens" on Wikitext-103.

Reproduce (CPU only, about a second; from `moe-balance/`):
```
python3 routing-skew/moe_route_skew.py routing-skew/20b routing-skew/20b-chat1 \
    --csv routing-skew/per-layer.csv > routing-skew/report.md
```
`make check` also computes the paper's number (`moe.hot_share_l22`) from `20b/route_ids.npy` in `scripts/claims.py`.

## Inputs

These are `route_{ids,gates}.npy` and `meta.json` from the two dumps written by `models/gpt-oss/dump_gptoss.py`. The script's docstring has the commands to regenerate them. `SHA256SUMS` covers the `.npy` files.

| dump | text | tokens |
|---|---|---|
| `20b` | the first 8 wikitext-103-raw-v1 test articles with at least 2,112 tokens: Du Fu, Kiss You, Ise-class battleship, Dick Rifenburg, 1933 Treasure Coast hurricane, Second Battle of Naktong Bulge, Hed PE, Ironclad warship. Raw text: no chat template, no BOS | 8 × 2,112 |
| `20b-chat1` | the e2e run's harmony chat prompt ("Explain in two sentences why the sky is blue.") plus HF's 40 greedy tokens | 1 × 117 |

How the dumps were made:
- Hugging Face `GptOssForCausalLM`, transformers 5.22.2.
- MXFP4 experts dequantized; fp32 compute on CPU.
- One teacher-forced forward pass per passage, with a router hook recording the top-4 ids and gates for every token in every layer.

## Results (`report.md`, `per-layer.csv`)

**Layer 22 on wikitext.**
- Expert 11 is selected by **94.5%** of 16,896 tokens, and by 91.2–96.0% in each article.
- When it is selected, it is ranked #1 88% of the time. Its mean gate is 0.47, against 0.18 for the other picks.
- Layers 9, 12 and 20 are similarly skewed, each with an expert above 94%.

**Position dependence:**

| Positions | 0–263 | 264–527 | 528–2111 |
|---|---|---|---|
| Expert 11 share | 69.5% | 97.1% | 98–99% |

**Chat prompt (117 tokens):**
- Layer 22's hottest expert is #23 at 42%; expert 11 is at 38%.
- The extreme skew is specific to long raw-text context.

The load-balancing runs (`../raw/phase4run-L*`) replay steps from token 200 onward of the wikitext dump, so they are in the high-skew regime.

## Open question

Is this a shared-expert-like behavior that GPT-OSS learned, or an effect of raw text being out of distribution for a chat-tuned model? To tell them apart, dump long chat-formatted contexts or non-encyclopedic text (`models/gpt-oss/dump_gptoss.py --tokens-file`) and compare the per-position shares.
