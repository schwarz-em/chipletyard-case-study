# GPT-OSS-20B model preparation (T1)

These tools turn the Hugging Face checkpoint into the per-chip memory images that the GPT-OSS case study
(`gptoss-e2e/`) loads with `+loadmem-bin`. They also write the routing and activation dumps that `moe-balance/`
uses. The model data is not committed. Every command below writes into this directory: `gpt-oss-20b/`, `text/`,
`dumps/` and `gos/`, all gitignored.

Requirements:
- `env/requirements-t1.txt`: torch 2.15.0 (CPU), transformers 5.22.2, safetensors, pyarrow;
- about 100 GB of RAM, since the dumps run the model in fp32 on the CPU;
- about 40 GB of disk for the eight images.

## Files

| File | What it does |
|---|---|
| `make_chat_tokens.py` | the Harmony chat prompt plus HF's 40 greedy answer tokens, as token ids |
| `dump_gptoss.py` | one teacher-forced HF forward pass (fp32, CPU, eager attention). Records the router's top-4 ids and gates for every layer, plus the KV, layer inputs/outputs and classifier inputs for the chosen layers and positions. Its input is either Wikitext-103 passages or a token file |
| `pack_gptoss.py` | packs one layer or classifier shard for a TP rank in Q8_0 (int8 plus an fp32 scale per 32 weights), with the prefilled KV cache. Uses `pack_blob.py` |
| `pack_gptoss_model.py` | builds the whole-model container for one rank (`.gosm`): 24 layers, classifier shard, embedding, final norm, tokens and HF's answer. The layout is in `sw/llm-bm/include/gptoss_model.h` |
| `gos_numpy_ref.py` | NumPy reference for one packed layer, for checking the packer |
| `../../tools/mkimage.py` | wraps a `.gosm` as the raw DRAM image loaded at host offset 0x0400_0000 (target 0x8400_0000) |

## Commands (run from this directory)

```bash
# 0. Inputs. The checkpoint the paper used is openai/gpt-oss-20b at revision 6cee5e81ee83917806bbde320786a8fb61efebee.
hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee --local-dir gpt-oss-20b
hf download Salesforce/wikitext --repo-type dataset --include 'wikitext-103-raw-v1/test-*' --local-dir text/wikitext

# 1. The chat prompt plus HF's greedy answer. The Harmony template writes the current date into the system prompt;
#    --date defaults to 2026-11-10, which reproduces the paper's 77-token prompt (pos0 = 76).
python make_chat_tokens.py --model gpt-oss-20b --n 40 -o dumps/chat1-tokens

# 2. HF reference dump for that sequence: KV for every layer, router picks, final hidden states and argmax.
python dump_gptoss.py --model gpt-oss-20b --out dumps/20b-chat1 --tokens-file dumps/chat1-tokens.npy \
    --passages 1 --tokens 117 --cls-pos 76 --cls-n 40 --layers $(seq 0 23) --threads 24

# 3. One container per chip (TP = 8)
for r in 0 1 2 3 4 5 6 7; do
  python pack_gptoss_model.py --model gpt-oss-20b --dump dumps/20b-chat1 --tp 8 --rank $r --pos0 76 \
      --nseq 1 --ntok 40 --jobs 16 --tmp gos/tmp-gosm -o gos/20b-chat1-tp8-r$r.gosm
done

# 4. Raw DRAM images
for r in 0 1 2 3 4 5 6 7; do
  python -I ../../tools/mkimage.py image --payload gos/20b-chat1-tp8-r$r.gosm -o gos/20b-chat1-tp8-r$r.img
done
(cd gos && sha256sum 20b-chat1-tp8-r*.img)     # compare with the table below
```

### Routing dump on Wikitext-103 (for `moe-balance/`)

```bash
# 8 Wikitext-103 test articles with >= 2112 tokens, raw text (no chat template, no BOS).
# Router picks for all 24 layers; activations for layers 12 and 13.
python dump_gptoss.py --model gpt-oss-20b --out dumps/20b --layers 12 13
```

## Expected image hashes (`gptoss-e2e/workload/SHA256SUMS`)

Sizes, from the run's `[loadmem]` lines: ranks 0-1 are 4,224,729,088 B (they hold 12 expert groups); ranks 2-7 are
3,994,501,120 B or 3,994,394,624 B (11 groups).

| Rank | SHA-256 of `20b-chat1-tp8-r<rank>.img` |
|---|---|
| 0 | `ff9b40560d713346e35df4c6344d3a1b4b4ae0699f0f34e093f064dc298761dd` |
| 1 | `9c011ba6dc2f24e7311c00bbf2e6d496ffab312cd7cd84a75de7d03060f9b19e` |
| 2 | `21802a9278e51da477bae6a5c77d31842634af1470fde9da0592a36684ae8660` |
| 3 | `eefd2580c8adb581fdb8542edcdb0bfcdfd10aa476ec1ee3d8e776623ffa9cf8` |
| 4 | `c2fe03839a411686eee16aaa43f36175fb3287a0ba118dca87ec1e1878169a5b` |
| 5 | `577a7893ddb0996864c072622eaba26f252544a91b3a53f6f787bc3c687553db` |
| 6 | `530fcfddde58bc613b7fb216928a49ca3c3f37a94cad99bdbf138438e7dab50a` |
| 7 | `cfb69a751578f88e3c51e19ae840cada5922dc684f84dbc2f33c9cd22fdeaf44` |

## What has and hasn't been checked

- **Checked, step 1:** with the default `--date`, the template produces exactly the paper's 77 prompt tokens.
- **Checked, step 4:** the paper's images were rebuilt bit-identically once, during the move between development hosts.
- **Not checked:** steps 2–4 have not been rerun from these copies.
- **Possible bit-level drift:** the HF forward passes in steps 1–2 depend on torch/transformers numerics. The versions
  that produced the paper's data are in `env/requirements-t1.txt` and in each dump's `meta.json`.
