#!/usr/bin/env python3
"""Chat prompt + HF's greedy answer as token ids for the whole-model runs (plans/M7.md).

GPT-OSS is chat-tuned: on raw wikitext it degenerates even in fp32 HF ('....', ' **'),
so the coherent-generation demo uses a harmony chat prompt. Writes <out>.npy [1, T]
(prompt then n greedy tokens) and <out>.json (prompt length, pos0 = prompt length - 1:
decode step 0 feeds the last prompt token and predicts the first answer token).

  make_chat_tokens.py --model models/gpt-oss-20b --n 40 -o models/dumps/chat1-tokens
  dump_gptoss.py --model ... --tokens-file models/dumps/chat1-tokens.npy --passages 1 \
      --tokens T --cls-pos <pos0> --cls-n <ntok> --layers 0 .. 23 --out models/dumps/20b-chat1
"""
import argparse, json, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt", default="Explain in two sentences why the sky is blue.")
ap.add_argument("--effort", default="low")
ap.add_argument("--date", default="2026-11-10",
                help="date the Harmony template puts in the system prompt (it defaults to today, which changes the "
                     "tokens); 2026-11-10 reproduces the paper's prompt")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--threads", type=int, default=24)
ap.add_argument("-o", required=True)
a = ap.parse_args()

import torch
from transformers import AutoTokenizer, GptOssForCausalLM, Mxfp4Config
torch.set_num_threads(a.threads)
tok = AutoTokenizer.from_pretrained(a.model)
tmpl = tok.chat_template
assert tmpl.count('strftime_now("%Y-%m-%d")') == 1, "unexpected chat template: cannot pin the date"
ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True,
                              reasoning_effort=a.effort,
                              chat_template=tmpl.replace('strftime_now("%Y-%m-%d")', f'"{a.date}"'))
if not isinstance(ids, list):
    ids = ids["input_ids"]
ids = list(ids)
t0 = time.time()
model = GptOssForCausalLM.from_pretrained(a.model, quantization_config=Mxfp4Config(dequantize=True),
                                          dtype=torch.bfloat16, attn_implementation="eager").float().eval()
with torch.no_grad():
    out = model.generate(torch.tensor([ids]), max_new_tokens=a.n, do_sample=False)[0].tolist()
gen = out[len(ids):]
seq = np.array([ids + gen], dtype=np.int64)
np.save(a.o + ".npy", seq)
info = dict(model=a.model, prompt=a.prompt, effort=a.effort, date=a.date, prompt_len=len(ids), pos0=len(ids) - 1, n=len(gen),
            T=seq.shape[1], prompt_text=tok.decode(ids), answer_text=tok.decode(gen), answer_ids=gen,
            seconds=round(time.time() - t0))
json.dump(info, open(a.o + ".json", "w"), indent=1)
print(json.dumps({k: info[k] for k in ("prompt_len", "pos0", "T", "answer_text")}))
