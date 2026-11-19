#!/usr/bin/env python3
"""Parse the eight per-chip uartlogs of the 8-chiplet GPT-OSS-20B run into CSV/JSON tables.

Input lines (llm-bm/src/gptoss_model.c), per decode step at position <pos>:
  XH <pos> <fnv1a32 of the hidden state after the last layer>   (must agree on every chip)
  TOK <b> <pos> <input token> <our argmax> <HF argmax> <match 0|1>
  LCYC <pos> <cycles of layer 0> .. <layer 23>
  COLL <pos> <ar_att|ar_ffn|top1|gather> <push> <wait> <reduce>   (summed over the layers)
  STEP <pos> <cycles of the whole token> <classifier + argmax part>
and once at the end: PHASE <name> <cycles>, TOTAL <cycles> <steps> <B>, MATCH <ok> <checked>.

Usage: parse_e2e.py [--raw gptoss-e2e/raw/chat1] [--out gptoss-e2e/results] [--tokenizer models/gpt-oss/gpt-oss-20b]
Writes tokens.csv, layers.csv, phases.csv, collectives.csv, summary.json (and answer.txt when
the tokenizer is available; otherwise the committed answer.txt is kept).
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.path.join(E2E, "raw", "chat1"))
ap.add_argument("--out", default=os.path.join(E2E, "results"))
ap.add_argument("--tokenizer", default=os.path.join(os.path.dirname(E2E), "models", "gpt-oss", "gpt-oss-20b"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def parse(path):
    d = dict(xh={}, tok={}, lcyc={}, coll={}, step={}, phase={}, total=None, match=None, passed=None)
    for line in open(path, errors="replace"):
        f = line.split()
        if not f:
            continue
        k = f[0]
        if k == "XH" and len(f) == 3:
            d["xh"][int(f[1])] = f[2]
        elif k == "TOK" and len(f) == 7:
            d["tok"][int(f[2])] = dict(inp=int(f[3]), ours=int(f[4]), hf=int(f[5]), match=int(f[6]))
        elif k == "LCYC":
            d["lcyc"][int(f[1])] = [int(x) for x in f[2:]]
        elif k == "COLL" and len(f) == 6:
            d["coll"].setdefault(int(f[1]), {})[f[2]] = dict(push=int(f[3]), wait=int(f[4]), reduce=int(f[5]))
        elif k == "STEP" and len(f) == 4:
            d["step"][int(f[1])] = dict(cycles=int(f[2]), cls=int(f[3]))
        elif k == "PHASE" and len(f) == 3:
            d["phase"][f[1]] = int(f[2])
        elif k == "TOTAL":
            d["total"] = dict(cycles=int(f[1]), steps=int(f[2]), B=int(f[3]))
        elif k == "MATCH":
            d["match"] = dict(ok=int(f[1]), checked=int(f[2]))
        elif "PASSED" in line:
            d["passed"] = int(re.search(r"after (\d+)", line).group(1))
    return d


logs = sorted(glob.glob(os.path.join(a.raw, "model-c*.uartlog")), key=lambda p: int(re.search(r"c(\d+)", p).group(1)))
chips = [parse(p) for p in logs]
r0 = chips[0]
positions = sorted(r0["step"])
nl = len(r0["lcyc"][positions[0]])

# ---- per token (rank 0 = chip 1, the critical path; XH checked on all chips)
tok_rows = []
for p in positions:
    t, s, c = r0["tok"][p], r0["step"][p], r0["coll"][p]
    xh_same = all(ch["xh"].get(p) == r0["xh"][p] for ch in chips)
    tok_rows.append(dict(pos=p, step=positions.index(p), input_tok=t["inp"], our_tok=t["ours"], hf_tok=t["hf"],
                         match=t["match"], xh=r0["xh"][p], xh_same_all_chips=int(xh_same),
                         step_cycles=s["cycles"], cls_cycles=s["cls"], layers_cycles=sum(r0["lcyc"][p]),
                         ar_att_push=c["ar_att"]["push"], ar_att_wait=c["ar_att"]["wait"],
                         ar_ffn_push=c["ar_ffn"]["push"], ar_ffn_wait=c["ar_ffn"]["wait"],
                         top1_push=c["top1"]["push"],
                         step_cycles_max_chip=max(ch["step"][p]["cycles"] for ch in chips)))
with open(os.path.join(a.out, "tokens.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tok_rows[0]))
    w.writeheader()
    w.writerows(tok_rows)

# ---- per layer: mean / min / max over the decode steps, rank 0
lay_rows = []
for l in range(nl):
    v = [r0["lcyc"][p][l] for p in positions]
    lay_rows.append(dict(layer=l, attn="sliding" if l % 2 == 0 else "full", mean=round(st.mean(v)),
                         min=min(v), max=max(v)))
with open(os.path.join(a.out, "layers.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lay_rows[0]))
    w.writeheader()
    w.writerows(lay_rows)

# ---- phases per chip (whole run) and per token
names = list(r0["phase"])
ph_rows = []
for nm in names:
    row = dict(phase=nm, rank0_total=r0["phase"][nm], rank0_per_token=round(r0["phase"][nm] / len(positions)))
    for i, ch in enumerate(chips):
        row[f"chip{i + 1}_total"] = ch["phase"][nm]
    ph_rows.append(row)
with open(os.path.join(a.out, "phases.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ph_rows[0]))
    w.writeheader()
    w.writerows(ph_rows)

# ---- collectives per chip: mean per token
co_rows = []
for i, ch in enumerate(chips):
    for kind in ("ar_att", "ar_ffn", "top1"):
        co_rows.append(dict(chip=i + 1, rank=i, coll=kind,
                            push_per_token=round(st.mean(ch["coll"][p][kind]["push"] for p in positions)),
                            wait_per_token=round(st.mean(ch["coll"][p][kind]["wait"] for p in positions))))
with open(os.path.join(a.out, "collectives.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(co_rows[0]))
    w.writeheader()
    w.writerows(co_rows)

steps = [r["step_cycles"] for r in tok_rows]
summary = dict(
    chips=len(chips), tokens=len(positions), pos0=positions[0], layers=nl,
    match=r0["match"], all_chips_match=[ch["match"] for ch in chips],
    xh_identical_all_chips_all_steps=all(r["xh_same_all_chips"] for r in tok_rows),
    total_cycles_rank0=r0["total"]["cycles"], firesim_passed_cycles=[ch["passed"] for ch in chips],
    step_cycles_mean=round(st.mean(steps)), step_cycles_min=min(steps), step_cycles_max=max(steps),
    step_cycles_stdev=round(st.pstdev(steps)),
    cls_cycles_mean=round(st.mean(r["cls_cycles"] for r in tok_rows)),
    layer_cycles_mean=round(st.mean(r["mean"] for r in lay_rows)),
    tokens_per_s_at_1GHz=round(1e9 / st.mean(steps), 3),
    ms_per_token_at_1GHz=round(st.mean(steps) / 1e6, 2),
)
try:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    ans = tk.decode([r["our_tok"] for r in tok_rows])
    summary["answer_text"] = ans
    with open(os.path.join(a.out, "answer.txt"), "w") as f:
        f.write(ans + "\n")
except Exception as e:  # tokenizer optional (T1): keep the committed decode
    prev = os.path.join(a.out, "answer.txt")
    summary["answer_text"] = (open(prev).read().rstrip("\n") if os.path.exists(prev)
                              else f"(tokenizer unavailable: {e.__class__.__name__})")
with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(f"parsed {len(chips)} chips, {len(positions)} tokens -> {a.out}")
