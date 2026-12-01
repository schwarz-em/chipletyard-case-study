#!/usr/bin/env python3
"""Expert-popularity skew in GPT-OSS routing (paper, MoE load-balancing section: "a single expert in layer 22
is selected by 94% of tokens" on long Wikitext-103 passages).

Input: one or more routing dumps written by models/gpt-oss/dump_gptoss.py (copies: routing-skew/20b, 20b-chat1). Each dump directory holds
  route_ids.npy    [L, P, T, k] int16   top-k expert ids per layer, passage, token
  route_gates.npy  [L, P, T, k] f32     their gate weights (optional)
  meta.json                             passages, model and library versions

A token "selects" expert e in layer l if e is among its top-k. The share of e is the fraction of tokens
(over every passage and position) that select it. For every dump this script reports:
  - per layer: the hottest expert, its share, and the next two;
  - for --layer (default 22): the hottest expert's share in each passage and in each position bucket,
    its rank within the top-k, and its mean gate against the other picks.

Regenerate the inputs (HF fp32 on CPU, teacher-forced, nothing generated), from the repository root:
  wikitext:  models/gpt-oss/dump_gptoss.py --model <gpt-oss-20b> --out <dir>/20b --layers 12 13
             (the first 8 wikitext-103-raw-v1 test articles with >= 2112 tokens; all 24 layers' routing)
  chat:      models/gpt-oss/make_chat_tokens.py --model <gpt-oss-20b> --n 40 -o <dir>/chat1-tokens
             models/gpt-oss/dump_gptoss.py --model <gpt-oss-20b> --tokens-file <dir>/chat1-tokens.npy --passages 1 \
                 --tokens 117 --layers 0 .. 23 --out <dir>/20b-chat1
The dumps also write activations; only route_ids.npy, route_gates.npy and meta.json are committed here.

Usage (from moe-balance/): routing-skew/moe_route_skew.py routing-skew/20b routing-skew/20b-chat1 [--layer 22] [--csv out.csv]
"""
import argparse, csv, json, os
import numpy as np


def shares(ids, E):
    """ids [..., k] -> share of tokens selecting each expert, [E]."""
    flat = ids.reshape(-1, ids.shape[-1])
    return np.array([(flat == e).any(1).mean() for e in range(E)])


def report(d, layer, nbuck, E, rows):
    ids = np.load(os.path.join(d, "route_ids.npy"))
    gp = os.path.join(d, "route_gates.npy")
    gates = np.load(gp) if os.path.exists(gp) else None
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    L, P, T, K = ids.shape
    print(f"## {d}: {L} layers x {P} passages x {T} tokens, top-{K}")
    if meta.get("passages"):
        print("passages:", "; ".join(meta["passages"]))
    print()
    print("| layer | hottest expert | share | 2nd | 3rd |")
    print("|---|---|---|---|---|")
    for l in range(L):
        s = shares(ids[l], E)
        o = np.argsort(s)[::-1]
        print(f"| {l} | {o[0]} | {s[o[0]]:.3f} | {o[1]} ({s[o[1]]:.3f}) | {o[2]} ({s[o[2]]:.3f}) |")
        rows.append(dict(dump=d, layer=l, expert=int(o[0]), share=round(float(s[o[0]]), 4),
                         expert2=int(o[1]), share2=round(float(s[o[1]]), 4)))
    if layer >= L:
        return
    s = shares(ids[layer], E)
    e = int(s.argmax())
    sel = (ids[layer] == e)                        # [P, T, K]
    tok = sel.any(-1)                              # [P, T]
    print(f"\n### layer {layer}: expert {e}, share {s[e]:.4f} over {P * T} tokens")
    print("per passage:", ", ".join(f"{tok[p].mean():.3f}" for p in range(P)))
    edges = np.linspace(0, T, nbuck + 1).astype(int)
    print("by position:", ", ".join(f"[{a},{b}) {tok[:, a:b].mean():.3f}" for a, b in zip(edges[:-1], edges[1:])))
    rank = sel.argmax(-1)[tok]                     # position within top-k (0 = highest gate)
    print("rank within top-k when selected:", ", ".join(f"#{r + 1} {v:.3f}" for r, v in
                                                       enumerate(np.bincount(rank, minlength=K) / tok.sum())))
    if gates is not None:
        g = gates[layer]
        print(f"mean gate: expert {e} {g[sel].mean():.3f}, other picks {g[~sel].mean():.3f}")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = []
    for d in a.dumps:
        report(d, a.layer, a.buckets, a.experts, rows)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
