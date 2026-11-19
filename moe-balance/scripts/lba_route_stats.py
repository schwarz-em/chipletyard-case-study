#!/usr/bin/env python3
"""Per-step expert load in GPT-OSS-20B decode batches (plans/LBA.md discussion, 2026-11-12).

Uses the teacher-forced router choices from tools/dump_gptoss.py
(models/dumps/20b/route_ids.npy: [24 layers, 8 wikitext passages, 2112 tokens, top-4]).
A token's routing depends only on its own context, so a decode step at batch B is
B tokens taken from B different sequences. Sequences are the 8 passages; B = 16 also
uses each passage at a second position T/2 later (treated as a separate sequence).

Per (layer, step) it reports:
  kmax        tokens on the busiest expert
  share_k>=n  fraction of token-assignments landing on an expert with >= n tokens
  chip_imb    max / mean chip time, 8 chips x 4 experts (expert e on chip e // 4),
              chip time = sum over its active experts of k / MACrate(k)
              (M3 rev-4 int8 matmul rates, weights in TCM: 8.6/10.4/13.1/15.1/16.3 MAC/cycle at k=1/2/4/8/16)
  hot_same    fraction of steps whose busiest chip is the same as at the previous step (same layer)
Each statistic is also computed for uniform random top-4 routing (same B, same count of steps).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lba  # noqa: E402  (ROUTES: routing-skew/20b/route_ids.npy)
import numpy as np

KS = np.array([1, 2, 4, 8, 16], float)
RATE = np.array([8.6, 10.4, 13.1, 15.1, 16.3])


def mac_rate(k):
    return np.interp(np.log2(np.maximum(k, 1)), np.log2(KS), RATE)


def counts_for(ids_steps, E):
    # ids_steps: [S, B, 4] -> per-step expert counts [S, E]
    S = ids_steps.shape[0]
    c = np.zeros((S, E), int)
    flat = ids_steps.reshape(S, -1)
    for s in range(S):
        np.add.at(c[s], flat[s], 1)
    return c


def stats(c, nchip=8):
    S, E = c.shape
    kmax = c.max(1)
    tot = c.sum(1)
    share = {n: float((c * (c >= n)).sum() / tot.sum()) for n in (2, 4, 8)}
    t = np.where(c > 0, c / mac_rate(c), 0.0)
    chip = t.reshape(S, nchip, E // nchip).sum(2)
    imb = chip.max(1) / chip.mean(1)
    hot = chip.argmax(1)
    hot_same = float((hot[1:] == hot[:-1]).mean())
    return kmax, share, imb, hot_same


def batches(ids_l, B, t0, t1):
    # ids_l: [P, T, 4] for one layer -> steps [S, B, 4]
    P, T, _ = ids_l.shape
    ts = np.arange(t0, t1)
    if B <= P:
        return ids_l[:B, ts].transpose(1, 0, 2)
    half = T // 2
    a = ids_l[:, ts]
    b = ids_l[:, ts + half]
    both = np.concatenate([a, b], 0)[:B]
    return both.transpose(1, 0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=lba.ROUTES)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ids = np.load(a.ids).astype(int)          # [L, P, T, 4]
    L, P, T, K = ids.shape
    E = 32
    rng = np.random.default_rng(a.seed)
    t0, t1 = 64, T // 2                        # skip the first 64 tokens of each passage
    print(f"# {a.ids}: {L} layers, {P} sequences, steps t={t0}..{t1 - 1} per layer")
    print("| B | routing | kmax median / p90 / max | share k>=2 / k>=4 / k>=8 | chip imbalance median / p90 | busiest chip same as last step |")
    print("|---|---|---|---|---|---|")
    for B in (1, 2, 4, 8, 16):
        for kind in ("model", "uniform"):
            ks, shares, imbs, hs = [], [], [], []
            for l in range(L):
                st = batches(ids[l], B, t0, t1)
                if kind == "uniform":
                    st = np.argsort(rng.random((st.shape[0], B, E)), axis=2)[:, :, :K]
                c = counts_for(st, E)
                kmax, share, imb, hot_same = stats(c)
                ks.append(kmax); shares.append(share); imbs.append(imb); hs.append(hot_same)
            ks = np.concatenate(ks); imbs = np.concatenate(imbs)
            sh = {n: np.mean([s[n] for s in shares]) for n in (2, 4, 8)}
            print(f"| {B} | {kind} | {np.median(ks):.0f} / {np.percentile(ks, 90):.0f} / {ks.max()} "
                  f"| {sh[2]:.2f} / {sh[4]:.2f} / {sh[8]:.2f} "
                  f"| {np.median(imbs):.2f} / {np.percentile(imbs, 90):.2f} | {np.mean(hs):.2f} |")


if __name__ == "__main__":
    main()
