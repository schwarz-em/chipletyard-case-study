#!/usr/bin/env python3
"""M4 gate 2: the on-target placement (llm-bm/src/place.c) against the model's
tools/perfmodel/mapping.py place() (policy small_first, kv after_weights).

Runs the host build (`make -C llm-bm host`, then `llm <v2 blob> -X 1 -C <cap>`)
at 10 capacities per (model, B, S) and requires, per tensor, the same number of
resident chunks, and the same KV home. Python spills by bytes (the last spilled
tensor split by rows); the C port splits that tensor at chunk granularity: its
trailing chunks are spilled, as few as free the bytes Python spills. That rule is
applied to Python's fractions here before comparing.

Usage: placement_check.py [--llm build/m4/host/llm] [--out results.txt]
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from perfmodel.mapping import place  # noqa: E402

CASES = [  # (blob, B prompts, steps = S)
    ("stories15M", "0", 256),
    ("stories15M", "0,1,2,3", 256),
    ("stories42M", "0", 256),
    ("stories42M", "0,1,2,3", 1024),
    # M5 gate 2: per-chip TP shards (make -C llm-bm tpblobs MODEL=<m> TP=<N> BLOBV=2)
    ("stories15M-tp3-r0", "0", 256),
    ("stories15M-tp3-r1", "0,1,2,3", 256),
    ("stories15M-tp3-r2", "0", 256),
    ("stories42M-tp2-r0", "0", 256),
    ("stories42M-tp2-r1", "0,1,2,3", 1024),
]


def run_c(llm, blob, prompts, steps, cap):
    out = subprocess.run([llm, blob, "-X", "1", "-C", str(cap), "-p", prompts, "-n", str(steps)],
                         check=True, capture_output=True, text=True).stdout
    mats, summ = [], None
    for ln in out.splitlines():
        m = re.match(r"PLACE_T (\d+) (\S+) (\d+)/(\d+) P=(\d+) rb=(\d+) bytes=(\d+)", ln)
        if m:
            i, nm, res, nch, P, rb, b = m.groups()
            mats.append(dict(id=int(i), name=nm, res=int(res), nch=int(nch), P=int(P), rb=int(rb), bytes=int(b)))
        m = re.match(r"PLACE (.*)", ln)
        if m:
            summ = dict(kv.split("=") for kv in m.group(1).split())
    return mats, summ


def chunk_bytes(t):
    nb = t["bytes"] // t["rb"]
    return [min(t["P"], nb - c * t["P"]) * t["rb"] for c in range(t["nch"])]


def py_resident(t, frac):
    """Resident chunks for Python's resident fraction: spill trailing chunks
    until at least round((1 - frac) * bytes) bytes are freed."""
    take = round((1.0 - frac) * t["bytes"])
    cb = chunk_bytes(t)
    res, freed = len(cb), 0
    while freed < take:
        res -= 1
        freed += cb[res]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=os.path.join(ROOT, "llm-bm/build/m4/host/llm"))
    ap.add_argument("--out")
    a = ap.parse_args()
    lines, fails, n = [], 0, 0
    for model, prompts, steps in CASES:
        blob = os.path.join(ROOT, "models/blob", model + ".lbm2")
        mats, summ = run_c(a.llm, blob, prompts, steps, 1 << 40)
        W, kv = int(summ["weights"]), int(summ["kv_bytes"])
        caps = [0, W // 20, W // 4, W // 2, 3 * W // 4, 9 * W // 10, W - 1, W, W + kv - 1, W + kv]
        for cap in caps:
            mats, summ = run_c(a.llm, blob, prompts, steps, cap)
            shards = [(str(t["id"]), t["bytes"], t["id"]) for t in mats]
            frac, kv_home, _ = place(shards, cap, "small_first", kv, "after_weights")
            bad = [t["name"] for t in mats if t["res"] != py_resident(t, frac[str(t["id"])])]
            kv_ok = kv_home == summ["kv"]
            res_ok = int(summ["resident"]) <= cap
            ok = not bad and kv_ok and res_ok
            n += 1
            fails += not ok
            lines.append(f"{model:17s} B={len(prompts.split(',')):d} S={steps:4d} C={cap:9d} ({cap / W:6.1%}) "
                         f"resident={summ['resident']:>9s} kv={summ['kv']:3s} (py {kv_home:3s}) "
                         f"{'PASS' if ok else 'FAIL ' + ','.join(bad[:5])}")
    lines.append(f"placement_check: {n} cases, {fails} failed: {'PASS' if not fails else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
