#!/usr/bin/env python3
"""Check that the regenerated per-run tables and model.json equal results/reference/ (the files the paper used).

Measured values must match exactly. Fitted model values may differ in the last digits between numpy versions
(least-squares), so floats are compared with a relative tolerance of 1e-9.
"""
import json, math, os, sys

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = ["model.json"] + [f"runs/{c}-{x}.json" for c in ("rm1", "rm2", "rm3") for x in ("r3", "local")]


def diff(x, y, path, out):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) | set(y):
            diff(x.get(k), y.get(k), f"{path}/{k}", out)
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)):
            diff(u, v, f"{path}[{i}]", out)
    elif isinstance(x, float) and isinstance(y, (int, float)) or isinstance(y, float) and isinstance(x, (int, float)):
        if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
            out.append(f"{path}: {x} vs {y}")
    elif x != y:
        out.append(f"{path}: {x!r} vs {y!r}")


bad = []
for f in files:
    got = json.load(open(os.path.join(D, "results", f)))
    ref = json.load(open(os.path.join(D, "results", "reference", os.path.basename(f))))
    d = []
    diff(got, ref, f, d)
    if f == "model.json" and json.dumps(got["measured"], sort_keys=True) != json.dumps(ref["measured"], sort_keys=True):
        d.append("model.json/measured: not identical")
    bad += d
print("verify: regenerated runs and model.json match results/reference/" if not bad else
      "verify: DIFFER:\n  " + "\n  ".join(bad[:20]))
sys.exit(1 if bad else 0)
