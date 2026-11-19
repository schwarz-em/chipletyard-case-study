#!/usr/bin/env python3
"""Compare chip outputs with dlrm_gen's references (ref.npz).

  dlrm_check.py <ref.npz> <log> [--tol 1e-4]

<log> may be a dlrm_fw script log (LOGITS <batch> <hex>...) or a BOOM agent log/uartlog
(OUT <batch> <hex logits...>). Reports, per batch and overall:
  - bit-exact logits vs the quantized NumPy model (expected for hosted/ref-kernel builds),
  - max |logit - ref| and max |prob - ref| (VME builds differ in rounding: kernels_rvv
    quantize is round-half-even via reciprocal; tolerance check),
  - max |prob - fp32 model| (quantization error, context only).
"""
import argparse, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from uartlog import clean_lines
except ImportError:
    def clean_lines(p): return open(p, errors="replace").read().splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("log")
    ap.add_argument("--tol", type=float, default=2e-3, help="max |prob - probq| allowed")
    ap.add_argument("--mode", choices=["iris", "local", "script"], help="which pass of a BOOM log (default iris)")
    ap.add_argument("--golden", help="Spike VME script log (LOGITS lines): F2 outputs must match it bit for bit")
    a = ap.parse_args()
    r = np.load(a.ref)
    logitq, probq, prob32 = r["logitq"], r["probq"], r["prob32"]
    def parse(path):
        d = {}
        for ln in clean_lines(path):
            m = re.match(r"\s*(LOGITS|OUT) (\d+) ((?:[0-9a-f]{8} ?)+)$", ln)
            if m:
                d[int(m.group(2))] = np.array([int(x, 16) for x in m.group(3).split()], np.uint32).view(np.float32)
        return d
    # a BOOM log holds an iris pass and maybe a local pass; OUT lines precede each pass's SUMMARY
    passes, cur = {}, {}
    for ln in clean_lines(a.log):
        m = re.match(r"\s*(LOGITS|OUT) (\d+) ((?:[0-9a-f]{8} ?)+)$", ln)
        if m:
            cur[int(m.group(2))] = np.array([int(x, 16) for x in m.group(3).split()], np.uint32).view(np.float32)
        m = re.match(r"\s*SUMMARY mode (\w+)", ln)
        if m:
            passes[m.group(1)] = cur; cur = {}
    if cur: passes.setdefault("script", cur)
    got = passes.get(a.mode) if a.mode else (passes.get("iris") or passes.get("script") or next(iter(passes.values()), {}))
    got = got or {}
    if not got:
        print("CHECK FAIL: no LOGITS/OUT lines"); return 1
    exact = 0; worst_l = worst_p = worst_32 = 0.0; bad = 0
    for j, z in sorted(got.items()):
        ref = logitq[j]
        if z.shape != ref.shape:
            print(f"batch {j}: {z.size} outputs, want {ref.size}"); bad += 1; continue
        ex = np.array_equal(z.view(np.uint32), ref.view(np.uint32))
        p = (1 / (1 + np.exp(-z.astype(np.float64)))).astype(np.float32)
        dl = float(np.abs(z - ref).max()); dp = float(np.abs(p - probq[j]).max()); d32 = float(np.abs(p - prob32[j]).max())
        exact += ex; worst_l = max(worst_l, dl); worst_p = max(worst_p, dp); worst_32 = max(worst_32, d32)
        if not ex and dp > a.tol: bad += 1; print(f"batch {j}: max|dprob| {dp:.3g} > tol")
    n = len(got)
    if a.golden:
        gold = parse(a.golden)
        same = sum(1 for j in got if j in gold and np.array_equal(got[j].view(np.uint32), gold[j].view(np.uint32)))
        print(f"GOLDEN batches {len(got)} bit-identical to Spike VME: {same}")
        if same != len(got): bad += len(got) - same
    print(f"CHECK batches {n}/{logitq.shape[0]} bit-exact {exact} max|dlogit| {worst_l:.3g} max|dprob| {worst_p:.3g} "
          f"(tol {a.tol}) max|prob-fp32| {worst_32:.3g}")
    print("CHECK", "PASS" if bad == 0 else f"FAIL {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
