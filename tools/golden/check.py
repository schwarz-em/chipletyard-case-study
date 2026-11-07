#!/usr/bin/env python3
"""Apply the M3 K1 correctness gate to llm-bm --check output (plans/M3.md).

Usage: check.py [--rel 5e-2] [--margin-factor 2] [--min-steps N] <llm-bm output>

Each CHK line is: CHK <b> <pos> <max_abs_err> <max_abs_golden> <top1> <golden_top1> <golden_margin>
A step passes if
    max_abs_err <= rel * max_abs_golden, and
    top1 == golden_top1 whenever golden_margin > margin_factor * max_abs_err.
Default rel = 5e-2, calibrated 2026-11-06: an FMA-contracted build of the
reference kernels (-ffp-contract=fast) on stories15M, B=4, 32 steps,
teacher-forced, has max_abs_err up to 2.3% of max |logit|, flat in position.
int8 activation re-quantization turns any float reordering into a few bucket
flips, so that is the floor for non-bit-exact kernels; 5e-2 is about 2x
headroom. The reference build itself must report 0 (use --rel 0).
Exit status 0 iff every step of every sequence passes (and each sequence has at
least --min-steps steps). Also summarizes the worst relative error and any
DIVERGE lines from free-running (-f 1) runs.
"""
import argparse
import collections
import math
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel", type=float, default=5e-2)
    ap.add_argument("--margin-factor", type=float, default=2.0)
    ap.add_argument("--min-steps", type=int, default=1)
    ap.add_argument("out")
    a = ap.parse_args()

    steps = collections.defaultdict(int)
    worst = collections.defaultdict(lambda: (0.0, -1))
    fails = []
    diverge = []
    for line in open(a.out, errors="replace"):
        f = line.split()
        if not f:
            continue
        if f[0] == "DIVERGE":
            diverge.append(line.strip())
            continue
        if f[0] != "CHK":
            continue
        b, pos = int(f[1]), int(f[2])
        err, mag, t1, g1, margin = float(f[3]), float(f[4]), int(f[5]), int(f[6]), float(f[7])
        steps[b] += 1
        rel = err / mag if mag > 0 else (0.0 if err == 0 else math.inf)
        if rel > worst[b][0] or worst[b][1] < 0:
            worst[b] = (rel, pos)
        if not (err <= a.rel * mag):
            fails.append(f"seq {b} pos {pos}: max_abs_err {err:.3e} > {a.rel:g} * {mag:.3e}")
        elif t1 != g1 and margin > a.margin_factor * err:
            fails.append(f"seq {b} pos {pos}: top1 {t1} != golden {g1} with margin {margin:.3e} > {a.margin_factor:g} * err {err:.3e}")

    ok = not fails and bool(steps)
    for b in sorted(steps):
        r, p = worst[b]
        short = steps[b] < a.min_steps
        ok = ok and not short
        print(f"seq {b}: {steps[b]} steps, worst rel err {r:.3e} at pos {p}" + ("  TOO FEW STEPS" if short else ""))
    for d in diverge:
        print(d)
    for x in fails[:20]:
        print("FAIL", x)
    if len(fails) > 20:
        print(f"... {len(fails) - 20} more failures")
    if not steps:
        print("no CHK lines found")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
