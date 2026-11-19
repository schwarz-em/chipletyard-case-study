#!/usr/bin/env python3
"""LBA Phase 3 analysis (plans/LBA.md): measured vs predicted MoE step times.

  lba_phase3.py [--runs raw/phase4run-L{83,160,300}] [--out results/phase4.csv]   (paths relative to moe-balance/)

Inputs: each run's c{1..8}.uartlog (moe_bal.c `MB` / `MBCHK` lines) and the executed plans
(plans/v4/plans.csv for L83 and L160, plans/v5/plans.csv for L300). A step's measured time is the slowest chip's `done`.
Per step it reports every plan's measured time and its predictions under P2's model (pred_P2,
frozen tables, written into plans.csv at export) and under P1a's model (re-evaluated from the plan's items), then:
  speedup      P0 / plan (measured)
  best_fixed   fastest fixed option (F-*) or P0, measured; best_all = fastest executed plan
  decision     plan / best_fixed and plan / best_all (decision error, >= 1 is worse)
  pred_err     predicted / measured - 1 (prediction error), per model
"""
import argparse, collections, csv, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lba  # noqa: E402

MB = os.path.abspath(os.path.join(HERE, ".."))   # moe-balance/


def parse_run(d):
    done, fails, chk = collections.defaultdict(dict), [], 0
    L = None
    for f in sorted(glob.glob(f"{d}/c*.uartlog")):
        for line in open(f, errors="ignore"):
            m = re.match(r"MB chip \d+ N \d+ L (\d+)", line)
            if m:
                L = int(m.group(1))
            m = re.match(r"MB (\d+) (\d+) (\d+) (\S+) chip (\d+) done (\d+) bar (\d+)", line)
            if m:
                l, B, s, p, c, t, tb = m.groups()
                done[(int(l), int(B), int(s), p)][int(c)] = int(t)
            m = re.match(r"MBCHK (\d+) (\d+) (\d+) (\S+) e (\d+) k (\d+) maxerr_x1e9 (\d+) (PASS|FAIL)", line)
            if m:
                chk += 1
                if m.group(8) == "FAIL":
                    fails.append(line.strip())
    return L, done, chk, fails


def items_to_work(items):
    """Executable items -> lba.evaluate work dict (fractions in slices, tokens as counts)."""
    work = collections.defaultdict(list)
    own = {}
    for e, o, w, s0, s1, t0, t1 in items:
        if w == o:
            own[e] = (o, s0, s1, t0, t1)
    for e, o, w, s0, s1, t0, t1 in items:
        if w != o:
            h = lba.ring_hops(o, w)
            if s1 - s0 < lba.NSL:
                work[e].append((w, "row", (s1 - s0) / lba.NSL, h, lba.CHUNKS[0]))
            else:
                work[e].append((w, "tok", t1 - t0, h, lba.CHUNKS[0]))
    out = {}
    for e, (o, s0, s1, t0, t1) in own.items():
        out[e] = [(o, "own", (s1 - s0) / lba.NSL, 0, 0)] + work[e]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[f"{MB}/raw/phase4run-L{L}" for L in (83, 160, 300)])
    ap.add_argument("--plans", nargs="*", default=[f"{MB}/plans/v4/plans.csv", f"{MB}/plans/v5/plans.csv"])
    ap.add_argument("--out", default=f"{MB}/results/phase4.csv")
    ap.add_argument("--ids", default=lba.ROUTES)
    a = ap.parse_args()
    plans = {}
    for r in (r for pf in a.plans for r in csv.DictReader(open(pf))):
        plans[(int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]), r["plan"])] = (int(r["pred_P2"]), json.loads(r["items"]))
    ids = np.load(a.ids).astype(int)
    rows = []
    for d in a.runs:
        L, done, chk, fails = parse_run(d)
        if L is None:
            continue
        print(f"{d}: L{L}, {len(done)} plan-steps, {chk} checks, {len(fails)} FAIL")
        for f in fails[:10]:
            print("  ", f)
        M1a = lba.P1a(L)
        steps = collections.defaultdict(dict)
        for (l, B, s, p), per in done.items():
            if len(per) < 8:
                print(f"  incomplete: {l} {B} {s} {p}: chips {sorted(per)}")
                continue
            steps[(l, B, s)][p] = max(per.values())
        for (l, B, s), meas in sorted(steps.items()):
            if "P0" not in meas:
                continue
            kv = lba.steps_for(ids[l], B, 200, s + 1, 37)[s]
            place = lba.placement_by_freq(ids[l])
            fixed = {p: t for p, t in meas.items() if p.startswith("F-") or p == "P0"}
            bf, ba = min(fixed.values()), min(meas.values())
            for p, t in meas.items():
                pred2, items = plans[(L, B, l, s, p)]
                pred1a = max(lba.evaluate(items_to_work(items), kv, place, M1a))
                rows.append(dict(L=L, B=B, layer=l, step=s, plan=p, meas=t, pred_P2=pred2, pred_P1a=int(pred1a),
                                 speedup=meas["P0"] / t, dec_fixed=t / bf, dec_all=t / ba,
                                 err_P2=pred2 / t - 1, err_P1a=pred1a / t - 1))
    if not rows:
        sys.exit("no runs parsed")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary: mean over (layer, step)
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["L"], r["B"], r["plan"])].append(r)
    print("\n| L | B | plan | meas / P0 | decision vs best fixed | vs best executed | P2-model err | P1a-model err |")
    print("|---|---|---|---|---|---|---|---|")
    for (L, B, p) in sorted(agg, key=lambda k: (k[0], k[1], ["P0", "P1", "P1a", "P2"].index(k[2]) if k[2] in ("P0", "P1", "P1a", "P2") else 9)):
        if p not in ("P0", "P1", "P1a", "P2"):
            continue
        g = agg[(L, B, p)]
        f = lambda k: np.mean([x[k] for x in g])
        print(f"| {L} | {B} | {p} | {np.mean([1 / x['speedup'] for x in g]):.3f} | {f('dec_fixed'):.3f} | {f('dec_all'):.3f} "
              f"| {f('err_P2'):+.1%} | {f('err_P1a'):+.1%} |")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
