#!/usr/bin/env python3
"""M6 gates 8/9: check an F2 N-chip TP run (one uartlog per chip).

Per POINT:
  - XH (hash of the layer output x) must be identical on every chip at every step;
  - chip 1's RECX lines vs the single-chip Spike golden (same win, B, route, steps): same
    experts and sum|x| within TOL (the all-reduce changes the summation order, so not
    bit-identical; plans/M6.md);
  - FWD: per-step max over chips (the step time), mean over the timed steps (step 0 is
    warm-up); COLL push/wait/reduce per collective, chip 1;
  - model: results/m6/predict-gos.csv row piece layer-tp<N> (C clamped to the scratchpad
    less the TP RX area).
  m6_tp_f2_check.py results/m6/gate9-f2/q8 --hbm q8 --steps 4 -o results/m6/gate9-f2/q8/points.csv
"""
import argparse, csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m6_check as M

RX = 512 * 1024
SP = 16 << 20


def per_point(path):
    out = []
    for hdr, lines in M.points(path):
        out.append((hdr, lines))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--hbm", required=True); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--image", default="20b-L13"); ap.add_argument("--golddir", default=M.GOLD)
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    logs = sorted(glob.glob(f"{a.dir}/c*.uartlog"))
    n = len(logs)
    chips = [per_point(l) for l in logs]
    model = M.load_model()
    layer, _ = M.INFO[a.image]
    rows, bad = [], 0
    npts = min(len(c) for c in chips)
    for k in range(npts):
        hdr = chips[0][k][0]
        w, B, r, C = hdr["win"], hdr["B"], hdr.get("route", 0), hdr["C"]
        xh = [[l for l in c[k][1] if l.startswith("XH")] for c in chips]
        same = all(x == xh[0] for x in xh) and len(xh[0]) > 0
        fw = [[int(l.split()[2]) for l in c[k][1] if l.startswith("FWD")] for c in chips]
        nst = min(len(f) for f in fw)
        step = [max(f[i] for f in fw) for i in range(nst)]
        timed = step[1:] if nst > 1 else step
        mean = sum(timed) / len(timed) if timed else 0
        g = f"{a.golddir}/{a.image}-w{w}-B{B}-r{r}-n{a.steps}.txt"
        got = M.rec_lines(chips[0][k][1])
        ok, es, _ = M.compare(got, M.golden_lines(g)) if os.path.exists(g) else ("nogold", None, None)
        if ok == "identical":
            ok = "tol"                      # TP is never expected to be identical
        complete = nst == a.steps and all(len(x) == a.steps for x in xh)
        if not same or ok.startswith("FAIL") or not complete:
            bad += 1
        cm = min(C, SP - RX)
        key = (a.image.split("-")[0], f"layer-tp{n}", str(layer), str(hdr["pos0"]), M.ROUTES[r], str(B), a.hbm, "0", cm)
        m = model.get(key)
        coll = {}
        for l in chips[0][k][1]:
            if l.startswith("COLL"):
                f = l.split()
                c = coll.setdefault(f[2], [0, 0, 0])
                for i in range(3):
                    c[i] += int(f[3 + i])
        row = dict(point=k, hbm=a.hbm, B=B, route=M.ROUTES[r], C=C, steps=nst, xh_identical=same, check=ok,
                   sum_rel=f"{es:.1e}" if es is not None else "", fwd_mean=round(mean),
                   model_fwd=m["fwd_cycles"] if m else "",
                   f2_over_model=round(mean / float(m["fwd_cycles"]), 4) if m and mean else "",
                   **{f"coll_{c}_{t}": round(v[i] / max(nst, 1)) for c, v in coll.items()
                      for i, t in enumerate(("push", "wait", "red"))})
        rows.append(row)
        print(f"point {k} {a.hbm} B={B} C={C}: steps {nst}/{a.steps} XH {'same' if same else 'DIFFER'} "
              f"{ok} sum_rel={row['sum_rel']} FWD {mean/1e6:.2f}M"
              + (f" (model {float(m['fwd_cycles'])/1e6:.2f}M, x{row['f2_over_model']})" if m else " (no model row)"))
    keys = []
    for r in rows:
        keys += [x for x in r if x not in keys]
    with open(a.o, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print(f"{n} chips, {len(rows)} points, {bad} bad -> {a.o}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
