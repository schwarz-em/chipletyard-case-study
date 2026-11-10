#!/usr/bin/env python3
"""M6 gates 4-5: check F2 gptoss runs against the Spike goldens and the model.

For every POINT in each uartlog:
  - correctness, two parts (plans/M4.md gate 3: Spike and Saturn reduce vfredusum in a
    different order, so F2 is not bit-identical to Spike; the bit-identity reference is
    the same hardware):
    * xpoint: points of one run that differ only in placement (C, -P) must print
      bit-identical ROUTE/RECX/RECB lines (staging must not change any result);
    * check: against the Spike golden for the same (image, window, B, route, steps)
      (llm-bm/build-fpga/m6-gate5/golden/<image>-w<w>-B<B>-r<r>-n<n>.txt, or --golden):
      "identical", or "tol" when every step is present, ROUTE expert ids agree and
      sum|x| (RECX field 6; RECB likewise) is within TOL relative; otherwise FAIL
      (x[0] can move ~1e-2 when a Q8 activation rounding flips, so it is reported only);
  - timing: FWD mean over steps 1.. (step 0 is the warm-up), min, max; DMA bytes from
    scratchpad and HBM (last step); per-phase cycles per step;
  - model: the matching results/m6/predict-gos.csv row (piece, layer, pos0, routing,
    B, hbm conf, place, C) and the ratio F2 / model.
Writes a CSV (one row per point) and prints a summary.

  m6_check.py --jobs llm-bm/build-fpga/m6-gate5/jobs.txt --logs results/m6/gate5-f2 -o results/m6/gate5-f2/points.csv
  m6_check.py --log results/m6/gate4-f2/g4-L13.uartlog --image 20b-L13 --hbm q32 --steps 17 \
      --golden llm-bm/build-fpga/m6-gate4/spike-golden.txt -o results/m6/gate4-f2/points.csv
"""
import argparse, csv, os, re, struct, sys

TOL = 1e-3

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = f"{R}/llm-bm/build-fpga/m6-gate5/golden"
ROUTES = {0: "model", 1: "fixed", 2: "uniform"}
INFO = {"20b-L13": (13, "full"), "20b-L12": (12, "sliding"), "20b-cls": (None, None),
        "120b-L19": (19, "full"), "120b-L18": (18, "sliding")}


def points(path):
    """[(header dict, [lines])] for every POINT in a uartlog."""
    out, cur = [], None
    for ln in open(path, errors="replace"):
        ln = ln.rstrip("\n")
        if ln.startswith("POINT"):
            kv = dict(x.split("=") for x in ln.split()[2:])
            cur = ({k: int(v) for k, v in kv.items()}, [])
            out.append(cur)
        elif cur is not None:
            cur[1].append(ln)
    return out


def rec_lines(lines):
    return [l for l in lines if l.startswith(("ROUTE", "RECX", "RECB"))]


def fbits(h):
    return struct.unpack("<f", int(h, 16).to_bytes(4, "little"))[0]


def compare(got, want):
    """identical | tol | FAIL(<why>); plus max relative errors of sum|x| and x[0]."""
    if got == want:
        return "identical", 0.0, 0.0
    if len(got) != len(want):
        return f"FAIL(lines {len(got)}/{len(want)})", None, None
    es = ex = 0.0
    for g, w in zip(got, want):
        g, w = g.split(), w.split()
        if g[0] != w[0] or g[1:3] != w[1:3]:
            return "FAIL(order)", None, None
        if g[0] == "ROUTE":
            k = (len(g) - 3) // 2
            if g[3:3 + k] != w[3:3 + k]:
                return f"FAIL(route {g[2]})", None, None
            continue
        if g[0] == "RECX":
            sg, sw = fbits(g[5]), fbits(w[5])
            es = max(es, abs(sg - sw) / max(abs(sw), 1e-30))
            ex = max(ex, abs(fbits(g[4]) - fbits(w[4])) / max(abs(fbits(w[4])), 1e-30))
        elif g[3:] != w[3:]:            # RECB: compare numerically field by field
            for a, b in zip(g[3:], w[3:]):
                try:
                    fa, fb = fbits(a), fbits(b)
                    es = max(es, abs(fa - fb) / max(abs(fb), 1e-30))
                except ValueError:
                    if a != b:
                        return "FAIL(recb)", None, None
    return ("tol" if es <= TOL else "FAIL(tol)"), es, ex


def golden_lines(path):
    pts = points(path)
    if len(pts) != 1:
        sys.exit(f"{path}: expected one POINT, got {len(pts)}")
    return rec_lines(pts[0][1])


def load_model():
    rows = list(csv.DictReader(open(f"{R}/results/m6/predict-gos.csv")))
    idx = {}
    for r in rows:
        key = (r["model"], r["piece"], r["layer"], r["pos0"], r["routing"], r["B"], r["hbm"], r["place"], int(r["C_layer"]))
        idx[key] = r
    return idx


def check_log(log, image, hbm, steps, golden, model, rows, golddir=GOLD):
    layer, attn = INFO[image]
    cls = layer is None
    nbad = 0
    seen = {}                           # (win, B, route, only) -> first point's lines
    for hdr, lines in points(log):
        w, B, r, C, P = hdr["win"], hdr["B"], hdr.get("route", 0), hdr["C"], hdr.get("place", 0)
        gpath = golden or f"{golddir}/{image}-w{w}-B{B}-r{0 if cls else r}-n{steps}.txt"
        got = rec_lines(lines)
        want = golden_lines(gpath) if os.path.exists(gpath) else None
        ok, es, ex = ("nogold", None, None) if want is None else compare(got, want)
        xk = (w, B, r, hdr.get("only", 0))
        if xk in seen:
            xp = "same" if seen[xk] == got else "XDIFF"
        else:
            seen[xk] = got; xp = "first"
        if ok.startswith("FAIL") or xp == "XDIFF":
            nbad += 1
        fwd = [int(l.split()[2]) for l in lines if l.startswith("FWD")]
        dma = [l.split() for l in lines if l.startswith("DMA")]
        ph = {l.split()[1]: int(l.split()[2]) for l in lines if l.startswith("PHASE")}
        wt = {l.split()[1]: int(l.split()[2]) for l in lines if l.startswith("WAIT")}
        timed = fwd[1:] if len(fwd) > 1 else fwd
        mean = sum(timed) / len(timed) if timed else 0
        n = len(fwd) or 1
        if cls:
            key = (image.split("-")[0], "cls", "-1", "", "", str(B), hbm, "", C)
        else:
            key = (image.split("-")[0], "layer", str(layer), str(hdr["pos0"]), ROUTES[r], str(B), hbm, str(P), C)
        m = model.get(key)
        row = dict(log=os.path.basename(log), image=image, hbm=hbm, win=w, pos0=hdr["pos0"], B=B,
                   routing="" if cls else ROUTES[r], place="" if cls else P, C=C, steps=len(fwd), check=ok, xpoint=xp,
                   sum_rel=f"{es:.1e}" if es is not None else "", x0_rel=f"{ex:.1e}" if ex is not None else "",
                   fwd_mean=round(mean), fwd_min=min(timed) if timed else 0, fwd_max=max(timed) if timed else 0,
                   dma_busy=int(dma[-1][1]) if dma else 0, sp_bytes=int(dma[-1][2]) if dma else 0,
                   hbm_bytes=int(dma[-1][3]) if dma else 0,
                   model_fwd=m["fwd_cycles"] if m else "", model_hbm_bytes=m["hbm_bytes"] if m else "",
                   f2_over_model=round(mean / float(m["fwd_cycles"]), 4) if m and mean else "",
                   **{f"ph_{k}": round(v / n) for k, v in ph.items() if v},
                   **{f"wait_{k}": round(v / n) for k, v in wt.items() if v})
        rows.append(row)
        print(f"{row['log']} {image} {hbm} pos0={hdr['pos0']} B={B} {row['routing']} P={row['place']} C={C}: {ok} xpoint={xp} sum_rel={row['sum_rel']}; "
              f"FWD {mean/1e6:.2f}M (model {float(m['fwd_cycles'])/1e6:.2f}M, x{row['f2_over_model']})" if m else
              f"{row['log']} {image} {hbm} pos0={hdr['pos0']} B={B} C={C}: {ok} xpoint={xp}; FWD {mean/1e6:.2f}M (no model row)")
    return nbad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs"); ap.add_argument("--logs")
    ap.add_argument("--log"); ap.add_argument("--image"); ap.add_argument("--hbm"); ap.add_argument("--steps", type=int)
    ap.add_argument("--golden"); ap.add_argument("--golddir")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    model = load_model()
    rows, bad = [], 0
    if a.jobs:
        for ln in open(a.jobs):
            if ln.startswith("#") or not ln.strip():
                continue
            job, conf, img, w, B, r, P, caps, n = ln.split()
            log = f"{a.logs}/{job}.uartlog"
            if not os.path.exists(log):
                print(f"{job}: no log yet"); continue
            bad += check_log(log, img, conf, int(n), None, model, rows,
                             a.golddir or os.path.join(os.path.dirname(os.path.abspath(a.jobs)), "golden"))
    else:
        bad += check_log(a.log, a.image, a.hbm, a.steps, a.golden, model, rows)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(os.path.abspath(a.o)), exist_ok=True)
    with open(a.o, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print(f"{len(rows)} points, {bad} FAIL/XDIFF -> {a.o}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
