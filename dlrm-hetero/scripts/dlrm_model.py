#!/usr/bin/env python3
"""Analytical model of DLRM inference on BOOM (gather) + Iris (MLP), pipelined, per batch.

  dlrm_model.py [-o results/model]       -> prints the table, writes <o>.json / <o>.md

Workload terms come from the configs (results/images/rmN-b64/summary.json). Hardware
terms are per-unit costs; each is either a prior (D0 microbenchmark) or fitted on a
subset of configs and checked on the rest (see FIT below). Measured values are the F2
r3 steady-state medians (results/runs/rmN-r3.json) and the BOOM-only runs (rmN-local.json).

Per batch of B samples:
  rows   = B * T * L                       embedding rows gathered (BOOM)
  nq     = B * (m_den + T * dim)           values quantized to Q8_0 (BOOM)
  T_gather = rows * (c_miss + dim * c_elem)
  T_quant  = nq * c_q
  T_B      = T_gather + T_quant            (BOOM per batch, Iris-offload case)
  per Iris layer l (n_in -> rows_pad, rows padded to 32):
  T_l      = B*n_in*rows_pad / R_I + B*rows_pad * c_out + c_call
  T_pull   = block_bytes / BW_pull
  T_I      = sum_l T_l + T_pull + T_scrub  (Iris per batch)
  T_pipe   = max(T_B, T_I)                 (two-slot pipeline: steady state = slower chip)
  T_alone  = T_gather + T_quant + MACs / R_B   (BOOM does the MLP too)
  speedup  = T_alone / T_pipe
  Iris-bound  <=>  T_I > T_B
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFGS = ("rm1", "rm2", "rm3")
B = 64


def workload(c):
    s = json.load(open(f"{ROOT}/results/images/{c}-b64/summary.json"))
    T, dim, L, m = s["tables"], s["dim"], s["lookups"], s["m_den"]
    layers = []
    for ln in (s["ln_bot"], s["ln_top"]):
        for a, b in zip(ln[:-1], ln[1:]):
            layers.append((int(a), int(b), int(-(-b // 32) * 32)))   # n_in, rows, rows_pad
    macs = sum(a * b for a, b, _ in layers)                            # true MACs per sample
    return dict(T=T, dim=dim, L=L, m_den=m, layers=layers, macs_sample=macs,
                rows=B * T * L, nq=B * (m + T * dim), block=s["block_bytes"])


def measured(c):
    t = json.load(open(f"{ROOT}/results/runs/{c}-r3.json"))["table"]
    loc = json.load(open(f"{ROOT}/results/runs/{c}-local.json"))["table"]["local"]
    s = t["steady"]
    return dict(gather=s["gather"], quant=s["quant"], post=s["post"], layers=s["iris_layers"],
                iris_work=s["iris_work"], pull=s["iris_pull"], scrub=s["iris_scrub"],
                pipe=t["per_batch_loop"], boom_busy=t["boom_busy_frac"], iris_busy=t["iris_busy_frac"],
                mlp_alone_rowmajor=loc["mlp"], mlp_alone_packed=t["local"]["mlp"])


def fit(W, M):
    """FIT: which configs each parameter comes from (held-out configs check it)."""
    p = {}
    # gather: c_miss + dim*c_elem per row; RM1 (dim 32) + RM2 (dim 64) -> 2 eqs; RM3 held out
    A = np.array([[W[c]["rows"], W[c]["rows"] * W[c]["dim"]] for c in ("rm1", "rm2")], float)
    y = np.array([M[c]["gather"] for c in ("rm1", "rm2")])
    p["c_miss"], p["c_elem"] = np.linalg.solve(A, y)
    # quant: cycles per value; RM1 only; RM2/RM3 held out
    p["c_q"] = M["rm1"]["quant"] / W["rm1"]["nq"]
    # Iris layer model: fit on RM3's layers only (least squares); RM1/RM2 layers held out
    rows, ys = [], []
    for (a, b, bp), y in zip(W["rm3"]["layers"], M["rm3"]["layers"]):
        rows.append([B * a * bp, B * bp, 1.0]); ys.append(y)
    inv_r, p["c_out"], p["c_call"] = np.linalg.lstsq(np.array(rows), np.array(ys), rcond=None)[0]
    p["R_I"] = 1 / inv_r
    # BOOM MLP: MACs/cycle of the scalar row-major kernel; RM2 BOOM-only run; RM1/RM3 held out
    p["R_B"] = B * W["rm2"]["macs_sample"] / M["rm2"]["mlp_alone_rowmajor"]
    # prior from D0(a): mempress pull, 64-256 KiB, BOOM DRAM -> Iris spad
    p["BW_pull"] = 11.0
    # Iris L1 scrub: 256 KiB of scalar loads (fixed code path), measured once (same in every run)
    p["T_scrub"] = M["rm1"]["scrub"]
    p["fit_sets"] = {"c_miss,c_elem": "rm1,rm2", "c_q": "rm1", "R_I,c_out,c_call": "rm3 layers",
                     "R_B": "rm2", "BW_pull": "D0(a) prior", "T_scrub": "rm1"}
    return p


def predict(w, p):
    g = w["rows"] * (p["c_miss"] + w["dim"] * p["c_elem"])
    q = w["nq"] * p["c_q"]
    lay = [B * a * bp / p["R_I"] + B * bp * p["c_out"] + p["c_call"] for a, b, bp in w["layers"]]
    pull = w["block"] / p["BW_pull"]
    TB = g + q
    TI = sum(lay) + pull + p["T_scrub"]
    alone = g + q + B * w["macs_sample"] / p["R_B"]
    pipe = max(TB, TI)
    return dict(gather=g, quant=q, layers=lay, iris_work=sum(lay), pull=pull, T_B=TB, T_I=TI,
                pipe=pipe, alone=alone, speedup=alone / pipe, bound="Iris" if TI > TB else "BOOM",
                boom_busy=TB / pipe, iris_busy=TI / pipe)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-o", default=f"{ROOT}/results/model")
    a = ap.parse_args()
    W = {c: workload(c) for c in CFGS}; M = {c: measured(c) for c in CFGS}
    p = fit(W, M)
    P = {c: predict(W[c], p) for c in CFGS}
    for c in CFGS:   # measured BOOM-alone: faster kernel per config (results/README.md rule)
        m = M[c]; m["alone"] = m["gather"] + m["quant"] + min(m["mlp_alone_rowmajor"], m["mlp_alone_packed"])
        m["speedup"] = m["alone"] / m["pipe"]
        m["T_B"] = m["gather"] + m["quant"] + m["post"]; m["T_I"] = m["iris_work"] + m["pull"] + m["scrub"]
        m["bound"] = "Iris" if m["iris_busy"] > m["boom_busy"] else "BOOM"
    f = lambda v: f"{v / 1e6:,.2f}"
    o = ["| config | quantity | model (M cycles) | measured (M cycles) | error |", "|---|---|---|---|---|"]
    for c in CFGS:
        for k, lab in (("gather", "BOOM gather"), ("quant", "BOOM quantize"), ("iris_work", "Iris MLP"),
                       ("T_B", "BOOM per batch T_B"), ("T_I", "Iris per batch T_I"), ("pipe", "end-to-end T_pipe"),
                       ("alone", "BOOM alone T_alone")):
            o.append(f"| {c.upper()} | {lab} | {f(P[c][k])} | {f(M[c][k])} | {100 * (P[c][k] / M[c][k] - 1):+.0f}% |")
        o.append(f"| {c.upper()} | bottleneck / speedup | {P[c]['bound']} / {P[c]['speedup']:.1f}x | "
                 f"{M[c]['bound']} / {M[c]['speedup']:.1f}x | |")
    par = (f"c_miss {p['c_miss']:.0f} cyc/row, c_elem {p['c_elem']:.2f} cyc/elem, c_q {p['c_q']:.1f} cyc/value, "
           f"R_I {p['R_I']:.1f} MAC/cyc, c_out {p['c_out']:.1f} cyc/output, c_call {p['c_call']:,.0f} cyc/layer, "
           f"R_B {p['R_B']:.3f} MAC/cyc, BW_pull {p['BW_pull']} B/cyc, T_scrub {p['T_scrub']:,.0f} cyc")
    txt = "Parameters: " + par + "\n\nFit sets: " + json.dumps(p["fit_sets"]) + "\n\n" + "\n".join(o) + "\n"
    print(txt)
    open(a.o + ".md", "w").write(txt)
    conv = lambda d: {k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in d.items()}
    json.dump({"params": conv(p), "workload": W, "model": P, "measured": M}, open(a.o + ".json", "w"), indent=1,
              default=float)


if __name__ == "__main__":
    main()
