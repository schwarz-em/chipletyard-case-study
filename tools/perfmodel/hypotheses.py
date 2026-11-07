"""Numbers behind plans/RTL_MOTIVATION.md H1-H7 and E1/E4/E5, for one or more param sets.

Usage (from the study root):
    PYTHONPATH=tools .venv/bin/python -m perfmodel.hypotheses \
        --set nominal=iris_nominal.yaml --set measured=iris_nominal.yaml,iris_measured.yaml \
        [--out results/m1-hypotheses/hypotheses.md]

Every number is the `pipelined` estimator (tok/s at freq_hz) unless the column says
otherwise. `perfect` is the abstract-simulator baseline. ctx = 256, policy small_first.
"""
from __future__ import annotations

import argparse
import os

from . import mapping, timing
from .hw import HW
from .sweep import ROOT, weights_total
from .workload import Workload

CTX = 256
POL = "small_first"


def run(wl, hw, B, n, cap, ctx=CTX, **kw):
    kw.setdefault("policy", POL)
    plan = mapping.build(wl, B, ctx - 1, n, cap, **kw)
    est = timing.estimate(hw, plan, B)
    p, f = est["pipelined"], est["perfect"]
    return dict(tok=B * hw.freq_hz / p.cycles, perf=B * hw.freq_hz / f.cycles,
                cu=p.util.get("compute_util", 0), du=p.util.get("dma_util", 0), ph=p.phases,
                kv=plan.kv_home, cycles=p.cycles)


def cap_for(wl, n, ratio):
    return weights_total(wl, True) / (n * ratio)


def h1(hw, wl):
    rows = []
    for hbm, outst in ((8, 32), (32, 32), (32, 128)):
        h = hw.with_(hbm_bytes=hbm, dma_outstanding=outst)
        a = run(wl, h, 1, 1, cap_for(wl, 1, 0.5))
        s = run(wl, h, 1, 1, cap_for(wl, 1, 3.0))
        rows.append(f"| HBM {hbm} B/cyc port, {outst} outstanding (stream {h.stream_bw('hbm'):.1f} B/cyc) "
                    f"| {a['tok']:.0f} | {s['tok']:.0f} | {a['tok'] / s['tok']:.2f}x |")
    return ("**H1.** SRAM's worth at N=1, B=1 (stories15M): all-fit (ratio 0.5) vs spilled (ratio 3).\n\n"
            "| HBM config | all-fit tok/s | ratio-3 tok/s | SRAM gain |\n|---|---|---|---|\n" + "\n".join(rows))


def h2_h3(hw, wl):
    out = []
    for ratio in (0.5, 1.1, 2.0, 3.0):
        r = run(wl, hw, 1, 1, cap_for(wl, 1, ratio))
        top = sorted(((k, v) for k, v in r["ph"].items() if v > 0), key=lambda x: -x[1])[:3]
        tops = ", ".join(f"{k} {100 * v / r['cycles']:.0f}%" for k, v in top)
        out.append(f"| {ratio} | {r['tok']:.0f} | {r['perf']:.0f} | {r['cu']:.2f} | {r['du']:.2f} | {r['kv']} | {tops} |")
    return ("**H2/H3.** N=1, B=1, stories15M: utilization and top phases vs weights/SRAM.\n\n"
            "| ratio | pipelined tok/s | perfect tok/s | compute util | DMA util | KV home | top phases |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(out))


def h4(hw, wl):
    base = run(wl, hw, 1, 1, cap_for(wl, 1, 0.25))["tok"]
    knee = None
    out = []
    for i in range(30, 161, 5):
        ratio = i / 100
        r = run(wl, hw, 1, 1, cap_for(wl, 1, ratio))
        if knee is None and r["tok"] < 0.95 * base:
            knee = ratio
        if i % 10 == 0:
            out.append(f"{ratio:.1f}:{r['tok']:.0f}({r['kv']})")
    return (f"**H4.** Knee (first ratio with < 95% of all-fit tok/s), N=1, B=1, ctx {CTX}, stories15M: "
            f"**{knee}**. Curve: " + "  ".join(out))


def h5(hw, wls):
    out = []
    for m in ("stories15M", "stories42M"):
        wl = wls[m]
        cells = []
        for n in (1, 2, 3, 4, 6, 8):
            r = run(wl, hw, 1, n, 8 * 2 ** 20)
            cells.append(f"N={n}: {r['tok']:.0f}")
        out.append(f"- {m}, 8 MiB/chiplet, B=1: " + ", ".join(cells))
    return "**H5.** Fixed SRAM per chiplet, more chiplets:\n\n" + "\n".join(out)


def h6(hw, wl, n):
    cap = cap_for(wl, n, 0.5)
    b0 = run(wl, hw, 1, n, cap)["tok"]
    bw = run(wl, hw.with_(d2d_frames=hw.d2d_frames * 16, d2d_outstanding=hw.d2d_outstanding * 16), 1, n, cap)["tok"]
    lat = run(wl, hw.with_(d2d_one_way=hw.d2d_one_way * 4, d2d_rtt=hw.d2d_rtt * 4), 1, n, cap)["tok"]
    return (f"**H6/E5.** stories15M N={n}, all-fit, B=1: base {b0:.0f} tok/s; 16x D2D bandwidth "
            f"{bw / b0 - 1:+.1%}; 4x D2D latency {lat / b0 - 1:+.1%}.")


def h7(hw, wl):
    a = run(wl, hw, 16, 1, cap_for(wl, 1, 0.5))
    s = run(wl, hw, 16, 1, cap_for(wl, 1, 3.0))
    attn = a["ph"].get("attn", 0) / a["cycles"]
    return (f"**H7.** B=16, N=1, stories15M: all-fit {a['tok']:.0f} tok/s, ratio 3 {s['tok']:.0f} "
            f"({s['tok'] / a['tok'] - 1:+.1%}); attention {attn:.0%} of the all-fit step; KV home {a['kv']}.")


def e1_e4(hw, wl):
    out = []
    for ratio in (0.5, 2.0):
        cap = cap_for(wl, 2, ratio)
        rows = {}
        for mp in ("tp", "pp"):
            r = run(wl, hw, 1, 2, cap, mapping=mp)
            rows[mp] = r
        comm = rows["tp"]["ph"].get("comm", 0) / rows["tp"]["cycles"]
        out.append(f"| {ratio} | {rows['tp']['tok']:.0f} | {rows['pp']['tok']:.0f} | {comm:.0%} | "
                   f"{rows['tp']['du']:.2f} |")
    return ("**E1/E4.** stories42M, N=2, B=1: TP vs PP and TP's communication share.\n\n"
            "| ratio | TP tok/s | PP tok/s | TP comm share | TP DMA util |\n|---|---|---|---|---|\n" + "\n".join(out))


def report(name, hw, wls):
    wl = wls["stories15M"]
    parts = [f"## {name}", h1(hw, wl), h2_h3(hw, wl), h4(hw, wl), h5(hw, wls),
             h6(hw, wl, 3), h6(hw, wl, 6), h7(hw, wl), e1_e4(hw, wls["stories42M"])]
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[],
                    help="name=params.yaml[,more.yaml] (default: nominal and nominal+measured)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m1-hypotheses", "hypotheses.md"))
    a = ap.parse_args()
    sets = a.set or ["nominal=iris_nominal.yaml", "measured=iris_nominal.yaml,iris_measured.yaml"]
    wls = {m: Workload.from_blob(os.path.join(ROOT, "models", "blob", f"{m}.lbm"))
           for m in ("stories15M", "stories42M")}
    text = ["# RTL_MOTIVATION hypotheses: model numbers per parameter set\n",
            f"pipelined estimator unless noted; ctx {CTX}; spill policy {POL}. Generated by tools/perfmodel/hypotheses.py.\n"]
    for s in sets:
        name, files = s.split("=", 1)
        text.append(report(name, HW.load(*files.split(",")), wls))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n\n".join(text) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
