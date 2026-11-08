#!/usr/bin/env python3
"""M5 gate 6: the model's prediction for the M5 multi-chip runs (Megatron TP,
direct all-reduce pushed by hart-0 vector stores; iris_measured.yaml M5 gate 0),
at the points of llm-bm/build-fpga/make_m5_fpga_bins.sh, gate 4 (metasim) and
gate 7 (42M, N=2). Written before the gate 5 results (plans/M5.md gate 6).

Derived from m4_predict.py:

Same configuration as the implementation: placement small_first with KV after
weights (place.c), KV read in place (mapping.KV_PATH = "direct", plans/M4.md
S5), staging chunk and depth from iris_measured.yaml. A run decodes positions
0..STEPS-1; m4_parse.py averages steps 1.., so the prediction averages the
pipelined estimate over the same positions.

Usage: m5_predict.py [--steps 32] [--out results/m5/predict-fpga.csv]
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from perfmodel import mapping, timing  # noqa: E402
from perfmodel.hw import HW  # noqa: E402
from perfmodel.workload import Workload  # noqa: E402

MiB = 1 << 20
POINTS = [  # (label, model, B, N, capacity bytes per chip, steps)
    ("g4-tiny-tp2-C0", "tiny", 1, 2, 0, 4), ("g4-tiny-tp2-Cmax", "tiny", 1, 2, 4 * MiB, 4),
    ("s8-15M-tp3-B1-C0", "stories15M", 1, 3, 0, None), ("s8-15M-tp3-B1-C3M", "stories15M", 1, 3, 3 * MiB, None),
    ("s8-15M-tp3-B1-Cmax", "stories15M", 1, 3, 8 * MiB, None),
    ("s8-15M-tp3-B4-C0", "stories15M", 4, 3, 0, None), ("s8-15M-tp3-B4-Cmax", "stories15M", 4, 3, 8 * MiB, None),
    ("s16-42M-tp2-B1-C0", "stories42M", 1, 2, 0, None), ("s16-42M-tp2-B1-Cmax", "stories42M", 1, 2, 16 * MiB, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--hbm-bytes", type=float, default=None, help="override hbm_bytes (B/cycle)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m5", "predict-fpga.csv"))
    a = ap.parse_args()
    pdir = os.path.join(ROOT, "tools", "perfmodel", "params")
    hw = HW.load(os.path.join(pdir, "iris_nominal.yaml"), os.path.join(pdir, "iris_measured.yaml"))
    if a.hbm_bytes:
        hw = hw.with_(hbm_bytes=a.hbm_bytes)
    wls = {}
    rows = []
    for label, model, B, n, cap, steps in POINTS:
        if model not in wls:
            wls[model] = Workload.from_blob(os.path.join(ROOT, "models", "blob", f"{model}.lbm"))
        wl = wls[model]
        steps = steps or a.steps
        tot, phases, util, kv = 0.0, {}, {}, None
        pos = list(range(1, steps))
        for p in pos:
            plan = mapping.build(wl, B, p, n, cap, "tp", policy="small_first", kv_policy="after_weights",
                                 coll_algo=hw.coll_algo)
            r = timing.estimate(hw, plan, B)["pipelined"]
            tot += r.cycles
            for k, v in r.phases.items():
                phases[k] = phases.get(k, 0.0) + v / len(pos)
            util = r.util
            kv = plan.kv_home
        cyc = tot / len(pos)
        row = dict(label=label, model=model, B=B, ctx=steps, n=n, cap_per_chiplet=cap,
                   kv_home=kv, pipelined_cycles=round(cyc), pipelined_tok_s=B * hw.freq_hz / cyc,
                   sp_bytes=round(util.get("sp_bytes", 0)), hbm_bytes=round(util.get("hbm_bytes", 0)))
        row.update({f"ph_{k}": round(v) for k, v in phases.items()})
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['label']:20s} B={r['B']} N={r['n']} C={r['cap_per_chiplet'] / MiB:5.1f} MiB kv={r['kv_home']:3s} "
              f"{r['pipelined_cycles']:8d} cycles/step  {r['pipelined_tok_s']:7.1f} tok/s at 1 GHz")


if __name__ == "__main__":
    main()
