#!/usr/bin/env python3
"""M4 gate 6: the M1 model's prediction for the M4 FPGA runs (one chiplet,
stories15M), at the capacities of llm-bm/build-fpga/m4 (make_m4_fpga_bins.sh).

Same configuration as the implementation: placement small_first with KV after
weights (place.c), KV read in place (mapping.KV_PATH = "direct", plans/M4.md
S5), staging chunk and depth from iris_measured.yaml. A run decodes positions
0..STEPS-1; m4_parse.py averages steps 1.., so the prediction averages the
pipelined estimate over the same positions.

Usage: m4_predict.py [--steps 32] [--out results/m4/predict-fpga.csv]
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
POINTS = [  # (label, B, capacity bytes): the make_m4_fpga_bins.sh binaries
    ("s4-C0", 1, 0), ("s16-C2M", 1, 2 * MiB), ("s4-Cmax", 1, 4 * MiB), ("s16-C4M", 1, 4 * MiB),
    ("s8-Cmax", 1, 8 * MiB), ("s16-C8M", 1, 8 * MiB), ("s16-C12M", 1, 12 * MiB), ("s16-Cmax", 1, 16 * MiB),
    ("s4-C0", 4, 0), ("s4-Cmax", 4, 4 * MiB), ("s8-Cmax", 4, 8 * MiB), ("s16-Cmax", 4, 16 * MiB),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--hbm-bytes", type=float, default=None, help="override hbm_bytes (B/cycle)")
    ap.add_argument("--params", action="append", default=[],
                    help="extra params YAML in tools/perfmodel/params, loaded last (e.g. iris_m6.yaml)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m4", "predict-fpga.csv"))
    a = ap.parse_args()
    pdir = os.path.join(ROOT, "tools", "perfmodel", "params")
    hw = HW.load(os.path.join(pdir, "iris_nominal.yaml"), os.path.join(pdir, "iris_measured.yaml"),
                 *[os.path.join(pdir, x) for x in a.params])
    if a.hbm_bytes:
        hw = hw.with_(hbm_bytes=a.hbm_bytes)
    wl = Workload.from_blob(os.path.join(ROOT, "models", "blob", "stories15M.lbm"))
    rows = []
    for label, B, cap in POINTS:
        tot, phases, util, kv = 0.0, {}, {}, None
        pos = list(range(1, a.steps))
        for p in pos:
            plan = mapping.build(wl, B, p, 1, cap, "tp", policy="small_first", kv_policy="after_weights")
            r = timing.estimate(hw, plan, B)["pipelined"]
            tot += r.cycles
            for k, v in r.phases.items():
                phases[k] = phases.get(k, 0.0) + v / len(pos)
            util = r.util
            kv = plan.kv_home
        cyc = tot / len(pos)
        row = dict(label=label, model="stories15M", B=B, ctx=a.steps, n=1, cap_per_chiplet=cap,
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
        print(f"{r['label']:9s} B={r['B']} C={r['cap_per_chiplet'] / MiB:5.1f} MiB kv={r['kv_home']:3s} "
              f"{r['pipelined_cycles']:8d} cycles/step  {r['pipelined_tok_s']:7.1f} tok/s at 1 GHz")


if __name__ == "__main__":
    main()
