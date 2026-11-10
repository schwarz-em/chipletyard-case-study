#!/usr/bin/env python3
"""M6 S5: the model's prediction for the GPT-OSS one-layer and classifier runs
(plans/M6.md D3-D5, gates 4-5), one row per F2 point.

Assumptions (details in results/m6/predict-gos.md):
  - Hardware: iris_nominal + iris_measured + iris_m6 (q32 HBM conf, 13.7 B/cycle)
    or + iris_m6_q8 (4.21 B/cycle, F2), then gptoss_layer.yaml (attention at
    head_dim 64, KV read from DRAM, small-op rates: derived/assumed, unmeasured).
  - Bytes, chunks, placement and staging order mirror the binary exactly
    (perfmodel/gptoss.py); DMA bytes equal the binary's DMA counters.
  - A run is 17 steps at positions pos0..pos0+16; step 0 is the warm-up, so
    FWD is the mean over steps 1..16 (min/max reported). Each step starts with
    the 2-slot ring full (the next step's prefix is queued during the experts).
  - Routing: fixed = experts 0-3; uniform = the binary's xorshift64, seed 1
    (the same expert sets as the run); model = HF router picks
    (models/dumps/<m>/route_ids.npy) of passages 0..B-1 at the timed tokens.
    hbm_bytes / sp_bytes are means over the 16 simulated steps;
    *_exp columns are the analytic expectation (uniform: P(used) = 1-(1-4/E)^B;
    model: per-token pick frequency over all dumped tokens of the layer,
    sequences independent).
  - place: gptoss -P (0 attention first, D4; 1 experts hottest first, then
    attention, then router). The classifier has one matrix (place empty).
  - C is the per-layer budget (-C); C_chip = L x C (D4). The classifier is its
    own binary; its C is the chip's.
  - TP rows (piece layer-tpN, gate 8 point only): rank 0's shard (the largest: N=3
    24/24/16 q heads, N=4 23/23/22/22 intermediate groups), the critical path;
    all-reduces after wo and the MoE sum (direct push N=3, ring N=4, iris_measured
    M5 collective costs). C is per chip.
  - Kernel costs calibrated on gate 8 F2 (params/gptoss_layer.yaml): attention
    209 cycles/(head, timestep), matmul chunk-shape scales, scalar small ops.
  - bound: "memory" if hart 0 waits on staging for more than 5% of FWD
    (fwd > 1.05 x compute busy), else "compute".

Usage: m6_predict.py [--models 20b] [--caps MiB ...] [--no-cls] [--out results/m6/predict-gos.csv]
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from perfmodel import gptoss as G  # noqa: E402
from perfmodel.hw import HW  # noqa: E402

KiB, MiB = 1 << 10, 1 << 20
CAPS = [0, 256 * KiB, 700000, 2 * MiB, 4 * MiB, 8 * MiB, 16 * MiB]   # 700000 = the F2 jobs' 16 MiB / 24 point
LAYER_POINTS = [(12, 2048), (13, 128), (13, 2048)]     # (layer, pos0): sliding@2048, full@128, full@2048
LAYER_POINTS_BY_MODEL = {"20b": LAYER_POINTS, "120b": [(18, 2048), (19, 128), (19, 2048)]}   # the dumped layers
ROUTINGS = ["model", "fixed", "uniform"]
PLACES = [0, 1]
TP_N = [3, 4]
TP_CAPS = [0, 4 * MiB, 8 * MiB, 16 * MiB - 512 * KiB]   # gates 8/9: per chip; the top point is the scratchpad less the TP RX area     # gptoss -P: 0 attention first (D4), 1 experts first
BATCHES = [1, 4]
HBM = {"q32": ["iris_m6.yaml"], "q8": ["iris_m6.yaml", "iris_m6_q8.yaml"]}
CFGS = {"20b": G.GOS_20B, "120b": G.GOS_120B}
STEPS = 17          # pack_gptoss.py --ntok 17: 1 warm-up + 16 timed
PH_NAMES = {"embed": "router", "w13": "gate_up", "w2": "down"}
PHASES = ["router", "rmsnorm", "quant", "qkv", "rope", "attn", "wo", "gate_up", "down", "eltwise", "cls"]


def load_hw(conf):
    pdir = os.path.join(ROOT, "tools", "perfmodel", "params")
    files = ["iris_nominal.yaml", "iris_measured.yaml"] + HBM[conf] + ["gptoss_layer.yaml"]
    return HW.load(*[os.path.join(pdir, f) for f in files])


def summarize(costs, B):
    cyc = np.array([c.cycles for c in costs])
    comp = float(np.mean([c.compute for c in costs]))
    fwd = float(cyc.mean())
    row = dict(fwd_cycles=round(fwd), fwd_min=round(cyc.min()), fwd_max=round(cyc.max()),
               compute_cycles=round(comp), dma_cycles=round(np.mean([c.dma for c in costs])),
               stall_cycles=round(fwd - comp), bound="memory" if fwd > 1.05 * comp else "compute",
               hbm_bytes=round(np.mean([c.hbm_bytes for c in costs])),
               sp_bytes=round(np.mean([c.sp_bytes for c in costs])),
               kv_bytes=round(np.mean([c.kv_bytes for c in costs])))
    ph = {}
    for c in costs:
        for k, v in c.phases.items():
            k = PH_NAMES.get(k, k)
            ph[k] = ph.get(k, 0.0) + v / len(costs)
    row.update({f"ph_{k}": round(ph.get(k, 0.0)) for k in PHASES})
    return row


def layer_rows(model, cfg, route_ids, tp=1, points=None, routings=None, batches=None, caps=None,
               places=None):
    """tp > 1: rank 0's shard, the largest (N = 3: 24 q heads; N = 4: 23 of 90 groups),
    which is the critical path: both all-reduces wait for it."""
    rows = []
    hws = {k: load_hw(k) for k in HBM}
    for layer, pos0 in points or LAYER_POINTS_BY_MODEL[model]:
        lay = G.GosLayer(cfg, layer, tp, 0)
        order = G.expert_order(cfg, layer, route_ids)
        for routing in routings or ROUTINGS:
            if routing == "model" and route_ids is None:
                continue
            for B in batches or BATCHES:
                ids_all = G.route_steps(cfg, routing, B, STEPS, layer, pos0, route_ids)[1:]
                pu = G.p_used(cfg, routing, B, layer, route_ids)
                for conf, hw, place, cap in ((c, h, p, k) for c, h in hws.items()
                                             for p in (places or PLACES) for k in (caps or CAPS)):
                        res = lay.place(cap, order, place)
                        costs = [G.step_cost(hw, lay.program(B, pos0 + 1 + i, ids, res), B, ids)
                                 for i, ids in enumerate(ids_all)]
                        sp_e, hbm_e = lay.expected_bytes(res, pu)
                        row = dict(piece="layer" if tp == 1 else f"layer-tp{tp}", tp=tp,
                                   q_heads=lay.nh, inter=lay.inter, model=model, layer=layer,
                                   attn="sliding" if cfg.sliding(layer) else "full", pos0=pos0,
                                   routing=routing, B=B, hbm=conf, place=place, hbm_Bpc=hw.hbm_bytes,
                                   C_layer=cap, C_layer_MiB=round(cap / MiB, 4),
                                   C_chip_MiB=round(cfg.layers * cap / MiB, 2),
                                   resident_bytes=sum(lay.mats[k].resident_bytes(r) for k, r in res.items()),
                                   experts_mean=float(np.mean([c.experts for c in costs])),
                                   experts_exp=round(float(pu.sum()), 3))
                        row.update(summarize(costs, B))
                        row.update(hbm_bytes_exp=round(hbm_e), sp_bytes_exp=round(sp_e))
                        rows.append(row)
                        print(f"{model} tp={tp} L{layer} pos0={pos0:4d} {routing:7s} B={B} {conf:3s} P={place} "
                              f"C={cap / MiB:7.3f} MiB  FWD {row['fwd_cycles']:9d}  hbm {row['hbm_bytes']:10d}  "
                              f"{row['bound']}", flush=True)
    return rows


def cls_rows(model, cfg):
    rows = []
    g = G.cls_geo(cfg)
    for conf in HBM:
        hw = load_hw(conf)
        for B in BATCHES:
            for cap in CAPS:
                res = G.place_priority({"cls": g}, ["cls"], cap)["cls"]
                c = G.step_cost(hw, G.cls_program(cfg, B, res), B)
                row = dict(piece="cls", tp=1, q_heads="", inter="", model=model, layer=-1, attn="", pos0="", routing="", B=B, hbm=conf, place="",
                           hbm_Bpc=hw.hbm_bytes, C_layer=cap, C_layer_MiB=round(cap / MiB, 4),
                           C_chip_MiB=round(cap / MiB, 2), resident_bytes=g.resident_bytes(res),
                           experts_mean="", experts_exp="")
                row.update(summarize([c], B))
                row.update(hbm_bytes_exp=row["hbm_bytes"], sp_bytes_exp=row["sp_bytes"])
                rows.append(row)
                print(f"{model} cls B={B} {conf:3s} C={cap / MiB:7.3f} MiB  FWD {row['fwd_cycles']:9d}  "
                      f"{row['bound']}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["20b"], choices=list(CFGS))
    ap.add_argument("--caps", type=float, nargs="+", help="per-layer C in MiB (default: the M6 list)")
    ap.add_argument("--no-cls", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m6", "predict-gos.csv"))
    a = ap.parse_args()
    if a.caps:
        CAPS[:] = [int(c * MiB) for c in a.caps]
    rows = []
    for model in a.models:
        cfg = CFGS[model]
        rp = os.path.join(ROOT, "models", "dumps", model, "route_ids.npy")
        route_ids = np.load(rp, allow_pickle=False) if os.path.exists(rp) else None
        if route_ids is None:   # placement order and model routing both need the dump
            print(f"{model}: no {rp}; layer rows skipped (classifier only)", file=sys.stderr)
        else:
            rows += layer_rows(model, cfg, route_ids)
            for n in TP_N:    # gate 8 point (D6): 20B L13 pos 2048, B=1, model routing
                rows += layer_rows(model, cfg, route_ids, tp=n, points=[(13, 2048)], routings=["model"],
                                   batches=[1, 4], caps=TP_CAPS, places=[0])
        if not a.no_cls:
            rows += cls_rows(model, cfg)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
