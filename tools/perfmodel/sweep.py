"""M1 sweep driver: curves, sweep points, sensitivity, plots.

Usage (from the study root):
    .venv/bin/python -I tools/perfmodel/sweep.py [--out results/m1] [--params iris_nominal.yaml ...]

Writes into --out:
    curves.csv          tokens/s vs weights/SRAM, HBM BW, N, mapping, B, ctx, with/without classifier
    d2d.csv             tokens/s vs D2D link scaling at three capacity points
    sensitivity.csv     D1-D5 choices and key assumptions at the knee
    flip.csv            compute-throughput scaling vs the all-fit / spilled regimes
    extrapolate_7b.csv  Llama-2-7B-shaped decode on N chiplets
    params.csv          every HW parameter with unit and source
    sweep_points.md     per-chiplet SRAM sizes for the PLAN.md ratio points, buildable or not
    *.png               plots
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perfmodel import mapping, timing                       # noqa: E402
from perfmodel.hw import HW                                 # noqa: E402
from perfmodel.workload import LLAMA2_7B, Workload          # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = ["stories15M", "stories42M"]
PLAN_RATIOS = [0.5, 0.9, 1.1, 1.5, 2.0, 3.0]
CURVE_RATIOS = [0.25, 0.35, 0.5, 0.7, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
HBM_POINTS = [8, 16, 32]           # B/cycle at 1 GHz: 1 / 2 / 4 memory channels x 8-B FASED AXI port (8 / 16 / 32 GB/s)
FIRESIM_HZ = 3e6
SRAM_CEILINGS = [8e6, 16e6]
# Chiplet counts per model: the ones that split the heads evenly, plus N=4 for
# 15M as a power-of-two comparison point. 15M (6 heads): 3 is the clean split
# (heads, dim=9 groups and hidden all divide; N=2 misaligns wo, N=4 is 1.33x
# imbalanced). 42M (8 heads): 2/4/8; its hidden (43 groups) never splits evenly.
N_SWEEP = {"stories15M": (1, 2, 3, 4, 6), "stories42M": (1, 2, 4, 8)}
N_PRIMARY = {"stories15M": 3, "stories42M": 4}     # multi-chiplet baseline per model
N_PLOT = {"stories15M": (1, 3, 6), "stories42M": (1, 4, 8)}


def weights_total(wl: Workload, include_cls: bool) -> int:
    t = wl.totals(1, 0)
    rms = sum(x.bytes for x in wl.tensor_list if x.kind.startswith("rms"))
    return t["layer_weight_bytes"] + rms + (t["cls_bytes"] if include_cls else 0)


def run(wl, hw, B, ctx, n, cap, **kw):
    kw.setdefault("coll_algo", getattr(hw, "coll_algo", "ring"))
    plan = mapping.build(wl, B, ctx - 1, n, cap, **kw)
    est = timing.estimate(hw, plan, B)
    row = dict(B=B, ctx=ctx, n=n, cap_per_chiplet=cap, mapping=plan.mapping,
               kv_home=plan.kv_home, sram_used=round(plan.sram_used), imbalance=round(plan.imbalance, 3),
               notes=" | ".join(plan.notes))
    for k, r in est.items():
        row[f"{k}_cycles"] = round(r.cycles)
        row[f"{k}_tok_s"] = B * hw.freq_hz / r.cycles
    pr = est["pipelined"]
    row.update({k: (round(v) if "bytes" in k else round(v, 3)) for k, v in pr.util.items()})
    row["firesim_s_per_step"] = est["pipelined"].cycles / FIRESIM_HZ
    for p, v in pr.phases.items():
        row[f"ph_{p}"] = round(v)
    return row


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ sweeps
def curves(hw, wls):
    rows = []
    for m, wl in wls.items():
        for inc in (True, False):
            W = weights_total(wl, inc)
            for n in N_SWEEP[m]:
                for mp in ("tp", "pp"):
                    for B in (1, 4, 16):
                        for ctx in (64, 256):
                            for hbm in HBM_POINTS:
                                for dout in (32, 128):
                                    if dout != 32 and (mp != "tp" or ctx != 256 or not inc):
                                        continue
                                    h = hw.with_(hbm_bytes=hbm, dma_outstanding=dout)
                                    for ratio in CURVE_RATIOS:
                                        cap = W / (n * ratio)
                                        r = run(wl, h, B, ctx, n, cap, mapping=mp, include_cls=inc)
                                        r.update(model=m, include_cls=inc, ratio=ratio, hbm_bytes=hbm,
                                                 dma_outstanding=dout)
                                        rows.append(r)
    return rows


def d2d_sweep(hw, wls):
    rows = []
    for m, wl in wls.items():
        W = weights_total(wl, True)
        for n in [x for x in N_SWEEP[m] if x > 1]:
            for ratio, label in ((0.5, "all-fit"), (1.1, "knee"), (3.0, "spilled")):
                for scale in (0.5, 1, 2, 4, 8):
                    h = hw.with_(d2d_outstanding=hw.d2d_outstanding * scale,
                                 d2d_frames=hw.d2d_frames * max(scale, 1))
                    for lat in (1, 4):
                        h2 = h.with_(d2d_one_way=hw.d2d_one_way * lat, d2d_rtt=hw.d2d_rtt * lat)
                        r = run(wl, h2, 1, 256, n, W / (n * ratio))
                        r.update(model=m, ratio=ratio, point=label, d2d_scale=scale, d2d_lat_scale=lat,
                                 d2d_bw=h2.d2d_bw())
                        rows.append(r)
    return rows


def sensitivity(hw, wls):
    """At the knee (weights/SRAM = 1.1) and a spilled point (2.0), B=1, ctx=256."""
    variants = [
        ("baseline (Megatron, TCM path, uniform spill, links, L2 bypass)", {}, {}),
        ("D1: column-parallel-only TP (bit-exact variant)", {"scheme": "colpar"}, {}),
        ("D2: path A, Saturn reads scratchpad directly", {"resident_path": "direct"}, {}),
        ("D3: spill cls_first", {"policy": "cls_first"}, {}),
        ("D3: spill last_layers_first", {"policy": "last_layers_first"}, {}),
        ("D3: spill small_first", {"policy": "small_first"}, {}),
        ("D5: streams through the L2", {}, {"l2_on_stream_path": 1}),
        ("interconnect: one shared SBUS", {}, {"interconnect": "shared"}),
        ("DMA: 128 outstanding", {}, {"dma_outstanding": 128}),
        ("DMA: 2 engines", {}, {"n_dma": 2}),
        ("staging: 4 x 16 KiB chunks (same TCM)", {}, {"chunk_bytes": 16384, "staging_depth": 4}),
        ("staging: single buffer (no double buffering)", {}, {"staging_depth": 1}),
        ("expf scalar (50 cycles)", {}, {"exp_cycles": 50}),
        ("epilogue not overlapped with MACs", {}, {"epilogue_overlap": 0}),
        ("KV forced to HBM", {"kv_policy": "hbm"}, {}),
        ("HBM 4 channels (32 B/cycle)", {}, {"hbm_bytes": 32}),
        ("HBM latency 2x (100 cycles)", {}, {"hbm_rtt": 100}),
        ("Iris as taped out: Constellation NoC caps copies at 5.3 B/cycle (RTL, results/m2)", {},
         {"dma_bytes": 5.3, "tile_port_bytes": 16}),
        ("Saturn DMA instead of mempress: 16 B/cycle copies (RTL, results/m2)", {}, {"dma_bytes": 16}),
        ("chipyard IrisConfig as-is: 8-B SBUS (WithIrisBusTweaks off)", {},
         {"sbus_bytes": 8, "sp_port_bytes": 8, "dma_bytes": 8}),
    ]
    rows = []
    for m, wl in wls.items():
        W = weights_total(wl, True)
        for n in [x for x in N_SWEEP[m] if x <= 4]:
            for ratio in (0.5, 1.1, 2.0):
                base = None
                for name, bkw, hkw in variants:
                    if n == 1 and name.startswith("D1"):
                        continue
                    h = hw.with_(**hkw) if hkw else hw
                    r = run(wl, h, 1, 256, n, W / (n * ratio), **bkw)
                    base = base or r["pipelined_tok_s"]
                    rows.append(dict(model=m, n=n, ratio=ratio, variant=name,
                                     tok_s=round(r["pipelined_tok_s"], 2),
                                     vs_baseline=round(r["pipelined_tok_s"] / base, 3),
                                     perfect_tok_s=round(r["perfect_tok_s"], 2),
                                     no_overlap_tok_s=round(r["no_overlap_tok_s"], 2),
                                     compute_util=r.get("compute_util"), dma_util=r.get("dma_util"),
                                     notes=r["notes"]))
    return rows


def flip(hw, wls):
    """Scale all compute throughput by f; where does all-fit stop being DMA-bound?"""
    rows = []
    for m, wl in wls.items():
        W = weights_total(wl, True)
        for f in (0.25, 0.5, 1, 2, 4, 8):
            h = hw.with_(vec_int8_macs=hw.vec_int8_macs * f, opu_rows=hw.opu_rows * f,
                         fp32_ops=hw.fp32_ops * f, exp_cycles=hw.exp_cycles / f)
            for n in (1, N_PRIMARY[m]):
                for ratio in (0.5, 3.0):
                    for B in (1, 16):
                        r = run(wl, h, B, 256, n, W / (n * ratio))
                        rows.append(dict(model=m, compute_scale=f, n=n, ratio=ratio, B=B,
                                         tok_s=round(r["pipelined_tok_s"], 2),
                                         compute_util=r.get("compute_util"), dma_util=r.get("dma_util")))
    return rows


def extrapolate(hw):
    wl = Workload.from_config(LLAMA2_7B)
    W = weights_total(wl, True)
    rows = []
    for n in (8, 16, 64, 256):
        for cap in (16e6, 64e6):
            for hbm in (32, 256):
                r = run(wl, hw.with_(hbm_bytes=hbm, dma_outstanding=256), 1, 1024, n, cap)
                rows.append(dict(n=n, cap_per_chiplet=cap, ratio=round(W / (n * cap), 2), hbm_bytes=hbm,
                                 tok_s=round(r["pipelined_tok_s"], 3),
                                 perfect_tok_s=round(r["perfect_tok_s"], 3), notes=r["notes"]))
    return rows


def sweep_points_md(hw, wls):
    lines = ["# M1 sweep points: SRAM capacity per chiplet", "",
             "Capacity per chiplet C = weights / (N x ratio), where ratio is weights : aggregate SRAM "
             "(PLAN.md section 5). `TP max shard` uses the largest chiplet's share under Megatron TP "
             "(uneven splits make it larger than weights/N). Buildable = C <= ceiling; the ceilings are "
             "placeholders until the scratchpad synthesis sweep.", ""]
    for m, wl in wls.items():
        for inc in (True, False):
            W = weights_total(wl, inc)
            lines += [f"## {m}, {'with' if inc else 'without'} classifier (weights {W / 1e6:.2f} MB)", "",
                      "| N | ratio | C per chiplet (MB) | TP max shard / ratio (MB) | <= 8 MB | <= 16 MB |",
                      "|---|---|---|---|---|---|"]
            for n in (1, 2, 3, 4, 5, 6, 8):
                plan = mapping.build(wl, 1, 0, n, 1e18, "tp", include_cls=inc)
                shard = sum(plan.shards.values())
                for ratio in PLAN_RATIOS:
                    c = W / (n * ratio)
                    cs = shard / ratio
                    lines.append(f"| {n} | {ratio} | {c / 1e6:.2f} | {cs / 1e6:.2f} | "
                                 f"{'yes' if cs <= 8e6 else 'no'} | {'yes' if cs <= 16e6 else 'no'} |")
            lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ plots
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # reference categorical slots 1-4, fixed order
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", ":", "-."]


def _style(ax):
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=8)


def plots(out, rows, d2d_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.ticker import NullFormatter
    # 1) tokens/s vs weights/SRAM, one line per HBM point; small multiples model x N
    for B, dout in ((1, 32), (16, 32), (1, 128)):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, facecolor="#fcfcfb")
        for i, m in enumerate(MODELS):
            for j, n in enumerate(N_PLOT[m]):
                ax = axes[i][j]
                _style(ax)
                for k, hbm in enumerate(HBM_POINTS):
                    sel = [r for r in rows if r["model"] == m and r["n"] == n and r["mapping"] == "tp-megatron"
                           and r["B"] == B and r["ctx"] == 256 and r["hbm_bytes"] == hbm and r["include_cls"]
                           and r["dma_outstanding"] == dout]
                    sel.sort(key=lambda r: r["ratio"])
                    ax.plot([r["ratio"] for r in sel], [r["pipelined_tok_s"] for r in sel],
                            color=COLORS[k], linestyle=STYLES[k], marker=MARKERS[k], markersize=4,
                            linewidth=2, label=f"HBM {hbm} B/cyc")
                ax.axvline(1.0, color="#8a8984", linewidth=1, linestyle=":")
                ax.set_xscale("log")
                ax.set_xticks([0.25, 0.5, 1, 2, 4])
                ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.set_ylim(bottom=0)
                ax.set_title(f"{m}, N={n}", fontsize=10, color="#0b0b0b")
                if i == 1:
                    ax.set_xlabel("weights / aggregate SRAM", fontsize=9, color="#52514e")
                if j == 0:
                    ax.set_ylabel("tokens/s (1 GHz)", fontsize=9, color="#52514e")
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"Decode throughput vs SRAM capacity (TP Megatron, B={B}, ctx=256, "
                     f"DMA {dout} outstanding, pipelined estimate)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"tok_vs_capacity_B{B}_dma{dout}.png"), dpi=130)
        plt.close(fig)

    # 2) D2D scaling at three capacity points
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#fcfcfb")
    for i, m in enumerate(MODELS):
        ax = axes[i]
        _style(ax)
        for k, label in enumerate(("all-fit", "knee", "spilled")):
            sel = [r for r in d2d_rows if r["model"] == m and r["n"] == N_PRIMARY[m] and r["point"] == label
                   and r["d2d_lat_scale"] == 1]
            sel.sort(key=lambda r: r["d2d_bw"])
            ax.plot([r["d2d_bw"] for r in sel], [r["pipelined_tok_s"] for r in sel], color=COLORS[k],
                    linestyle=STYLES[k], marker=MARKERS[k], markersize=4, linewidth=2, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("effective D2D bandwidth (B/cycle per link)", fontsize=9, color="#52514e")
        ax.set_ylabel("tokens/s", fontsize=9, color="#52514e")
        ax.set_title(f"{m}, N={N_PRIMARY[m]}, B=1, ctx=256", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tok_vs_d2d.png"), dpi=130)
    plt.close(fig)

    # 3) per-phase stacked bars at three capacity points (horizontal, one chart per model)
    phases = [p for p in timing.PHASES]
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    groups = {"attn": "attn", "qkv": "matmul", "wo": "matmul", "w13": "matmul", "w2": "matmul",
              "cls": "cls", "comm": "comm"}
    cats = ["matmul", "cls", "attn", "comm", "other"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor="#fcfcfb")
    for i, m in enumerate(MODELS):
        ax = axes[i]
        _style(ax)
        labels, stacks = [], []
        for n in (1, N_PRIMARY[m]):
            for ratio in (0.5, 1.1, 3.0):
                r = next(x for x in rows if x["model"] == m and x["n"] == n and x["mapping"] == "tp-megatron"
                         and x["B"] == 1 and x["ctx"] == 256 and x["hbm_bytes"] == HBM_POINTS[0] and x["include_cls"]
                         and x["ratio"] == ratio and x["dma_outstanding"] == 32)
                agg = {c: 0.0 for c in cats}
                for p in phases + ["other"]:
                    agg[groups.get(p, "other")] += r.get(f"ph_{p}", 0)
                labels.append(f"N={n}, w/S={ratio}")
                stacks.append(agg)
        y = list(range(len(labels)))
        left = [0.0] * len(labels)
        for k, c in enumerate(cats):
            vals = [s[c] / 1e3 for s in stacks]
            ax.barh(y, vals, left=left, color=pal[k], edgecolor="#fcfcfb", linewidth=2, height=0.6, label=c)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("K cycles per step (pipelined; stalls charged to the waiting phase)", fontsize=8,
                      color="#52514e")
        ax.set_title(f"{m}, B=1, ctx=256", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phases.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m1"))
    ap.add_argument("--params", nargs="*", default=["iris_nominal.yaml"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    hw = HW.load(*a.params)
    wls = {m: Workload.from_blob(os.path.join(ROOT, "models", "blob", f"{m}.lbm")) for m in MODELS}
    write_csv(os.path.join(a.out, "params.csv"),
              [dict(name=k, value=v, unit=u, source=s) for k, v, u, s in hw.sources()])
    rows = curves(hw, wls)
    write_csv(os.path.join(a.out, "curves.csv"), rows)
    d2d = d2d_sweep(hw, wls)
    write_csv(os.path.join(a.out, "d2d.csv"), d2d)
    write_csv(os.path.join(a.out, "sensitivity.csv"), sensitivity(hw, wls))
    write_csv(os.path.join(a.out, "flip.csv"), flip(hw, wls))
    write_csv(os.path.join(a.out, "extrapolate_7b.csv"), extrapolate(hw))
    with open(os.path.join(a.out, "sweep_points.md"), "w") as f:
        f.write(sweep_points_md(hw, wls) + "\n")
    plots(a.out, rows, d2d)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
