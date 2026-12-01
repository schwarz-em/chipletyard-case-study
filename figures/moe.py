#!/usr/bin/env python3
"""MoE load-balancing figures of the paper (case study 3): moe-load-balance.pdf and moe-planners.pdf, into figures/out/.

    python3 figures/moe.py [--csv moe-balance/results/phase4.csv]

Data: moe-balance/results/phase4.csv (F2, 8 chiplets, q32 HBM, layers 22/4/15 x 4 steps, L = 83/160/300),
regenerated from the UART logs by `make -C moe-balance check`. Speedup = no-balancing step time / schedule step time,
geometric mean over the 12 layer/step points. Predicted = each planner's own frozen model (moe-balance/models/v2, v3).
Ported from the paper repository's figures-scratchpad/make_figs.py (moe_load_balance, moe_planners), unchanged
except paths.
"""
import argparse, collections, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paperstyle as ps  # noqa: E402

OUT = os.path.join(HERE, "out")
LBA = os.path.join(HERE, "..", "moe-balance", "results", "phase4.csv")


def save(fig, name_pdf):
    """PDF and SVG (live text) to figures/out/."""
    os.makedirs(OUT, exist_ok=True)
    ps.save(fig, os.path.join(OUT, name_pdf), svg=False)
    svg = os.path.join(OUT, name_pdf[:-4] + ".svg")
    fig.savefig(svg)
    ps.svg_postscript_fonts(svg)


def moe_load_balance(Bs=(2, 4)):
    """Speedup over no balancing (geometric mean over 12 layer/step points) vs fraction of each hot expert
    offloaded to a ring neighbour, one line per link latency (darker and different marker = slower link);
    one panel per batch size, stacked vertically; each line labelled with its value at the largest fraction."""
    st = collections.defaultdict(dict)
    for r in csv.DictReader(open(LBA)):
        st[(int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]))][r["plan"]] = float(r["meas"])
    fr = [2, 4, 6, 8]
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    fig, axs = plt.subplots(len(Bs), 1, figsize=(ps.COL / 72, 210 / 72), sharex=True, sharey=True)
    Ls = sorted({k[0] for k in st if k[1] == Bs[0]})
    style = {L: s for L, s in zip(Ls, [(ps.LIGHTBLUE, "o"), (ps.SKY, "s"), (ps.BLUE, "^")])}
    lo, hi = 0.66, 1.33
    for ax, B in zip(axs, Bs):
        ps.value_axis(ax, "y")
        ax.spines["bottom"].set_visible(True)
        ax.tick_params(axis="x", length=2)
        ends = []
        for L in Ls:
            ms = [m for k, m in st.items() if k[:2] == (L, B)]
            y = [gm([m["P0"] / m[f"F-r1-{f}"] for m in ms]) for f in fr]
            assert lo < min(y) and max(y) < hi, (B, L, y)
            col, mk = style[L]
            ax.plot([f / 15 for f in fr], y, color=col, marker=mk, ms=3.2, lw=0.8, zorder=3,
                    label=f"{L} cycles")
            ends.append(y[-1])
        # end labels; push apart labels closer than 0.06 so they don't overlap
        order = sorted(range(len(ends)), key=lambda i: ends[i])
        ty = [ends[i] for i in order]
        ty = [1.0 - 0.04 if abs(t - 1.0) < 0.03 else t for t in ty]   # keep labels off the 1.0 reference line
        for k in range(1, len(ty)):
            ty[k] = max(ty[k], ty[k - 1] + 0.06)
        for k, i in enumerate(order):
            ax.text(fr[-1] / 15 + 0.012, ty[k], f"{ends[i]:.2f}\u00d7", va="center", ha="left", fontsize=6.5)
        ax.axhspan(lo, 1.0, color="#F0F0F0", lw=0, zorder=0)
        ax.axhline(1.0, color=ps.REFGREY, lw=0.5, zorder=1)
        ax.set_xlim(0.1, 0.62)
        ax.set_xticks([f / 15 for f in fr], [f"{f}/15" for f in fr])
        ax.text(0.5, 1.0, f"Batch size {B}", transform=ax.transAxes, ha="center", va="top")
    axs[0].set_ylim(lo, hi)
    fig.supylabel("Speedup over no balancing", fontsize=7)
    axs[-1].set_xlabel("Fraction of each hot expert computed by a neighbour")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, [f"Link latency {x}" for x in l], ncol=3, loc="outside upper center", handlelength=1.6,
               columnspacing=1.0, handletextpad=0.4)
    save(fig, f"moe-load-balance.pdf")
    plt.close(fig)

def moe_planners(Bs=(2, 4), width=ps.COL, height=128, name="moe-planners", out=None):
    """Predicted vs measured speedup over no balancing for the analytic and RTL-calibrated planners, per link
    latency, one panel per batch size. Geometric mean over 12 layer/step points.
    Predicted = the planner's own model: pred_X(P0) / pred_X(plan). Measured = meas(P0) / meas(plan)."""
    st = collections.defaultdict(dict)
    for r in csv.DictReader(open(LBA)):
        st[(int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]))][r["plan"]] = r
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    PL = [("P1a", ps.VERM, "Analytic model"), ("P2", ps.BLUE, "RTL-calibrated model")]
    LIGHT = {ps.VERM: "#EFC29E", ps.BLUE: ps.LIGHTBLUE}   # light tints for the predicted bars
    Ls = [83, 160, 300]
    fig, axs = plt.subplots(1, len(Bs), figsize=(width / 72, height / 72), sharey=True)
    w = 0.19
    for ax, B in zip(axs, Bs):
        ps.value_axis(ax, "y")
        ax.axhspan(0.0, 1.0, color="#F0F0F0", lw=0, zorder=0)
        ax.spines["left"].set_bounds(0.9, 1.6)
        ax.axhline(1.0, color=ps.REFGREY, lw=0.5, zorder=1)
        for i, L in enumerate(Ls):
            rows = [m for k, m in st.items() if k[:2] == (L, B)]
            for j, (p, col, _) in enumerate(PL):
                meas = gm([float(m["P0"]["meas"]) / float(m[p]["meas"]) for m in rows])
                pred = gm([float(m["P0"][f"pred_{p}"]) / float(m[p][f"pred_{p}"]) for m in rows])
                x0 = i + (j - 0.5) * 2 * w
                ax.bar(x0 - w / 2, pred - 1, w, bottom=1, facecolor=LIGHT[col], edgecolor=col, lw=0.6, zorder=2)
                ax.bar(x0 + w / 2, meas - 1, w, bottom=1, color=col, lw=0, zorder=3)
        ax.set_xticks(range(len(Ls)), [str(L) for L in Ls])
        ax.set_xlim(-0.55, len(Ls) - 0.45)
        ax.text(0.5, 1.0, f"Batch size {B}", transform=ax.transAxes, ha="center", va="top")
        ax.set_xlabel("Link latency (cycles)")
    axs[0].set_ylim(0.88, 1.7)
    axs[0].set_ylabel("Speedup over no balancing")
    handles = []
    for p, col, label in PL:
        handles += [Patch(facecolor=LIGHT[col], edgecolor=col, lw=0.6, label=f"{label}, predicted"),
                    Patch(color=col, label=f"{label}, measured")]
    fig.legend(handles=handles, ncol=2 if width < 300 else 4, loc="outside lower center", handlelength=1.0,
               handleheight=0.8, columnspacing=1.0, handletextpad=0.4)
    if out:
        fig.savefig(out)
    else:
        save(fig, f"{name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=LBA)
    LBA = ap.parse_args().csv
    ps.setup()
    moe_load_balance()
    moe_planners()
    print("wrote", [f for f in sorted(os.listdir(OUT)) if f.startswith("moe-") and f.endswith(".pdf")])
