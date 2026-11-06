"""Hypothesis plots from the M1 model (what is worth simulating).

Usage (from the study root):
    .venv/bin/python -I tools/perfmodel/explore.py [--out results/m1-explore]

  exchange_rate.png   tok/s over (SRAM per chiplet, HBM B/cycle), N=1, B=1: iso-throughput contours
  vs_n.png            tok/s vs SRAM per chiplet, one line per N (aggregate-capacity effect)
  bottleneck.png      compute vs DMA-engine utilisation vs weights/SRAM, 1 vs 2 DMA engines
  batch.png           tok/s vs B at all-fit and spilled, HBM 8 vs 32 B/cycle
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perfmodel import mapping, timing                     # noqa: E402
from perfmodel.hw import HW                               # noqa: E402
from perfmodel.sweep import COLORS, MARKERS, ROOT, STYLES, _style, weights_total   # noqa: E402
from perfmodel.workload import Workload                   # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter   # noqa: E402

MODELS = ["stories15M", "stories42M"]
CTX = 256


def tok_s(wl, hw, B, n, cap, **kw):
    plan = mapping.build(wl, B, CTX - 1, n, cap, **kw)
    r = timing.pipelined(hw, plan, B)
    return B * hw.freq_hz / r.cycles, r


def exchange_rate(plt, out, hw, wls):
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fcfcfb")
    h0 = hw.with_(dma_outstanding=128)       # so the HBM port, not Little's law, is the limit
    hbm = [4, 6, 8, 12, 16, 24, 32, 48, 64]
    for ax, m in zip(axes, MODELS):
        wl = wls[m]
        W = weights_total(wl, True)
        caps = np.geomspace(W / 4, W * 1.6, 22)
        Z = np.array([[tok_s(wl, h0.with_(hbm_bytes=b), 1, 1, c)[0] for c in caps] for b in hbm])
        pc = ax.pcolormesh(caps / 1e6, hbm, Z, cmap="Blues", shading="nearest")
        cs = ax.contour(caps / 1e6, hbm, Z, levels=8, colors="#0b0b0b", linewidths=0.7)
        ax.clabel(cs, fmt="%d", fontsize=7)
        ax.axvline(W / 1e6, color="#eb6834", linestyle="--", linewidth=1.5)
        ax.text(W / 1e6, hbm[-1], " weights", color="#52514e", fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log", base=2)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(hbm)
        ax.set_yticklabels([str(b) for b in hbm])
        ax.set_xlabel("SRAM per chiplet (MB)", fontsize=9, color="#52514e")
        ax.set_ylabel("HBM B/cycle (= GB/s at 1 GHz)", fontsize=9, color="#52514e")
        ax.set_title(f"{m}, N=1, B=1, ctx={CTX}: tokens/s", fontsize=10)
        fig.colorbar(pc, ax=ax, shrink=0.85)
    fig.suptitle("SRAM vs HBM exchange rate (DMA 128 outstanding; contours = iso-throughput)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "exchange_rate.png"), dpi=130)
    plt.close(fig)


def vs_n(plt, out, hw, wls):
    import numpy as np
    ns = {"stories15M": (1, 2, 3, 6), "stories42M": (1, 2, 4, 8)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor="#fcfcfb", sharex="col")
    for col, m in enumerate(MODELS):
        wl = wls[m]
        W = weights_total(wl, True)
        caps = np.geomspace(0.5e6, 32e6, 25)
        for row, hb in enumerate((8, 32)):
            ax = axes[row][col]
            _style(ax)
            h = hw.with_(hbm_bytes=hb, dma_outstanding=128)
            for k, n in enumerate(ns[m]):
                y = [tok_s(wl, h, 1, n, c)[0] for c in caps]
                ax.plot(caps / 1e6, y, color=COLORS[k], linestyle=STYLES[k], marker=MARKERS[k], markersize=3,
                        linewidth=2, label=f"N={n}")
                ax.axvline(W / n / 1e6, color=COLORS[k], linewidth=0.8, linestyle=":")
            ax.axvspan(16, 32, color="#e4e3df", alpha=0.6, zorder=0)
            ax.set_xscale("log")
            ax.set_ylim(bottom=0)
            ax.set_title(f"{m}, B=1, HBM {hb} B/cycle", fontsize=10)
            if row == 1:
                ax.set_xlabel("SRAM per chiplet (MB); dotted = weights/N; shaded > 16 MB ceiling",
                              fontsize=8, color="#52514e")
            if col == 0:
                ax.set_ylabel("tokens/s", fontsize=9, color="#52514e")
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Throughput vs per-chiplet SRAM for different chiplet counts (TP Megatron, DMA 128 outst.)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "vs_n.png"), dpi=130)
    plt.close(fig)


def bottleneck(plt, out, hw, wls):
    ratios = [0.5, 0.7, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="#fcfcfb")
    m = "stories15M"
    wl = wls[m]
    W = weights_total(wl, True)
    for ax, hb in zip(axes, (8, 32)):
        _style(ax)
        k = 0
        for nd in (1, 2):
            h = hw.with_(hbm_bytes=hb, dma_outstanding=128, n_dma=nd)
            res = [tok_s(wl, h, 1, 1, W / r) for r in ratios]
            ax.plot(ratios, [t for t, _ in res], color=COLORS[k], linestyle=STYLES[k], marker=MARKERS[k],
                    markersize=4, linewidth=2, label=f"tok/s, {nd} DMA engine{'s' if nd > 1 else ''}")
            k += 1
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4])
        ax.set_xticklabels(["0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("weights / SRAM", fontsize=9, color="#52514e")
        ax.set_ylabel("tokens/s", fontsize=9, color="#52514e")
        ax.set_title(f"{m}, N=1, B=1, HBM {hb} B/cycle", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dma_engines.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor="#fcfcfb", sharey=True)
    for ax, hb in zip(axes, (8, 32)):
        _style(ax)
        h = hw.with_(hbm_bytes=hb, dma_outstanding=128)
        res = [tok_s(wl, h, 1, 1, W / r)[1] for r in ratios]
        for k, key in enumerate(("compute_util", "dma_util")):
            ax.plot(ratios, [r.util[key] for r in res], color=COLORS[k + 2], linestyle=STYLES[k],
                    marker=MARKERS[k], markersize=4, linewidth=2, label=key.replace("_util", " busy"))
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4])
        ax.set_xticklabels(["0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("weights / SRAM", fontsize=9, color="#52514e")
        ax.set_title(f"{m}, N=1, B=1, HBM {hb} B/cycle, 1 DMA engine", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("fraction of step busy", fontsize=9, color="#52514e")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "bottleneck.png"), dpi=130)
    plt.close(fig)


def batch(plt, out, hw, wls):
    Bs = [1, 2, 4, 8, 16]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="#fcfcfb")
    for ax, m in zip(axes, MODELS):
        _style(ax)
        wl = wls[m]
        W = weights_total(wl, True)
        k = 0
        for ratio, lab in ((0.5, "all-fit"), (3.0, "spilled")):
            for hb in (8, 32):
                h = hw.with_(hbm_bytes=hb, dma_outstanding=128)
                y = [tok_s(wl, h, B, 1, W / ratio)[0] for B in Bs]
                ax.plot(Bs, y, color=COLORS[k], linestyle=STYLES[k], marker=MARKERS[k], markersize=4,
                        linewidth=2, label=f"{lab}, HBM {hb}")
                k += 1
        ax.set_xscale("log", base=2)
        ax.set_xticks(Bs)
        ax.set_xticklabels([str(b) for b in Bs])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("batch B", fontsize=9, color="#52514e")
        ax.set_ylabel("tokens/s (all sequences)", fontsize=9, color="#52514e")
        ax.set_title(f"{m}, N=1, ctx={CTX}", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "batch.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "m1-explore"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hw = HW.load()
    wls = {m: Workload.from_blob(os.path.join(ROOT, "models", "blob", f"{m}.lbm")) for m in MODELS}
    exchange_rate(plt, a.out, hw, wls)
    vs_n(plt, a.out, hw, wls)
    bottleneck(plt, a.out, hw, wls)
    batch(plt, a.out, hw, wls)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
