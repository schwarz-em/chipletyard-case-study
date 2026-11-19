#!/usr/bin/env python3
"""Figures for docs/WRITEUP.md from results/phase4.csv (scripts/lba_phase3.py).

  lba_figs.py [--csv results/phase4.csv] [--out results/figs]   (paths relative to moe-balance/)

Writes fig{1..4}-*.{png,pdf}. Palette: dataviz reference categorical slots 1-3 (light mode).
"""
import argparse, collections, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # moe-balance/
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
# Link latency is ordinal: one blue ramp, darker = slower link (dataviz ordinal ramp, steps 250-650).
LAT_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#104281"]


def lat_colors(Ls):
    Ls = sorted(Ls)
    idx = np.linspace(0, len(LAT_RAMP) - 1, len(Ls)).round().astype(int) if len(Ls) > 1 else [1]
    return {L: LAT_RAMP[i] for L, i in zip(Ls, idx)}


def common_Bs(st):
    Ls = {L for L, B in groups(st)}
    return sorted(B for B in {B for L, B in groups(st)} if all((L, B) in groups(st) for L in Ls))


def l_boundaries(ax, G):
    for i in range(1, len(G)):
        if G[i][0] != G[i - 1][0]:
            ax.axvline(i - 0.5, color=GRID, lw=1)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "legend.frameon": False, "lines.linewidth": 2,
})


def load(path):
    st = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        st[(int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]))][r["plan"]] = dict(
            meas=float(r["meas"]), p2=float(r["pred_P2"]), p1a=float(r["pred_P1a"]))
    return st


def groups(st):
    return sorted({k[:2] for k in st}, key=lambda g: (g[0], g[1]))


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1(st, out):
    """Measured step time / P0: mean bars + per-step dots for P1a, P2, best fixed."""
    G = groups(st)
    series = [("Best fixed split", AQUA, lambda m: min(v["meas"] for p, v in m.items() if p.startswith("F-"))),
              ("Analytic-model planner", ORANGE, lambda m: m["P1a"]["meas"]),
              ("RTL-calibrated planner", BLUE, lambda m: m["P2"]["meas"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    w = 0.26
    rng = np.random.default_rng(1)
    for si, (name, col, f) in enumerate(series):
        for gi, g in enumerate(G):
            v = np.array([f(m) / m["P0"]["meas"] for k, m in st.items() if k[:2] == g])
            x = gi + (si - 1) * (w + 0.02)
            ax.scatter(x + rng.uniform(-w / 3, w / 3, len(v)), v, s=10, color=col, alpha=0.45, lw=0, zorder=2)
            ax.plot([x - w / 2, x + w / 2], [v.mean()] * 2, color=col, lw=3, solid_capstyle="round", zorder=3,
                    label=name if gi == 0 else None)
            if si == 2:
                ax.text(x + w / 2 + 0.02, v.mean(), f"{v.mean():.2f}", ha="left", va="center", fontsize=7.5, color=INK)
    ax.axhline(1.0, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(len(G) - 0.5, 1.005, "no balancing", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(G)), [f"L{L}\nB={B}" for L, B in G])
    l_boundaries(ax, G)
    ax.set_ylim(0.55, max(1.08, max(c.get_offsets()[:, 1].max() for c in ax.collections) + 0.02))
    ax.set_ylabel("MoE step time / no balancing")
    ax.set_title("Measured MoE step time (line: mean; dots: each layer and step)", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    save(fig, out, "fig1-step-time")


def fig2a(st, out, Bs=None, shade_label=True, name="fig2a-fixed-splits", title=True):
    """Turning point: fixed row-split offload fraction vs speedup over P0, L83 vs L160, per B.
    Speedup = P0 time / schedule time per (layer, step), geometric mean over the 12."""
    Bs = Bs or common_Bs(st)
    LC = lat_colors({L for L, B in groups(st)})
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    fig, axs = plt.subplots(1, len(Bs), figsize=(6.4 if len(Bs) > 1 else 3.9, 2.9), sharey=True, squeeze=False)
    axs = axs[0]
    fr = [2, 4, 6, 8]
    ally = []
    for ax, B in zip(axs, Bs):
        toks = []
        ax.axhspan(0.0, 1.0, color=GRID, alpha=0.45, lw=0, zorder=0)
        for L, col in sorted(LC.items()):
            ms = [m for k, m in st.items() if k[:2] == (L, B)]
            y = [gm([m["P0"]["meas"] / m[f"F-r1-{f}"]["meas"] for m in ms]) for f in fr]
            tok = gm([m["P0"]["meas"] / m["F-tok"]["meas"] for m in ms])
            ally += y
            ax.plot([f / 15 for f in fr], y, color=col, marker="o", ms=5, label=f"fixed split, L = {L} cycles/hop")
            for f, v in zip(fr, y):
                if f == 8:
                    yl = v + (0.022 if v >= 1 else -0.022) if abs(v - 1) < 0.022 else v   # clear the 1.0 line
                    ax.text(f / 15 + 0.012, yl, f"{v:.2f}\u00d7", color=INK, fontsize=7.5, ha="left",
                            va="center")
            toks.append(f"L{L} {tok:.2f}\u00d7")
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        if shade_label:
            ax.text(0.03, 0.03, "shaded: slower than\nno balancing", color=INK2, fontsize=7.5, ha="left", va="bottom",
                    transform=ax.transAxes)
        ax.set_title(f"B = {B}", loc="left")
        ax.set_xticks([f / 15 for f in fr], [f"{f}/15" for f in fr])
        ax.set_xlim(0.1, 0.62)
        ax.set_xlabel("fraction of each hot expert offloaded")
    axs[0].set_ylabel("speedup over no balancing")
    axs[0].set_ylim(min(0.9, min(ally) - 0.06), max(1.3, max(ally) + 0.04))
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=3 if len(Bs) > 1 else 1)
    if title:
        fig.suptitle("Fixed row splits: on the slower link, offloading more stops paying sooner", x=0.06, y=1.03,
                     ha="left", fontsize=9.5)
    save(fig, out, name)


def fig2b(st, out, plans):
    """What P2 chose: per-expert offloaded fraction (in fifteenths), L83 vs L160, per B."""
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    keys = set(st)
    hist = collections.defaultdict(collections.Counter)
    for r in (r for pf in plans for r in csv.DictReader(open(pf))):
        k = (int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]))
        if r["plan"] != "P2" or k not in keys:
            continue
        items = json.loads(r["items"])
        off = collections.Counter()
        for e, o, w, s0, s1, t0, t1 in items:
            if w != o:
                off[e] += s1 - s0
        for e, o, w, s0, s1, t0, t1 in items:
            if w == o:
                hist[k[:2]][off[e]] += 1
    Bs = common_Bs(st)
    LC = lat_colors({L for L, B in groups(st)})
    fig, axs = plt.subplots(1, len(Bs), figsize=(6.4, 2.9), sharey=True)
    xs = np.arange(0, 12)
    w = 0.84 / len(LC)
    for ax, B in zip(axs, Bs):
        sp = []
        for i, (L, col) in enumerate(sorted(LC.items())):
            h = hist[(L, B)]
            n = sum(h.values())
            y = np.array([100 * h[x] / n for x in xs])
            ax.bar(xs + (i - (len(LC) - 1) / 2) * (w + 0.01), y, w, color=col, alpha=0.85, label=f"L = {L} cycles/hop", zorder=2)
            mean = sum(x * c for x, c in h.items()) / n
            sp.append(f"L{L}: {gm([m['P0']['meas'] / m['P2']['meas'] for k, m in st.items() if k[:2] == (L, B)]):.2f}\u00d7, "
                      f"kept local {100 * h[0] / n:.0f}%, mean {mean:.1f}/15")
        ax.set_title(f"B = {B}", loc="left")
        ax.text(0.98, 0.97, "RTL-calibrated planner, speedup over no balancing\n" + "\n".join(sp), transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color=INK2)
        ax.set_xticks(xs[::2], [f"{x}/15" for x in xs[::2]])
        ax.set_xlabel("fraction of the expert offloaded")
    axs[0].set_ylabel("share of active experts (%)")
    axs[0].set_ylim(0, 80)
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=3)
    fig.suptitle("The RTL-calibrated planner picks a different offload fraction for each expert and step", x=0.06, y=1.03, ha="left",
                 fontsize=9.5)
    save(fig, out, "fig2b-p2-choices")



def fig3(st, out):
    """Prediction vs measurement, every executed plan-step, both frozen models."""
    Ls = sorted({k[0] for k in st})
    fig, axs = plt.subplots(1, len(Ls), figsize=(3.2 * len(Ls), 3.4), sharex=True, sharey=True)
    allv = [v[c] for m in st.values() for v in m.values() for c in ("meas", "p2", "p1a")]
    lim = (0, max(allv) / 1e6 * 1.05)
    for ax, L in zip(axs, Ls):
        meas = np.array([v["meas"] for k, m in st.items() if k[0] == L for v in m.values()]) / 1e6
        errs = {}
        for key, name, col in (("p1a", "analytic model", ORANGE), ("p2", "RTL-calibrated model", BLUE)):
            pred = np.array([v[key] for k, m in st.items() if k[0] == L for v in m.values()]) / 1e6
            errs[key] = np.mean(np.abs(pred / meas - 1))
            ax.scatter(meas, pred, s=9, color=col, alpha=0.55, lw=0, label=name if L == Ls[0] else None)
        ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="prediction = measurement" if L == Ls[0] else None)
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.text(0.03, 0.97, f"mean |error|\nRTL-calibrated {errs['p2']:.0%}\nanalytic {errs['p1a']:.0%}", transform=ax.transAxes,
                fontsize=7.5, color=INK, va="top")
        ax.set_aspect("equal")
        ax.set_title(f"L = {L}", loc="left")
        ax.set_xlabel("measured on F2 (M cycles)")
    axs[0].set_ylabel("predicted (M cycles)")
    fig.legend(loc="lower left", bbox_to_anchor=(0.06, -0.06), ncol=3, markerscale=1.8)
    fig.suptitle("Step time of every executed plan: frozen-model prediction vs measurement", x=0.06, ha="left",
                 fontsize=9.5)
    save(fig, out, "fig3-prediction")


def fig4(st, out):
    """Cost of planning with the analytic model: P1a's plan vs P2's, measured and as P1a's model sees it."""
    G = groups(st)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    w = 0.36
    for si, (name, col, key) in enumerate((("measured on F2", BLUE, "meas"),
                                           ("as the analytic model predicts it", ORANGE, "p1a"))):
        for gi, g in enumerate(G):
            v = 100 * np.mean([m["P1a"][key] / m["P2"][key] - 1 for k, m in st.items() if k[:2] == g])
            x = gi + (si - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=col, alpha=0.85, label=name if gi == 0 else None, zorder=2)
            ax.text(x, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}%".replace("-", "\u2212"), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color=INK2, lw=1)
    l_boundaries(ax, G)
    ax.set_xticks(range(len(G)), [f"L{L}\nB={B}" for L, B in G])
    ax.set_ylabel("slowdown vs RTL-calibrated plan (%)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo * 1.15, hi * 1.12)
    ax.set_title("Analytic-model planner: its plans are slower, and it predicts the opposite", loc="left")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.2))
    save(fig, out, "fig4-planner-gap")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=f"{MB}/results/phase4.csv")
    ap.add_argument("--out", default=f"{MB}/results/figs")
    ap.add_argument("--plans", nargs="*", default=[f"{MB}/plans/v4/plans.csv", f"{MB}/plans/v5/plans.csv"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = load(a.csv)
    for f in (fig1, fig2a, fig3, fig4):
        f(st, a.out)
    fig2b(st, a.out, a.plans)
    fig2a(st, a.out, Bs=[4], shade_label=False, name="fig2a-fixed-splits-B4", title=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
