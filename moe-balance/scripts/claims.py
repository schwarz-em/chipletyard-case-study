#!/usr/bin/env python3
"""Every moe.* row of CLAIMS.md, regenerated from committed data; writes results/claims.tsv.

    python3 scripts/claims.py            (from moe-balance/; `make check` runs it after lba_phase3.py)

Inputs (all committed):
  results/phase4.csv                     regenerated from raw/phase4run-L*/ by scripts/lba_phase3.py
  raw/phase4run-L{83,160,300}/c*.uartlog per-chip `MB ... done` cycles (no-balancing straggler)
  routing-skew/20b/route_ids.npy         GPT-OSS-20B routing on 8 Wikitext-103 passages
  raw/phase0-expert/c1.uartlog           expert kernel at the real shape (weight consumption rate)
  ../eval/d2d-pull/raw/sizes-L*-q32/     copy-engine pull rates by latency, hops and size
  plans/v4, plans/v5                     the executed plans (chunk size)
Each value is printed at the paper's precision; the comment beside it says how it is defined.
"""
import collections, csv, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MB = os.path.dirname(HERE)
ROOT = os.path.dirname(MB)
sys.path.insert(0, HERE)
import lba  # noqa: E402
import lba_phase3  # noqa: E402

gm = lambda v: float(np.exp(np.mean(np.log(v))))
out = []


def emit(key, val, note):
    out.append((key, val, note))


# ---- routing skew: share of tokens whose top-4 includes layer 22's hottest expert
ids = np.load(os.path.join(MB, "routing-skew", "20b", "route_ids.npy"))
l22 = ids[22].reshape(-1, ids.shape[-1])
share = max((l22 == e).any(1).mean() for e in range(lba.E))
emit("moe.hot_share_l22", f"{100 * share:.1f}",
     f"layer 22, hottest expert (11), {l22.shape[0]} tokens; percent at 0.1")

# ---- phase4.csv: speedups, planner predictions, points
st = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(MB, "results", "phase4.csv"))):
    st[(int(r["L"]), int(r["B"]), int(r["layer"]), int(r["step"]))][r["plan"]] = r
pts = {k[:2]: 0 for k in st}
for k in st:
    pts[k[:2]] += 1
assert len(set(pts.values())) == 1, pts
emit("moe.points", str(next(iter(pts.values()))), "(layer, step) points per (L, B): layers 22/4/15 x 4 steps")


def speedups(L, B, p):
    rows = [m for k, m in st.items() if k[:2] == (L, B)]
    meas = gm([float(m["P0"]["meas"]) / float(m[p]["meas"]) for m in rows])
    pred = gm([float(m["P0"][f"pred_{p}"]) / float(m[p][f"pred_{p}"]) for m in rows])
    return pred, meas


errs = []
for L in (83, 160, 300):
    for B in (2, 4):
        pred, meas = speedups(L, B, "P2")
        errs.append(abs(pred / meas - 1))
emit("moe.p2_max_err", str(math.ceil(100 * max(errs))),
     f"max |predicted/measured - 1| of the RTL-calibrated planner's geomean speedup over L 83/160/300 x B 2/4 "
     f"= {100 * max(errs):.2f}%, as the integer bound 'within N%'")
pred, meas = speedups(300, 2, "P1a")
emit("moe.p1a_pred_L300_B2", f"{pred:.2f}", "analytic planner, own model, geomean of P0/plan over 12 points")
emit("moe.p1a_meas_L300_B2", f"{meas:.2f}", f"measured, same points ({meas:.4f})")

# ---- straggler without balancing: max/mean of the per-chip `done` cycles of P0, per (layer, step)
rat = collections.defaultdict(list)
for L in (83, 160, 300):
    _, done, _, _ = lba_phase3.parse_run(os.path.join(MB, "raw", f"phase4run-L{L}"))
    for (l, B, s, p), per in done.items():
        if p == "P0" and B in (2, 4) and len(per) == 8:
            v = np.array(list(per.values()), float)
            rat[(L, B)].append(v.max() / v.mean())
mean_b2 = np.mean(rat[(83, 2)])
emit("moe.straggler_max", f"{mean_b2:.1f}",
     f"slowest/mean chip finish time with no balancing, mean over the 12 points at L83 B2 = {mean_b2:.3f} "
     f"(B4: {np.mean(rat[(83, 4)]):.3f}); the largest single point is {max(max(v) for v in rat.values()):.2f}")

# ---- chunk size of the executed plans
chunks = set(lba.CHUNKS)
assert chunks == {32768}, chunks
emit("moe.chunk_kib", "32", "lba.CHUNKS (pull-table key); the stream chunk is 34,560 B = 32 rows x 30 groups x 36 B")

# ---- copy-engine pull rate at 1 hop: PULL unc spad <src> <hops> <bytes> min <cycles>, sizes-L<L>-q32
rates = {}
for L in (83, 160, 300):
    path = os.path.join(ROOT, "eval", "d2d-pull", "raw", f"sizes-L{L}-q32", "c1.uartlog")
    for line in open(path, errors="ignore"):
        m = re.match(r"PULL unc spad (\d+) (\d+) (\d+) min (\d+)", line)
        if m:
            _, h, n, c = map(int, m.groups())
            rates[(L, h, n)] = n / c
big = [rates[(L, 1, 1 << 20)] for L in (83, 160, 300)]
small = [rates[(L, 1, 32768)] for L in (83, 160, 300)]
emit("moe.pull_rate", " / ".join(f"{x:.1f}" for x in big),
     "1 MiB pulls from the neighbour's HBM (q32), 1 hop; at the 32 KiB chunk the planners use: "
     + " / ".join(f"{x:.2f}" for x in small))

# ---- expert kernel weight consumption: STREAM, k = 1, full expert (fI = 2880)
for line in open(os.path.join(MB, "raw", "phase0-expert", "c1.uartlog"), errors="ignore"):
    m = re.match(r"EXP STREAM k 1 fI 2880 bytes (\d+) cycles (\d+)", line)
    if m:
        n, c = map(int, m.groups())
emit("moe.expert_bpc", f"{n / c:.2f}", f"{n} weight bytes in {c} cycles, staged expert at k = 1")

# ---- figures (regenerated by figures/moe.py)
emit("moe.fig_load_balance", "figures/out/moe-load-balance.pdf", "figures/moe.py")
emit("moe.fig_planners", "figures/out/moe-planners.pdf", "figures/moe.py")

os.makedirs(os.path.join(MB, "results"), exist_ok=True)
with open(os.path.join(MB, "results", "claims.tsv"), "w") as f:
    f.write("# moe-balance claims (scripts/claims.py); comments give the definitions\n")
    for k, v, note in out:
        f.write(f"# {k}: {note}\n{k}\t{v}\n")
for k, v, note in out:
    print(f"{k:<22} {v:<22} {note}")
