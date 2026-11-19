#!/usr/bin/env python3
"""Remote-load round-trip time vs D2D link latency (paper §Eval "Simulator fidelity", Fig. rtt-latency).

8-chiplet ring on F2, one run per link latency L (`+d2d_latency`). Chip 1 times 100 remote loads per target
(`d2d_lat.c`: fence; rdcycle; ld; use; rdcycle) and prints
`LAT <kind> <target chip> <hops> n 100 min .. p10 .. med .. p90 .. max .. mean .. cold ..`.
The paper uses `rem-tcm` (peer TCM: no peer cache or DRAM in the path) at 1, 2 and 4 hops (targets 2, 3, 5),
minimum of 100 samples, and fits RTT = a·L + b per hop count.

Inputs:  raw/L<L>/ucielat-L<L>-c<chip>/uartlog   (raw/L83-v1 is a first L = 83 run with older ELFs; not used)
Outputs: results/rtt.csv (every LAT line of every chip), results/fits.md, results/claims.tsv
"""
import csv, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
PAT = re.compile(r"^LAT (\S+) (\S+) (\d+) n (\d+) min (\d+) p10 (\d+) med (\d+) p90 (\d+) max (\d+) mean (\d+) cold (\d+)",
                 re.M)
TARGET = {1: "2", 2: "3", 4: "5"}   # chip 1's targets at 1, 2 and 4 hops


def fit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(D, "raw", "L*"))):
        if not re.fullmatch(r"L\d+", os.path.basename(d)):
            continue
        L = int(os.path.basename(d)[1:])
        for log in sorted(glob.glob(os.path.join(d, "ucielat-*-c*", "uartlog"))):
            chip = int(re.search(r"-c(\d+)/uartlog$", log).group(1))
            for m in PAT.finditer(open(log, errors="replace").read()):
                k = ["kind", "target", "hops", "n", "min", "p10", "med", "p90", "max", "mean", "cold"]
                r = dict(zip(k, m.groups()))
                rows.append(dict(L=L, chip=chip, **{x: (r[x] if x in ("kind", "target") else int(r[x])) for x in k}))
    os.makedirs(os.path.join(D, "results"), exist_ok=True)
    with open(os.path.join(D, "results", "rtt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    get = {(r["L"], r["chip"], r["kind"], r["target"], r["hops"]): r for r in rows}
    Ls = sorted({r["L"] for r in rows})
    fits = {}
    out = ["| series (chip 1, peer TCM, min of 100) | slope | intercept | max residual |", "|---|---|---|---|"]
    for h, t in TARGET.items():
        ys = [get[(L, 1, "rem-tcm", t, h)]["min"] for L in Ls]
        fits[h] = fit(Ls, ys)
        out.append(f"| {h} hop{'s' if h > 1 else ''} (chip {t}) | {fits[h][0]:.4f} | {fits[h][1]:.2f} | {fits[h][2]:.2f} |")
    open(os.path.join(D, "results", "fits.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))

    # Exactness: slope 2h, zero residual. Each extra hop adds 2L + c: c from the 2- and 4-hop intercepts.
    for h, (b, a, res) in fits.items():
        assert abs(b - 2 * h) < 1e-9 and res < 1e-6, f"{h} hops: slope {b}, residual {res}"
    b1 = fits[1][1]
    per_hop = {(fits[h][1] - b1) / (h - 1) for h in (2, 4)}
    assert len(per_hop) == 1, per_hop
    claims = [("eval.rtt.intercept_1hop", f"{b1:.0f}"), ("eval.rtt.per_hop", f"{per_hop.pop():.0f}")]
    with open(os.path.join(D, "results", "claims.tsv"), "w") as f:
        f.write("# eval/rtt/scripts/parse_rtt.py\n")
        for k, v in claims:
            f.write(f"{k}\t{v}\n")
    for k, v in claims:
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
