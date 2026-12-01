#!/usr/bin/env python3
"""UCIe link model vs the full UCIe controller + PHY model in RTL simulation (paper §D2D, §Eval "Simulator fidelity",
Table link-model).

Two-chip Chipyard VCS RTL simulations at 1 GHz / 16 GT/s (see ../README.md for configs and commits).
- One-way latency (eval.link_latency): the UCIe latency monitor (`ucie-lat <tx|rx> <A|D> <cycle>`) on the reference
  config DualUcie1GHzConfig with one request in flight (raw/phy1g-mon.log). Each beat's one-way latency is its rx
  cycle minus its tx cycle; the claim is the mean over A and D beats.
- Rocket rows: `Chip 1: <script>: min .. mean X max ..` from tests/ucie-traffic.c on DualUcie1GHzConfig (RTL,
  raw/traffic-phy1g.log) and DualUcieNoPhyModel1GHzConfig (model, raw/traffic-model1g.log).
- Saturn DMA rows: raw/dma-transcribed.csv (logs not available; see that file).
Error = (model - RTL) / RTL. The error claims are the paper's bounds: the max |error| rounded up to a whole percent,
over non-concurrent rows and over the both-chips rows.
Outputs: results/link-model.csv, results/eval.linkmodel.table.txt, results/claims.tsv
"""
import csv, math, os, re
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
RAW = os.path.join(D, "raw")


def one_way(log):
    ev = []
    for ln in open(log, errors="replace"):
        m = re.search(r"ucie-lat (tx|rx) ([AD])\s+(\d+)", ln)
        if m:
            ev.append((m.group(1), m.group(2), int(m.group(3))))
    ev.sort(key=lambda e: (e[2], e[0] == "rx"))
    pend, lat = {}, []
    for d, ch, t in ev:
        if d == "tx":
            assert ch not in pend, "not isolated"
            pend[ch] = t
        else:
            lat.append(t - pend.pop(ch))
    return lat


def traffic(log):
    means = {}
    for ln in open(log, errors="replace"):
        m = re.match(r"Chip 1: ([a-z ]+): min \d+ mean ([\d.]+) max \d+", ln)
        if m:
            means[m.group(1)] = float(m.group(2))
    return means


def r1(x):
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main():
    lat = one_way(os.path.join(RAW, "phy1g-mon.log"))
    assert all(x == 0 for x in one_way(os.path.join(RAW, "nophy1g-mon.log")))   # no-PHY link: zero one-way latency
    link_latency = sum(lat) / len(lat)

    rtl, mdl = traffic(os.path.join(RAW, "traffic-phy1g.log")), traffic(os.path.join(RAW, "traffic-model1g.log"))
    rows = [("Rocket, one request in flight", None, None, None)]
    for name, key, conc in [("Isolated remote load", "isolated load", 0), ("64-store burst", "store burst", 0),
                            ("64-load burst", "load burst", 0), ("Both chips, store burst", "concurrent store burst", 1),
                            ("Both chips, load burst", "concurrent load burst", 1)]:
        rows.append((name, rtl[key], mdl[key], conc))
    rows.append(("Saturn DMA, 4 KiB copy", None, None, None))
    for r in csv.DictReader(l for l in open(os.path.join(RAW, "dma-transcribed.csv")) if not l.startswith("#")):
        rows.append((r["test"], float(r["rtl"]), float(r["model"]), int(r["test"].startswith("Both"))))

    os.makedirs(os.path.join(D, "results"), exist_ok=True)
    table, errs = [], {0: [], 1: []}
    with open(os.path.join(D, "results", "link-model.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "rtl", "model", "error_pct", "concurrent", "source"])
        for name, a, b, conc in rows:
            if a is None:
                table.append(name)
                continue
            e = (b - a) / a * 100
            errs[conc].append(abs(e))
            src = "transcribed" if "copy" in name else "parsed"
            w.writerow([name, a, b, f"{e:.4f}", conc, src])
            table.append(f"{name} | {r1(a)} | {r1(b)} | {e:+.2f}%")
    open(os.path.join(D, "results", "eval.linkmodel.table.txt"), "w").write("\n".join(table) + "\n")
    print("\n".join(table))
    print(f"one-way latency: {len(lat)} beats, mean {link_latency:.2f}")

    claims = [("eval.link_latency", f"{link_latency:.0f}"),
              ("eval.linkmodel.noncon_max_err", f"{math.ceil(max(errs[0]))}"),
              ("eval.linkmodel.con_max_err", f"{math.ceil(max(errs[1]))}"),
              ("eval.linkmodel.table", "eval/ucie-link-model/results/eval.linkmodel.table.txt")]
    with open(os.path.join(D, "results", "claims.tsv"), "w") as f:
        f.write("# eval/ucie-link-model/scripts/parse_link_model.py\n")
        for k, v in claims:
            f.write(f"{k}\t{v}\n")
    for k, v in claims:
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
