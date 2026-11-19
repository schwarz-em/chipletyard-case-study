#!/usr/bin/env python3
"""FireSim simulation speed (paper §Eval "Simulator performance", Fig. sim-speed, Table sim-scaling).

Every run prints `CYC mid <cycle>` after a 5 M-cycle warm-up and `CYC end <cycle> ...` after a 40 M-cycle compute
spin (src/sim_speed.c). A watcher on the run host stamped the wall time at which each line appeared in each
slot's uartlog (raw/*/<run>/*watch*.txt, 20 ms poll). Bench MHz = (end - mid) cycles / (t_end - t_mid) s / 1e6,
on node 0 (slot 0). This excludes start-up and the staggered node launch that FireSim's own summary includes.

Inputs:  raw/1chip/<date>-iris-speed1-L<L>/   (1 chiplet, f2.12xlarge, ports in loopback)
         raw/nchip/<date>-iris-speedn-N<N>-L<L>/ (N chiplets on one f2.48xlarge)
Outputs: results/speed.csv (every run), results/claims.tsv
"""
import csv, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)


def run(rundir):
    w = glob.glob(os.path.join(rundir, "*watch*.txt"))[0]
    st = {}
    for ln in open(w):
        m = re.match(r"slot(\d+) (CYC \w+) ([\d.]+)$", ln.strip())
        if m:
            st[(int(m.group(1)), m.group(2))] = float(m.group(3))
    # node 0's uartlog: <rundir>/<name>/uartlog (1 chip) or <rundir>/<name>-c1/uartlog (N chips)
    logs = sorted(glob.glob(os.path.join(rundir, "*", "uartlog")))
    log = [l for l in logs if re.search(r"-c1/uartlog$", l)] or logs
    t = open(log[0], errors="replace").read()
    mid = int(re.search(r"^CYC mid (\d+)", t, re.M).group(1))
    end = int(re.search(r"^CYC end (\d+)", t, re.M).group(1))
    wall = st[(0, "CYC end")] - st[(0, "CYC mid")]
    rates = []
    for s in sorted({k[0] for k in st}):
        if (s, "CYC mid") in st and (s, "CYC end") in st:
            rates.append((end - mid) / (st[(s, "CYC end")] - st[(s, "CYC mid")]) / 1e6)
    return dict(cycles=end - mid, wall_s=wall, mhz=(end - mid) / wall / 1e6,
                mhz_all_min=min(rates), mhz_all_max=max(rates))


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(D, "raw", "1chip", "*-iris-speed1-L*"))):
        L = int(re.search(r"-L(\d+)$", d).group(1))
        rows.append(dict(set="1chip", date=os.path.basename(d)[:10], N=1, L=L, run=os.path.basename(d), **run(d)))
    for d in sorted(glob.glob(os.path.join(D, "raw", "nchip", "*-iris-speedn-N*-L*"))):
        m = re.search(r"-N(\d+)-L(\d+)$", d)
        rows.append(dict(set="nchip", date=os.path.basename(d)[:10], N=int(m.group(1)), L=int(m.group(2)),
                         run=os.path.basename(d), **run(d)))
    os.makedirs(os.path.join(D, "results"), exist_ok=True)
    with open(os.path.join(D, "results", "speed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["set"], r["N"], r["L"], r["date"])):
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # Fig. sim-speed and its two claims use the complete 2026-11-17 single-chip sweep (one run per L).
    # The 2026-11-16 session re-measured L = 83 and 3072 (0.829 / 8.753 MHz), within 1.2% / 0.6%.
    sweep = {r["L"]: r["mhz"] for r in rows if r["set"] == "1chip" and r["date"] == "2026-11-17"}
    nchip = {r["N"]: r["mhz"] for r in rows if r["set"] == "nchip" and r["L"] == 83}
    two_sig = lambda x: f"{float(f'{x:.2g}'):g}"
    claims = [
        ("eval.speed.1chip_L83_khz", f"{round(sweep[83] * 1000, -1):.0f}"),          # 0.839 MHz -> 840 kHz
        ("eval.speed.1chip_max_mhz", two_sig(max(sweep.values()))),                  # 8.698 MHz at L = 3072
        ("eval.speed.nchip", " / ".join(f"{nchip[n]:.2f}" for n in (1, 2, 4, 8))),
    ]
    with open(os.path.join(D, "results", "claims.tsv"), "w") as f:
        f.write("# eval/sim-speed/scripts/parse_speed.py\n")
        for k, v in claims:
            f.write(f"{k}\t{v}\n")
    for k, v in claims:
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
