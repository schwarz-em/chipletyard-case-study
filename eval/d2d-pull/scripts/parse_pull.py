#!/usr/bin/env python3
"""D2D bulk-pull microbenchmarks (bench/d2d_pull.c in sw/llm-bm), every run under raw/<run>/c<chip>.uartlog.

Rates feed the MoE load-balancing cost model and its pull-rate table (moe-balance/), and the d2d-pull notes in
raw/NOTES.md. Copies run on hart 1's mempress copy engine; `min` is the fastest of the repetitions, in cycles.
  LOCAL <src> <dst> <bytes> min .. mean .. Bx100 .. PASS         local copy
  PULL  <src> <dst> <owner chip> <hops> <bytes> min .. mean ..  pull from a peer's <src>: dram (through its L2),
                                                                unc (its L2-bypass alias, straight to HBM), spad
  RTT <idle|load> <peer> hops <h> n .. min .. mean ..           request/grant round trip (store remote, poll local)
  OWNER k <pullers> stream_Bx100 .. wall_Bx100 .. bytes .. window ..
Run names: <kind>-L<+d2d_latency>[-q<FASED transaction queue depth>]; no -q suffix means q8.
Outputs: results/pull.csv, results/rtt.csv, results/owner.csv
"""
import csv, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)


def runinfo(run):
    m = re.match(r"(.+)-L(\d+)(?:-q(\d+))?$", run)
    return dict(run=run, kind=m.group(1), L=int(m.group(2)), q=int(m.group(3) or 8))


def main():
    pull, rtt, own = [], [], []
    for log in sorted(glob.glob(os.path.join(D, "raw", "*", "c*.uartlog"))):
        run = os.path.basename(os.path.dirname(log))
        chip = int(re.search(r"c(\d+)\.uartlog$", log).group(1))
        ri = runinfo(run)
        for ln in open(log, errors="replace"):
            ln = ln.strip()
            m = re.match(r"(LOCAL|PULL) (\w+) (\w+) (?:(\d+) (\d+) )?(\d+) min (\d+) mean (\d+) Bx100 \d+ (\w+)$", ln)
            if m:
                t, src, dst, owner, hops, nb, mn, mean, ok = m.groups()
                pull.append(dict(ri, chip=chip, op=t, src=src, dst=dst, owner=owner or chip, hops=hops or 0,
                                 bytes=nb, min=mn, mean=mean, status=ok, rate_min=f"{int(nb) / int(mn):.3f}"))
                continue
            m = re.match(r"RTT (\w+) (\d+) hops (\d+) n (\d+) min (\d+) mean (\d+)$", ln)
            if m:
                rtt.append(dict(ri, chip=chip, mode=m.group(1), peer=m.group(2), hops=m.group(3), n=m.group(4),
                                min=m.group(5), mean=m.group(6)))
                continue
            m = re.match(r"OWNER k (\d+) stream_Bx100 (\d+) wall_Bx100 (\d+) bytes (\d+) window (\d+)$", ln)
            if m:
                own.append(dict(ri, chip=chip, k=m.group(1), stream=int(m.group(2)) / 100,
                                wall=int(m.group(3)) / 100, bytes=m.group(4), window=m.group(5)))
    os.makedirs(os.path.join(D, "results"), exist_ok=True)
    for name, rows in (("pull", pull), ("rtt", rtt), ("owner", own)):
        with open(os.path.join(D, "results", f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"results/{name}.csv: {len(rows)} rows")
    # The one-hop 1 MiB HBM pull rates that the paper's pull-rate table reports (claimed by moe-balance/).
    for run in ("sizes-L83-q32", "sizes-L160-q32", "sizes-L300-q32"):
        r = [p for p in pull if p["run"] == run and p["chip"] == 1 and p["op"] == "PULL" and p["src"] == "unc"
             and p["hops"] == "1" and p["bytes"] == "1048576"]
        print(f"{run}: 1-hop 1 MiB unc pull {r[0]['rate_min'] if r else '-'} B/cycle")


if __name__ == "__main__":
    main()
