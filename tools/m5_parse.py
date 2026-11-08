#!/usr/bin/env python3
"""Turn one multi-chip llm-bm run (plans/M5.md T4: one uartlog per chip) into one
CSV row, in tools/m4_parse.py's columns plus the TP ones, so M6 can join measured
points to model points.

Usage: m5_parse.py [--freq-hz 1e9] [--skip 1] [--label x] <c1.log>,<c2.log>[,<c3.log>] [...] > points.csv

Each argument is one run: its chips' logs, comma-separated, in chip order.
Columns: m4_parse's (from chip 1, the rank that gathers logits and runs --check),
with these changes and additions:
  model             from (dim, layers): the header's hidden/heads are the shard's
  n                 chips
  measured_cycles   mean over steps of the slowest chip's FWD (FWD includes the
                    top-1 exchange; steps start together after a barrier)
  fwd_c<k>          chip k's mean FWD
  fwd_spread        mean over steps of (max - min) FWD across chips
  coll_<name>_{push,wait,red}  chip 1's cycles per step (ar_att, ar_ffn, top1, gather)
  coll_wait_max     max over chips of their per-step all-reduce + top-1 wait
  comm_util         chip 1's ph_comm / measured_cycles
  xh                PASS if every chip printed the same XH line at every step
  check             chip 1's K1 result
"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m4_parse import parse as parse_m4  # noqa: E402

MODELS = {(64, 2): "tiny", (288, 6): "stories15M", (512, 8): "stories42M"}
COLLS = ("ar_att", "ar_ffn", "top1", "gather")


def chip(path):
    txt = open(path, errors="replace").read()
    fwd = {int(p): int(c) for p, c in re.findall(r"^FWD (\d+) (\d+)", txt, re.M)}
    xh = re.findall(r"^XH \d+ \S+$", txt, re.M)
    coll = {}
    for p, nm, pu, wa, re_ in re.findall(r"^COLL (\d+) (\w+) (\d+) (\d+) (\d+)", txt, re.M):
        coll.setdefault(nm, []).append((int(p), int(pu), int(wa), int(re_)))
    m = re.search(r"llm-bm: dim=(\d+) hidden=\d+ layers=(\d+)", txt)
    t = re.search(r"^tp: rank (\d+) of (\d+)", txt, re.M)
    return dict(txt=txt, fwd=fwd, xh=xh, coll=coll, dim=int(m.group(1)) if m else 0,
                L=int(m.group(2)) if m else 0, rank=int(t.group(1)) if t else 0,
                n=int(t.group(2)) if t else 1)


def run(paths, freq, skip):
    r = parse_m4(paths[0], freq, skip)
    cs = [chip(p) for p in paths]
    n = len(cs)
    if any(c["n"] != n for c in cs) or [c["rank"] for c in cs] != list(range(n)):
        raise SystemExit(f"{paths}: logs are not chips 1..{n} of one {n}-chip run")
    r["model"] = MODELS.get((cs[0]["dim"], cs[0]["L"]), f"dim{cs[0]['dim']}")
    r["n"] = n
    steps = sorted(set.intersection(*(set(c["fwd"]) for c in cs)))
    use = [p for p in steps if p >= skip] or steps
    slow = [max(c["fwd"][p] for c in cs) for p in use]
    cyc = sum(slow) / len(slow)
    r["measured_cycles"] = round(cyc)
    r["measured_tok_s"] = r["B"] * freq / cyc
    for k, c in enumerate(cs):
        r[f"fwd_c{k + 1}"] = round(sum(c["fwd"][p] for p in use) / len(use))
    r["fwd_spread"] = round(sum(max(c["fwd"][p] for c in cs) - min(c["fwd"][p] for c in cs) for p in use) / len(use))
    for nm in COLLS:
        rows = [x for x in cs[0]["coll"].get(nm, []) if x[0] in use]
        for i, col in enumerate(("push", "wait", "red")):
            r[f"coll_{nm}_{col}"] = round(sum(x[i + 1] for x in rows) / len(rows)) if rows else 0
    waits = []
    for c in cs:
        per = [sum(x[2] for nm in ("ar_att", "ar_ffn", "top1") for x in c["coll"].get(nm, []) if x[0] == p) for p in use]
        waits.append(sum(per) / len(per) if per else 0)
    r["coll_wait_max"] = round(max(waits))
    r["comm_util"] = round(r.get("ph_comm", 0) / cyc, 4)
    r["xh"] = "PASS" if cs[0]["xh"] and all(c["xh"] == cs[0]["xh"] for c in cs) else "FAIL"
    r["log"] = ",".join(os.path.basename(p) for p in paths)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq-hz", type=float, default=1e9)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--label")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    rows = [run(g.split(","), a.freq_hz, a.skip) for g in a.runs]
    if a.label:
        for r in rows:
            r["label"] = a.label
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    w = csv.DictWriter(sys.stdout, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
