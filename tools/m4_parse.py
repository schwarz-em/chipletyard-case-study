#!/usr/bin/env python3
"""Turn llm-bm M4 run logs (Spike output, simv log or FireSim uartlog) into CSV
rows with tools/perfmodel/sweep.py curves.csv column names, so M6 can join
measured points to model points (plans/M4.md S6).

Usage: m4_parse.py [--freq-hz 1e9] [--skip 1] [--label x] <log> [<log> ...] > points.csv

Per log, one row. Steps: the mean over FWD lines (forward() only; STEP lines in
logs without them) after the first --skip (the
first step runs with cold caches and the copy engine starting). Columns:
  model, B, ctx (steps decoded), n (1), cap_per_chiplet (-C after clamping),
  ratio (weights / cap), mapping, kv_home, sram_used, sp_bytes, hbm_bytes (per
  step, from DMA), measured_cycles, measured_tok_s (B * freq / cycles),
  dma_util (copy-engine busy / step cycles), wait_util (hart-0 wait / step),
  ph_<phase> (cycles per step), wait_<phase> (cycles per step, whole run),
  step_cycles (mean STEP, including sampling and --check work),
  steps_used, total_cycles, check (PASS/FAIL if a K1 check is in the log), log.
PHASE and WAIT totals cover every step (including skipped ones), so their
per-step values are total / steps.
On the F2 AGFIs each HTIF printf costs ~0.5M-341M target cycles (FESVR step
size), so step_cycles and total_cycles (STEP/TOTAL bracket printfs) are not
meaningful there. measured_cycles (FWD), PHASE, WAIT and DMA have no prints
inside. While hart 0 prints between steps, hart 1 fills both TCM slots, so each
step's first two chunks are staged early, on every platform.
"""
import argparse
import csv
import os
import re
import sys

MODELS = {(64, 192, 2): "tiny", (288, 768, 6): "stories15M", (512, 1376, 8): "stories42M"}


def parse(path, freq, skip):
    txt = open(path, errors="replace").read()
    r = {}
    m = re.search(r"llm-bm: dim=(\d+) hidden=(\d+) layers=(\d+) .* B=(\d+) steps=(\d+) stride=(\d+)", txt)
    if not m:
        raise SystemExit(f"{path}: no llm-bm header")
    dim, hid, L, B, steps, _ = map(int, m.groups())
    r["model"] = MODELS.get((dim, hid, L), f"dim{dim}")
    r["B"], r["n"] = B, 1
    pl = re.search(r"^PLACE (.*)$", txt, re.M)
    place = dict(kv.split("=") for kv in pl.group(1).split()) if pl else {}
    step = [int(c) for _, c in re.findall(r"^STEP (\d+) (\d+)", txt, re.M)]
    fwd = [int(c) for _, c in re.findall(r"^FWD (\d+) (\d+)", txt, re.M)]
    step_all = step
    if fwd:                         # forward() only; STEP also counts --check work
        step = fwd
    dma = [tuple(map(int, x)) for x in re.findall(r"^DMA (\d+) (\d+) (\d+)", txt, re.M)]
    ph = {k: int(v) for k, v in re.findall(r"^PHASE (\w+) (\d+)", txt, re.M)}
    wt = {k: int(v) for k, v in re.findall(r"^WAIT (\w+) (\d+)", txt, re.M)}
    tot = re.search(r"^TOTAL (\d+) (\d+) (\d+)", txt, re.M)
    if not step or not tot:
        raise SystemExit(f"{path}: incomplete run (no STEP/TOTAL)")
    n_steps = len(step)
    use = step[skip:] if len(step) > skip else step
    dus = dma[skip:] if len(dma) > skip else dma
    cyc = sum(use) / len(use)
    r["ctx"] = n_steps
    r["cap_per_chiplet"] = int(place["C"]) if place else ""
    W = int(place["weights"]) if place else 0
    r["ratio"] = round(W / int(place["C"]), 4) if place and int(place["C"]) else ("inf" if place else "")
    r["mapping"] = "staged" if dma else ("packed-direct" if place else "m3")
    r["kv_home"] = place.get("kv", "dram")
    r["sram_used"] = place.get("spad_used", 0)
    r["sp_bytes"] = round(sum(d[1] for d in dus) / len(dus)) if dus else 0
    r["hbm_bytes"] = round(sum(d[2] for d in dus) / len(dus)) if dus else 0
    r["measured_cycles"] = round(cyc)
    r["measured_tok_s"] = B * freq / cyc
    r["dma_util"] = round(sum(d[0] for d in dus) / len(dus) / cyc, 4) if dus else 0
    r["wait_util"] = round(sum(wt.values()) / n_steps / cyc, 4) if wt else 0
    for k, v in ph.items():
        r[f"ph_{k}"] = round(v / n_steps)
    for k, v in wt.items():
        r[f"wait_{k}"] = round(v / n_steps)
    r["step_cycles"] = round(sum(step_all[skip:] or step_all) / len(step_all[skip:] or step_all))
    r["steps_used"] = len(use)
    r["total_cycles"] = int(tot.group(1))
    chk = re.findall(r"^check: (PASS|FAIL)", txt, re.M)
    r["check"] = chk[-1] if chk else ""
    r["log"] = os.path.basename(path)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq-hz", type=float, default=1e9)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--label")
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    rows = [parse(p, a.freq_hz, a.skip) for p in a.logs]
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
