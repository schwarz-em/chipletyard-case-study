#!/usr/bin/env python3
"""Parse UCIe latency sweep results: analyze.py <raw dir with L*/ subdirs>  -> prints markdown tables + fits."""
import re, sys, os, glob, statistics

raw = sys.argv[1]
pts = {}
for d in sorted(glob.glob(os.path.join(raw, "L*"))):
    if not re.fullmatch(r"L\d+", os.path.basename(d)): continue
    L = int(os.path.basename(d)[1:])
    p = {"lat": {}, "node": {}, "cyc": {}, "watch": {}}
    for c in range(1, 9):
        f = glob.glob(os.path.join(d, f"*-c{c}", "uartlog"))
        if not f: continue
        t = open(f[0], errors="replace").read()
        n = {}
        for k, rx in [("wall", r"Wallclock Time Elapsed: ([\d.]+) s"), ("cyc", r"Target Cycles Emulated: (\d+)"),
                      ("fmr", r"FMR: ([\d.]+)")]:
            m = re.search(rx, t); n[k] = float(m.group(1)) if m else None
        m = re.search(r"Effective Target Frequency: ([\d.]+) (MHz|KHz)", t)
        n["freq"] = (float(m.group(1)) * (1 if m.group(2) == "MHz" else 1e-3)) if m else None
        n["exit"] = re.search(r'COMMAND_EXIT_CODE="(\d+)"', t)
        n["exit"] = n["exit"].group(1) if n["exit"] else "?"
        n["done"] = re.search(r"LAT done fails (\d+)", t)
        n["done"] = n["done"].group(1) if n["done"] else "missing"
        p["node"][c] = n
        p["cyc"][c] = {m.group(1): int(m.group(2)) for m in re.finditer(r"^CYC (\w+) (\d+)", t, re.M)}
        for m in re.finditer(r"^LAT (\S+) (\S+) (\d+) n (\d+) min (\d+) p10 (\d+) med (\d+) p90 (\d+) max (\d+) mean (\d+) cold (\d+)", t, re.M):
            kind, tgt, hops = m.group(1), m.group(2), int(m.group(3))
            v = dict(zip(["min", "p10", "med", "p90", "max", "mean", "cold"], map(int, m.groups()[4:])))
            p["lat"][(c, kind, tgt, hops)] = v
        p.setdefault("rb", []).extend((c, m.group(1), m.group(2)) for m in re.finditer(r"^RB (\d+) (\w+)", t, re.M))
    w = glob.glob(os.path.join(d, "ucielat-watch-*.txt"))
    if w:
        for line in open(w[0]):
            m = re.match(r"slot(\d) (.+) ([\d.]+)$", line.strip())
            if m: p["watch"][(int(m.group(1)), m.group(2))] = float(m.group(3))
    pts[L] = p

Ls = sorted(pts)

def fit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    return b, a, max(abs(r) for r in res)

def g(L, c, kind, tgt, hops, f="med"):
    v = pts[L]["lat"].get((c, kind, tgt, hops)); return v[f] if v else None

print("## Latency (chip 1 measuring; cycles; min / med / max over 100 samples)\n")
cols = [("rem-tcm", "2", 1), ("rem-dram", "2", 1), ("rem-line", "2", 1), ("rem-st", "2", 1), ("rem-tcm", "8", 1), ("rem-dram", "8", 1),
        ("rem-tcm", "3", 2), ("rem-dram", "3", 2), ("rem-tcm", "5", 4), ("rem-dram", "5", 4)]
print("| L | " + " | ".join(f"{k} c{t} ({h}h)" for k, t, h in cols) + " | chip2→chip1 rem-tcm |")
print("|" + "---|" * (len(cols) + 2))
for L in Ls:
    row = []
    for k, t, h in cols:
        v = pts[L]["lat"].get((1, k, t, h))
        row.append(f"{v['min']} / {v['med']} / {v['max']}" if v else "-")
    v = pts[L]["lat"].get((2, "rem-tcm", "1", 1))
    row.append(f"{v['min']} / {v['med']} / {v['max']}" if v else "-")
    print(f"| {L} | " + " | ".join(row) + " |")

print("\n## Local baselines and timer (chip 1, med; min-max)\n")
print("| L | timer | local-tcm | local-dram (cached, fresh lines) | local-unc (L2-bypass alias) |")
print("|---|---|---|---|---|")
for L in Ls:
    r = []
    for k in ["timer", "local-tcm", "local-dram", "local-unc"]:
        v = pts[L]["lat"].get((1, k, "-", 0)); r.append(f"{v['med']} ({v['min']}-{v['max']})" if v else "-")
    print(f"| {L} | " + " | ".join(r) + " |")

print("\n## Linear fits RTT = slope * L + intercept (median, all L)\n")
print("| series | slope | intercept | max |residual| | points |")
print("|---|---|---|---|---|")
for c, k, t, h in [(1, "rem-tcm", "2", 1), (1, "rem-dram", "2", 1), (1, "rem-line", "2", 1), (1, "rem-st", "2", 1),
                   (1, "rem-tcm", "8", 1), (1, "rem-tcm", "3", 2), (1, "rem-dram", "3", 2), (1, "rem-tcm", "5", 4),
                   (1, "rem-dram", "5", 4), (2, "rem-tcm", "1", 1), (2, "rem-dram", "1", 1)]:
    xs = [L for L in Ls if g(L, c, k, t, h) is not None]; ys = [g(L, c, k, t, h) for L in xs]
    if len(xs) >= 2:
        b, a, r = fit(xs, ys)
        print(f"| chip{c}→chip{t} {k} ({h} hop{'s' if h > 1 else ''}) | {b:.4f} | {a:.1f} | {r:.1f} | {len(xs)} |")
print("\nPer-hop increment (rem-tcm med): (RTT(h) - RTT(1)) / (h - 1) - 2L\n")
for L in Ls:
    r1, r2, r4 = g(L, 1, "rem-tcm", "2", 1), g(L, 1, "rem-tcm", "3", 2), g(L, 1, "rem-tcm", "5", 4)
    if None not in (r1, r2, r4):
        print(f"- L={L}: 2-hop extra {r2 - r1 - 2 * L}, 4-hop extra/hop {(r4 - r1) / 3 - 2 * L:.1f}")

print("\n## Simulation speed\n")
print("Uartlog Emulation Performance Summary (chip 1 / min-max over 8 nodes). Wallclock counts from each node's own start;")
print("nodes start ~1.5 s apart and run in lockstep, so early nodes include waiting for peers (see text).\n")
print("| L | wall s (c1; min-max) | target cycles (c1; min-max) | eff. MHz (c1; min-max) | FMR (c1; min-max) | exit codes | fails |")
print("|---|---|---|---|---|---|---|")
for L in Ls:
    N = pts[L]["node"]
    def s(k, fmt):
        vs = [N[c][k] for c in N if N[c][k] is not None]
        if not vs or N.get(1, {}).get(k) is None: return "-"
        return f"{fmt.format(N[1][k])} ({fmt.format(min(vs))}-{fmt.format(max(vs))})"
    ex = "".join(N[c]["exit"] for c in sorted(N)); fl = ",".join(N[c]["done"] for c in sorted(N))
    print(f"| {L} | {s('wall','{:.1f}')} | {s('cyc','{:.0f}')} | {s('freq','{:.3f}')} | {s('fmr','{:.2f}')} | {ex} | {fl} |")

print("\nPhase-resolved (chip 1 rdcycle markers + run-host wall-clock watcher):\n")
print("| L | cycles before main | start stagger s (first→last node 'Commencing') | last node start → hello: s / cycles | bench (hello→end, chip 1): cycles / s / MHz / FMR* | chip 2 measure phase: cycles / s / MHz |")
print("|---|---|---|---|---|---|")
for L in Ls:
    W, C = pts[L]["watch"], pts[L]["cyc"]
    if not W or not C.get(1):
        print(f"| {L} | {C.get(1, {}).get('main', '-')} | - | - | - | - |"); continue
    st = [W[(s, 'Commencing simulation')] for s in range(8) if (s, 'Commencing simulation') in W]
    stag = max(st) - min(st)
    h = W.get((0, "CYC hello")); e = W.get((0, "CYC end"))
    c1 = C[1]
    n1 = pts[L]['node'][1]; hostmhz = n1['fmr'] * n1['freq']
    pre = f"{h - max(st):.2f} / {c1['hello'] - c1['main']}" if h else "-"
    if h and e:
        bc = c1["end"] - c1["hello"]; bs = e - h
        bench = f"{bc} / {bs:.2f} / {bc / bs / 1e6:.3f} / {hostmhz / (bc / bs / 1e6):.1f}" if bs > 0.05 else f"{bc} / {bs:.3f} / too short"
    else: bench = "-"
    e2 = W.get((1, "CYC end"))
    if e and e2 and C.get(2):
        c2c = C[2]["end"] - C[1]["end"]; c2s = e2 - e
        m2 = f"{c2c} / {c2s:.2f} / {c2c / c2s / 1e6:.3f}" if c2s > 0.05 else f"{c2c} / {c2s:.3f} / too short"
    else: m2 = "-"
    print(f"| {L} | {c1.get('main')} | {stag:.1f} | {pre} | {bench} | {m2} |")
print("\n*FMR* = host clock (uartlog FMR x effective MHz, ~35 MHz) / bench-phase target MHz.")
rb = [x for L in Ls for x in pts[L].get("rb", [])]
print(f"\nRead-back checks: {sum(1 for x in rb if x[2]=='PASS')}/{len(rb)} PASS")
