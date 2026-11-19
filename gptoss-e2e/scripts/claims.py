#!/usr/bin/env python3
"""The paper's GPT-OSS-20B numbers (CLAIMS.md gos.*), from the eight uartlogs of the q8 run (raw/chat1).

Writes results/claims.tsv and results/gos.phases.txt (Table tab:gptoss-phases). Every value is computed from
the logs; nothing is copied from a README:
  gos.tokens            TOTAL line: decode steps
  gos.image_gb          [loadmem] line: bytes of each chip's image (largest chip), GB = 1e9 B
  gos.preload_min       [loadmem] line: load seconds (slowest chip; all chips load in parallel), minutes
  gos.cycles_per_token_m  mean STEP cycles on rank 0 (the critical path), M cycles
  gos.wall_per_token_min  mean STEP cycles / FireSim effective target frequency (rank 0), minutes
  gos.sim_mhz           FireSim "Effective Target Frequency" (rank 0)
  gos.total_cycles_b    FireSim "PASSED after N cycles" (rank 0), B cycles
  gos.wall_hours        FireSim "Wallclock Time Elapsed" (rank 0; excludes the image preload), hours
  gos.phases            PHASE totals / steps; B/cycle = rank 0's packed Q8_0 weight bytes per token / phase cycles

Weight bytes per token (rank 0, TP = 8, B = 1: every token streams exactly 4 experts per layer), Q8_0 = 32 int8
weights + a 4-byte scale per block, so 1.125 B per weight:
  qkv      24 layers x (8 q heads + 1 k + 1 v) x 64 x 2880        wo    24 x 2880 x 512
  gate_up  24 x 4 experts x (2 x 384) x 2880                       down  24 x 4 x 2880 x 384
  cls      25,152 vocabulary rows x 2880                           (rank 0 holds 12 of 90 expert groups of 32)
The Total row's B/cycle also counts the router weights and the KV-cache read (533.1 MB per token in all).
"""
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.dirname(HERE)
RAW = os.path.join(E2E, "raw", "chat1")
OUT = os.path.join(E2E, "results")
REL = os.path.relpath(OUT, os.path.dirname(E2E))


def parse(path):
    d = dict(step=[], phase={})
    for line in open(path, errors="replace"):
        f = line.split()
        if not f:
            continue
        if f[0] == "STEP" and len(f) == 4:
            d["step"].append(int(f[2]))
        elif f[0] == "PHASE" and len(f) == 3:
            d["phase"][f[1]] = int(f[2])
        elif f[0] == "TOTAL":
            d["steps"] = int(f[2])
        elif m := re.search(r"\[loadmem\] binary done: (\d+) B in ([\d.]+) s", line):
            d["img_bytes"], d["load_s"] = int(m.group(1)), float(m.group(2))
        elif m := re.search(r"\*\*\* PASSED \*\*\* after (\d+) cycles", line):
            d["passed"] = int(m.group(1))
        elif m := re.search(r"Wallclock Time Elapsed: ([\d.]+) s", line):
            d["wall_s"] = float(m.group(1))
        elif m := re.search(r"Effective Target Frequency: ([\d.]+) KHz", line):
            d["eff_hz"] = float(m.group(1)) * 1e3
    return d


chips = [parse(os.path.join(RAW, f"model-c{k}.uartlog")) for k in range(1, 9)]
r0 = chips[0]
steps = r0["steps"]
assert steps == len(r0["step"])
tok_cyc = st.mean(r0["step"])

Q8 = 1.125
L, E, H, I0, HD = 24, 4, 2880, 384, 64
wbytes = dict(qkv=L * (8 + 1 + 1) * HD * H * Q8, wo=L * H * 8 * HD * Q8, gate_up=L * E * 2 * I0 * H * Q8,
              down=L * E * H * I0 * Q8, cls=25152 * H * Q8)
# + router (24 x 32 x 2880) and the KV cache read (1 KV head of 64 per chip, K and V fp32; even layers use a
# 128-token sliding window), averaged over the decoded positions
pos = range(76, 76 + steps)
kv = st.mean(sum(2 * (min(p + 1, 128) if l % 2 == 0 else p + 1) * HD * 4 for l in range(L)) for p in pos)
wbytes_total = sum(wbytes.values()) + L * 32 * H * Q8 + kv
per_tok = {k: v / steps for k, v in r0["phase"].items()}

rows = [("Expert gate/up projection", ["gate_up"], "gate_up"), ("Expert down projection", ["down"], "down"),
        ("Classifier + argmax", ["cls"], "cls"), ("Element-wise ops", ["eltwise"], None),
        ("QKV projection", ["qkv"], "qkv"), ("Output projection", ["wo"], "wo"),
        ("All-reduce communication", ["comm"], None), ("Activation quantization", ["quant"], None),
        ("Other (attention, router, norm, RoPE)", ["attn", "router", "rmsnorm", "rope"], None)]
named = {p for _, ps, _ in rows for p in ps}
assert named == set(per_tok), f"phases not in the table: {set(per_tok) - named}"

fmt = "{:<40}{:>9}{:>12}{:>9}"
lines = [fmt.format("Phase", "M cycles", "% of token", "B/cycle")]
for name, ps, wk in rows:
    c = sum(per_tok[p] for p in ps)
    lines.append(fmt.format(name, f"{c / 1e6:.1f}", f"{100 * c / tok_cyc:.1f}",
                            f"{wbytes[wk] / c:.2f}" if wk else "--"))
lines.append(fmt.format("Total", f"{tok_cyc / 1e6:.1f}", "100.0", f"{wbytes_total / tok_cyc:.2f}"))
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "gos.phases.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")

claims = {
    "gos.tokens": f"{steps}",
    "gos.image_gb": f"{max(c['img_bytes'] for c in chips) / 1e9:.1f}",
    "gos.preload_min": f"{max(c['load_s'] for c in chips) / 60:.0f}",
    "gos.cycles_per_token_m": f"{tok_cyc / 1e6:.1f}",
    "gos.wall_per_token_min": f"{tok_cyc / r0['eff_hz'] / 60:.1f}",
    "gos.sim_mhz": f"{r0['eff_hz'] / 1e6:.2f}",
    "gos.total_cycles_b": f"{r0['passed'] / 1e9:.2f}",
    "gos.wall_hours": f"{r0['wall_s'] / 3600:.1f}",
    "gos.phases": os.path.join(REL, "gos.phases.txt"),
}
with open(os.path.join(OUT, "claims.tsv"), "w") as f:
    f.write("# generated by gptoss-e2e/scripts/claims.py from raw/chat1\n")
    for k, v in claims.items():
        f.write(f"{k}\t{v}\n")
print("\n".join(lines))
print(f"bytes per token: {wbytes_total / 1e6:.1f} MB")
for k, v in claims.items():
    print(f"{k}\t{v}")
