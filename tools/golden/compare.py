#!/usr/bin/env python3
"""Bit-exact comparison of llm-bm output against golden runs.

Usage: compare.py [--steps N] <llm-bm stdout> <golden dir for seq 0> [<golden dir for seq 1> ...]

--steps N compares only the first N steps of each sequence: for short runs
(FireSim, RTL) against the 256-step goldens. Greedy decoding makes the first N
steps of a longer run identical to an N-step run, and llm-bm must produce at
least N steps.

Golden dirs hold rec.txt from tools/golden/run_golden.sh:
    REC <pos> <next> <top1> <top1 %a> <margin %a> <fnv1a64 hex>
llm-bm prints, per sequence b:
    RECB <b> <pos> <next> <top1> <top1 bits> <margin bits> <fnv1a64 hex>
Every field must match exactly, for every step, and the step counts must be
equal (both stop on BOS the same way). Exit status 0 iff all sequences match.
"""
import struct
import sys


def f32_bits_from_hex(s):
    # %a printed a float promoted to double; converting back is exact.
    return struct.unpack("<I", struct.pack("<f", float.fromhex(s)))[0]


def load_golden(d):
    rows = []
    for line in open(f"{d}/rec.txt"):
        f = line.split()
        rows.append((int(f[1]), int(f[2]), int(f[3]), f32_bits_from_hex(f[4]),
                     f32_bits_from_hex(f[5]), int(f[6], 16)))
    return rows


def load_llm(path):
    seqs = {}
    for line in open(path, errors="replace"):
        if not line.startswith("RECB "):
            continue
        f = line.split()
        seqs.setdefault(int(f[1]), []).append(
            (int(f[2]), int(f[3]), int(f[4]), int(f[5], 16), int(f[6], 16), int(f[7], 16)))
    return seqs


FIELDS = ("pos", "next", "top1", "top1_bits", "margin_bits", "hash")


def main():
    args = sys.argv[1:]
    steps = None
    if args[:1] == ["--steps"]:
        steps, args = int(args[1]), args[2:]
    out, gdirs = args[0], args[1:]
    seqs = load_llm(out)
    ok = True
    for b, gd in enumerate(gdirs):
        g, m = load_golden(gd), seqs.get(b, [])
        if steps is not None:
            if len(m) < steps and len(m) < len(g):
                print(f"seq {b} vs {gd}: TOO SHORT llm={len(m)} < --steps {steps}")
                ok = False
                continue
            g, m = g[:steps], m[:steps]
        bad = next((i for i, (x, y) in enumerate(zip(g, m)) if x != y), None)
        if bad is None and len(g) == len(m):
            print(f"seq {b} vs {gd}: MATCH ({len(g)} steps, bit-exact)")
            continue
        ok = False
        if bad is None:
            print(f"seq {b} vs {gd}: LENGTH MISMATCH golden={len(g)} llm={len(m)} (prefix matches)")
        else:
            diff = [FIELDS[k] for k in range(6) if g[bad][k] != m[bad][k]]
            print(f"seq {b} vs {gd}: MISMATCH at step {bad}: {diff}\n  golden {g[bad]}\n  llm    {m[bad]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
