#!/usr/bin/env python3
"""Pack golden token streams and logits into a check blob for llm-bm --check
(plans/M3.md K1).

Usage: pack_check.py --steps N <out.lbmc> <golden dir for seq 0> [<golden dir for seq 1> ...]

Each golden dir is from tools/golden/run_golden.sh: rec.txt (REC <pos> <next> ...)
and golden_logits.bin (one fp32 vector of vocab logits per step, in order).
Only the first N steps are packed (fewer if the golden run stopped earlier).

Layout (little-endian, all offsets 64-byte aligned):
    0   char[4] magic "LBMC", u32 version (1), u32 B, u32 steps, u32 vocab, u32[3] 0
    32  u32 count[B]                       golden steps per sequence (<= steps)
    off_next    i32 next[B][steps]         golden next token per position
    off_logits  f32 logits[B][steps][vocab]   (zeros past count[b])
off_next = align64(32 + 4*B); off_logits = align64(off_next + 4*B*steps).
"""
import argparse
import struct
import sys

import numpy as np


def align(x, a=64):
    return (x + a - 1) // a * a


def load(d, steps):
    nexts = []
    for line in open(f"{d}/rec.txt"):
        f = line.split()
        if f[0] == "REC":
            nexts.append(int(f[2]))
    raw = np.fromfile(f"{d}/golden_logits.bin", dtype="<f4")
    n = len(nexts)
    if raw.size % n:
        sys.exit(f"{d}: golden_logits.bin size {raw.size} is not a multiple of {n} steps")
    vocab = raw.size // n
    k = min(n, steps)
    return nexts[:k], raw.reshape(n, vocab)[:k], vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("out")
    ap.add_argument("golden", nargs="+")
    a = ap.parse_args()
    seqs = [load(d, a.steps) for d in a.golden]
    vocab = seqs[0][2]
    if any(v != vocab for _, _, v in seqs):
        sys.exit("golden dirs have different vocab sizes")
    B, S = len(seqs), a.steps
    off_next = align(32 + 4 * B)
    off_logits = align(off_next + 4 * B * S)
    buf = bytearray(off_logits + 4 * B * S * vocab)
    struct.pack_into("<4sIIII", buf, 0, b"LBMC", 1, B, S, vocab)
    nxt = np.zeros((B, S), dtype="<i4")
    lg = np.zeros((B, S, vocab), dtype="<f4")
    for b, (nexts, logits, _) in enumerate(seqs):
        struct.pack_into("<I", buf, 32 + 4 * b, len(nexts))
        nxt[b, :len(nexts)] = nexts
        lg[b, :len(nexts)] = logits
    buf[off_next:off_next + nxt.nbytes] = nxt.tobytes()
    buf[off_logits:] = lg.tobytes()
    with open(a.out, "wb") as f:
        f.write(buf)
    print(f"{a.out}: B={B} steps={S} vocab={vocab} counts={[len(s[0]) for s in seqs]} {len(buf)} bytes")


if __name__ == "__main__":
    main()
