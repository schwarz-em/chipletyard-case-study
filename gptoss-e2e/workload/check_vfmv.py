#!/usr/bin/env python3
"""Fail if a RISC-V ELF has a live vfmv.f.s (results/m4/gate4-metasim: it hangs
hart 0 on the IrisStudy FireSim build).

A hit counts as live if it lies inside a sized function symbol. Code left behind
by discarded weak definitions (the auto-vectorized kernels_ref.c bodies that the
RVV kernels override) has no symbol of its own and is unreachable; it is reported
but allowed.

Usage: check_vfmv.py <elf>...   (objdump/nm from PATH, riscv64-unknown-elf-)
"""
import re
import subprocess
import sys

PFX = "riscv64-unknown-elf-"


def check(elf):
    syms = []
    for line in subprocess.run([PFX + "nm", "-S", "--defined-only", elf], capture_output=True,
                               text=True, check=True).stdout.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "tTwW":
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
    hits = [int(m.group(1), 16) for m in re.finditer(r"^\s*([0-9a-f]+):\s+\S+\s+vfmv\.f\.s",
            subprocess.run([PFX + "objdump", "-d", elf], capture_output=True, text=True,
                           check=True).stdout, re.M)]
    live, dead = [], 0
    for a in hits:
        owner = [n for s, z, n in syms if s <= a < s + z]
        if owner:
            live.append((a, owner[0]))
        else:
            dead += 1
    for a, n in live:
        print(f"{elf}: live vfmv.f.s at {a:#x} in {n}")
    print(f"{elf}: {len(live)} live, {dead} unreachable (no symbol)")
    return not live


if __name__ == "__main__":
    ok = all([check(e) for e in sys.argv[1:]])
    sys.exit(0 if ok else 1)
