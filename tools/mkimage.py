#!/usr/bin/env python3
"""Data images for M6 (plans/M6.md D2, gate 0b).

A data image sits at a fixed target DRAM address (DATA_BASE, default
0x90000000) and is loaded by the host separately from the program's code.
Layout (bench/loadtest.c reads it):
  [0, 4096)  header: 'LBMD' u32, version u32, payload bytes u64, block bytes u64,
             n_blocks u64, n_blocks u64 block checksums (rotl1-xor of LE u64 words)
  [4096, ..) payload (padded to a multiple of 64 bytes)

  mkimage.py image --payload FILE [--bytes N] [--offset O] -o out.img
      payload = N bytes of FILE starting at O (real data, e.g. checkpoint bytes)
  mkimage.py elf-asm out.img -o out.S
      an assembly file that .incbin's the image into section .dataimg; link with
      -Wl,--section-start=.dataimg=0x90000000 so fesvr/TSI loads it as its own segment
  mkimage.py loadmem out.img --beat-bytes 64 [--zero-prefix BYTES] -o out.hex
      FireSim +loadmem hex: one beat per line (the widget's data width), little-
      endian beat value in hex; loadmem.cc starts at host address 0 and has no
      address directive, so --zero-prefix writes that many zero bytes first
      (target DATA_BASE - DRAM base, if host offset 0 = target 0x80000000).
"""
import argparse, struct, sys

MAGIC, VERSION, HDR = 0x444d424c, 1, 4096
MAX_BLOCKS = (HDR - 32) // 8


def rotxor(buf):
    """s = rotl(s, 1) ^ w over LE u64 words; closed form: XOR_k rotl(w_k, (n-1-k) mod 64)."""
    import numpy as np
    w = np.frombuffer(buf, dtype="<u8")
    n = w.size
    r = ((n - 1 - np.arange(n)) % 64).astype(np.uint64)
    rot = (w << r) | (w >> ((np.uint64(64) - r) % np.uint64(64)))
    return int(np.bitwise_xor.reduce(rot)) if n else 0


def cmd_image(a):
    with open(a.payload, "rb") as f:
        f.seek(a.offset)
        data = f.read(a.bytes) if a.bytes else f.read()
    data += b"\0" * (-len(data) % 64)
    n = len(data)
    block = max(1 << 20, (-(-n // MAX_BLOCKS) + 63) // 64 * 64)
    assert -(-n // block) <= MAX_BLOCKS
    nb = -(-n // block)
    sums = [rotxor(data[i * block:(i + 1) * block]) for i in range(nb)]
    hdr = struct.pack("<IIQQQ", MAGIC, VERSION, n, block, nb) + struct.pack(f"<{nb}Q", *sums)
    hdr += b"\0" * (HDR - len(hdr))
    with open(a.o, "wb") as f:
        f.write(hdr); f.write(data)
    print(f"{a.o}: payload {n} B, {nb} blocks of {block} B")


def cmd_elf_asm(a):
    with open(a.o, "w") as f:
        f.write('\t.section .dataimg, "a"\n\t.balign 4096\n\t.globl llm_data_start\n'
                f'llm_data_start:\n\t.incbin "{a.image}"\n')


def cmd_loadmem(a):
    bb = a.beat_bytes
    with open(a.image, "rb") as f, open(a.o, "w") as o:
        z = "0" * (2 * bb) + "\n"
        for _ in range(a.zero_prefix // bb): o.write(z)
        while True:
            beat = f.read(bb)
            if not beat: break
            beat += b"\0" * (bb - len(beat))
            o.write(beat[::-1].hex() + "\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("image"); p.add_argument("--payload", required=True)
    p.add_argument("--bytes", type=int, default=0); p.add_argument("--offset", type=int, default=0)
    p.add_argument("-o", required=True); p.set_defaults(f=cmd_image)
    p = sp.add_parser("elf-asm"); p.add_argument("image"); p.add_argument("-o", required=True); p.set_defaults(f=cmd_elf_asm)
    p = sp.add_parser("loadmem"); p.add_argument("image"); p.add_argument("--beat-bytes", type=int, default=64)
    p.add_argument("--zero-prefix", type=int, default=0); p.add_argument("-o", required=True); p.set_defaults(f=cmd_loadmem)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
