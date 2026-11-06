#!/usr/bin/env python3
"""Per-token memory traffic and compute for llm-bm decode, from a blob header.

Usage: workload_stats.py <blob.lbm> [--batch 1,4,16] [--ctx 64,256,1024] [--csv out.csv]

Counts what one decode step (all B sequences, lockstep) must move and compute,
following llm-bm's forward():
  - weights: every Q8_0 matrix is read once per step (int8 values + fp32
    scales), shared by all B sequences; the embedding reads one row per
    sequence; rmsnorm vectors are read once per step
  - KV cache (fp32): at context position P each sequence reads P+1 K rows and
    P+1 V rows per layer, and writes one of each
  - MACs: int8 MACs in the matmuls, fp32 MACs in attention
Activations (a few KB per sequence) are ignored.
"""
import argparse
import struct
import sys

KINDS = ["rms_att", "wq", "wk", "wv", "wo", "rms_ffn", "w1", "w3", "w2", "rms_final", "tok_emb", "wcls"]
MATS = {"wq", "wk", "wv", "wo", "w1", "w3", "w2"}


def load(path):
    raw = open(path, "rb").read(16384)
    magic, ver, dim, hid, L, H, KV, V, S, gs, nt, shared = struct.unpack_from("<II7iiii", raw, 0)
    assert magic == 0x314D424C, "not an llm-bm blob"
    off = struct.calcsize("<II7iiii")
    tensors = [struct.unpack_from("<8Q", raw, off + 64 * i) for i in range(nt)]
    return dict(dim=dim, hidden=hid, L=L, H=H, KV=KV, V=V, S=S, gs=gs, shared=shared), tensors


def stats(cfg, tensors, B, P):
    hs = cfg["dim"] // cfg["H"]
    kv_dim = cfg["KV"] * hs
    w = {"layers": 0, "cls": 0, "rms": 0}
    per_kind = {}
    macs = 0
    for kind, layer, rows, cols, qo, qb, so, sb in tensors:
        k = KINDS[kind]
        nbytes = qb + sb
        if k in MATS:
            w["layers"] += nbytes
            macs += rows * cols * B
        elif k in ("tok_emb", "wcls"):
            if k == "wcls" or cfg["shared"]:
                w["cls"] += nbytes          # classifier: full table
                macs += rows * cols * B
            # embedding lookup: one row (+ scales) per sequence
            w["emb_rows"] = B * (cols + cols // cfg["gs"] * 4)
        else:
            w["rms"] += nbytes
        per_kind[k] = per_kind.get(k, 0) + nbytes
    kv_read = 2 * cfg["L"] * B * (P + 1) * kv_dim * 4
    kv_write = 2 * cfg["L"] * B * kv_dim * 4
    attn_macs = 2 * cfg["L"] * B * (P + 1) * cfg["H"] * hs
    weights = w["layers"] + w["cls"] + w["rms"] + w.get("emb_rows", 0)
    return dict(B=B, ctx=P + 1, weight_bytes=weights, layer_weight_bytes=w["layers"],
                cls_bytes=w["cls"], kv_read_bytes=kv_read, kv_write_bytes=kv_write,
                total_bytes=weights + kv_read + kv_write, int8_macs=macs, attn_macs=attn_macs,
                kv_cache_bytes=2 * cfg["L"] * B * (P + 1) * kv_dim * 4,
                macs_per_byte=(macs + attn_macs) / (weights + kv_read + kv_write)), per_kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blob")
    ap.add_argument("--batch", default="1,4,16")
    ap.add_argument("--ctx", default="64,256,1024")
    ap.add_argument("--csv")
    a = ap.parse_args()
    cfg, tensors = load(a.blob)
    rows = []
    for B in map(int, a.batch.split(",")):
        for ctx in map(int, a.ctx.split(",")):
            if ctx > cfg["S"]:
                continue
            r, per_kind = stats(cfg, tensors, B, ctx - 1)
            rows.append(r)
    print(f"{a.blob}: {cfg}")
    print("tensor bytes by kind (int8 + scales): " +
          ", ".join(f"{k}={v / 1e6:.2f}MB" for k, v in per_kind.items()))
    hdr = ["B", "ctx", "weights MB", "  of which cls", "KV read MB", "total MB/step", "MB/token",
           "int8 MMAC", "attn MMAC", "MAC/B", "KV cache MB"]
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join([f"{r['B']}", f"{r['ctx']}", f"{r['weight_bytes'] / 1e6:.2f}",
                          f"{r['cls_bytes'] / 1e6:.2f}", f"{r['kv_read_bytes'] / 1e6:.2f}",
                          f"{r['total_bytes'] / 1e6:.2f}", f"{r['total_bytes'] / r['B'] / 1e6:.2f}",
                          f"{r['int8_macs'] / 1e6:.1f}", f"{r['attn_macs'] / 1e6:.2f}",
                          f"{r['macs_per_byte']:.2f}", f"{r['kv_cache_bytes'] / 1e6:.2f}"]))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
