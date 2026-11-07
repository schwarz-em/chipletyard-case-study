#!/usr/bin/env python3
"""Pack an upstream llama2.c v2 (Q8_0) checkpoint into an llm-bm weight blob.

Usage: pack_blob.py [--packed] <in v2 .bin> <out blob .bin>

Blob layout (all little-endian; must match llm-bm/include/blob.h):

  [0, HDR_BYTES)  header
      u32 magic = 'LBM1' (0x314d424c), u32 version = 1
      i32 dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
      i32 group_size, i32 n_tensors, i32 shared_classifier
      n_tensors x tensor entry (8 x u64):
          kind, layer, rows, cols, q_off, q_bytes, s_off, s_bytes
        - kind: see KIND below
        - for fp32 vectors (rmsnorm weights) q_* holds the fp32 data and s_* is 0
        - for Q8_0 matrices q_* is the int8 data (rows x cols, row-major) and
          s_* the fp32 scales (rows*cols/group_size, one per group, row-major)
  [HDR_BYTES, ..) tensor data, each segment ALIGN-byte aligned, in compute
      order: per layer {rms_att, wq, wk, wv, wo, rms_ffn, w1, w3, w2}, then
      rms_final, then tok_emb (also the classifier when shared).

The bytes of each tensor are copied unchanged from the upstream file.

--packed writes blob version 2 (plans/M4.md S1): the same header, but 12 x u64
per tensor entry:
      kind, layer, rows, cols, q_off, q_bytes, s_off, s_bytes,
      pk_off, pk_bytes, pk_rb_bytes, reserved
Every matmul weight (wq wk wv wo w1 w3 w2, and the classifier, which then always
has its own wcls entry even when shared with tok_emb) is stored only in the
kernels' packed form (pk_*; q_* and s_* are 0): 32-row blocks rb = 0..nb-1, one
record of pk_rb_bytes per block, records back to back, so any P consecutive row
blocks (one staging chunk) are one contiguous byte range. A record is
      q[g][k][r]  int8, ng x 32 x 32  (W[rb*32 + r][g*32 + k])
      s[g][r]     fp32, ng x 32       (scale of row rb*32 + r, group g)
      zeros       padding to a multiple of 256 B (so records stay 256 B aligned)
with ng = cols / 32 and rows past the end zero. Requires group_size 32.
fp32 vectors and tok_emb (the embedding lookup) keep the v1 form (pk_* = 0).
"""
import struct
import sys

MAGIC_V2 = 0x616B3432
BLOB_MAGIC = 0x314D424C  # 'LBM1'
BLOB_VERSION = 1
HDR_BYTES = 16384
ALIGN = 64
KIND = {"rms_att": 0, "wq": 1, "wk": 2, "wv": 3, "wo": 4, "rms_ffn": 5,
        "w1": 6, "w3": 7, "w2": 8, "rms_final": 9, "tok_emb": 10, "wcls": 11}
ENTRY = struct.Struct("<8Q")
ENTRY2 = struct.Struct("<12Q")
MATMUL = ("wq", "wk", "wv", "wo", "w1", "w3", "w2", "wcls")
RB = 32


def pack_q8(raw, qo, so, rows, cols, gs):
    """Packed record bytes for one Q8_0 matrix (see the module docstring)."""
    import numpy as np
    assert gs == RB, "packed layout needs group_size 32"
    ng, nb = cols // gs, (rows + RB - 1) // RB
    q = np.zeros((nb * RB, cols), np.int8)
    q[:rows] = np.frombuffer(raw, np.int8, rows * cols, qo).reshape(rows, cols)
    sc = np.zeros((nb * RB, ng), np.float32)
    sc[:rows] = np.frombuffer(raw, "<f4", rows * ng, so).reshape(rows, ng)
    qp = q.reshape(nb, RB, ng, gs).transpose(0, 2, 3, 1).reshape(nb, -1)      # [rb][g][k][r]
    sp = sc.reshape(nb, RB, ng).transpose(0, 2, 1).reshape(nb, -1).view(np.int8)  # [rb][g][r]
    pad = (-sp.shape[1]) % 256             # scales padded to 256 B (blob.h BLOB_PK_RB_BYTES)
    rec = np.concatenate([qp, sp, np.zeros((nb, pad), np.int8)], axis=1)
    return rec.tobytes(), rec.shape[1]


def main():
    args = sys.argv[1:]
    packed = "--packed" in args
    args = [a for a in args if a != "--packed"]
    src_path, out_path = args[0], args[1]
    raw = open(src_path, "rb").read()
    magic, version = struct.unpack_from("<Ii", raw, 0)
    if magic != MAGIC_V2 or version != 2:
        sys.exit(f"not a llama2.c v2 checkpoint: magic={magic:#x} version={version}")
    dim, hidden, L, H, KV, V, S = struct.unpack_from("<7i", raw, 8)
    shared = raw[8 + 28]
    gs = struct.unpack_from("<i", raw, 8 + 28 + 1)[0]
    hs = dim // H
    kv_dim = KV * hs

    # Every Q8_0 matmul's input dimension (cols) must be a whole number of
    # groups. upstream runq.c silently computes wrong results otherwise
    # (seen with stories260K: hidden_dim=172, gs=64).
    for name, cols in (("dim", dim), ("hidden_dim", hidden)):
        if cols % gs:
            sys.exit(f"{name}={cols} is not a multiple of group_size={gs}; runq.c would be wrong")

    # Walk the upstream layout exactly as runq.c memory_map_weights() does.
    off = 256
    def take(nbytes):
        nonlocal off
        o = off
        off += nbytes
        return o
    rms_att = [take(dim * 4) for _ in range(L)]
    rms_ffn = [take(dim * 4) for _ in range(L)]
    rms_final = take(dim * 4)
    def qt(rows, cols):
        n = rows * cols
        return (take(n), n, take(n // gs * 4), n // gs * 4)
    tok = qt(V, dim)
    wq = [qt(dim, dim) for _ in range(L)]
    wk = [qt(kv_dim, dim) for _ in range(L)]
    wv = [qt(kv_dim, dim) for _ in range(L)]
    wo = [qt(dim, dim) for _ in range(L)]
    w1 = [qt(hidden, dim) for _ in range(L)]
    w2 = [qt(dim, hidden) for _ in range(L)]
    w3 = [qt(hidden, dim) for _ in range(L)]
    wcls = None if shared else qt(V, dim)
    if off != len(raw):
        sys.exit(f"layout mismatch: parsed {off} bytes, file has {len(raw)}")

    # Compute-order tensor list: (kind, layer, rows, cols, segments)
    tensors = []
    for l in range(L):
        tensors.append(("rms_att", l, 1, dim, (rms_att[l], dim * 4, None, 0)))
        tensors.append(("wq", l, dim, dim, wq[l]))
        tensors.append(("wk", l, kv_dim, dim, wk[l]))
        tensors.append(("wv", l, kv_dim, dim, wv[l]))
        tensors.append(("wo", l, dim, dim, wo[l]))
        tensors.append(("rms_ffn", l, 1, dim, (rms_ffn[l], dim * 4, None, 0)))
        tensors.append(("w1", l, hidden, dim, w1[l]))
        tensors.append(("w3", l, hidden, dim, w3[l]))
        tensors.append(("w2", l, dim, hidden, w2[l]))
    tensors.append(("rms_final", 0, 1, dim, (rms_final, dim * 4, None, 0)))
    tensors.append(("tok_emb", 0, V, dim, tok))
    if wcls is not None:
        tensors.append(("wcls", 0, V, dim, wcls))
    elif packed:
        tensors.append(("wcls", 0, V, dim, tok))   # packed copy of the shared classifier
    if packed and gs != RB:
        sys.exit(f"--packed needs group_size {RB}, got {gs}")

    hdr_fixed = struct.calcsize("<II7iiii")
    if hdr_fixed + len(tensors) * (ENTRY2 if packed else ENTRY).size > HDR_BYTES:
        sys.exit("header too small for tensor table")

    body = bytearray()
    entries = []
    def place(data):
        pad = (-(HDR_BYTES + len(body))) % ALIGN
        body.extend(b"\0" * pad)
        o = HDR_BYTES + len(body)
        body.extend(data)
        return o
    for kind, layer, rows, cols, (qo, qb, so, sb) in tensors:
        if packed and kind in MATMUL:
            rec, rb_bytes = pack_q8(raw, qo, so, rows, cols, gs)
            entries.append(ENTRY2.pack(KIND[kind], layer, rows, cols, 0, 0, 0, 0,
                                       place(rec), len(rec), rb_bytes, 0))
            continue
        q_off = place(raw[qo:qo + qb])
        s_off = place(raw[so:so + sb]) if so is not None else 0
        e = (KIND[kind], layer, rows, cols, q_off, qb, s_off, sb)
        entries.append(ENTRY2.pack(*e, 0, 0, 0, 0) if packed else ENTRY.pack(*e))

    hdr = struct.pack("<II7iiii", BLOB_MAGIC, 2 if packed else BLOB_VERSION, dim, hidden, L, H, KV, V, S,
                      gs, len(tensors), shared)
    hdr += b"".join(entries)
    hdr += b"\0" * (HDR_BYTES - len(hdr))
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(body)
        f.write(b"\0" * ((-len(body)) % ALIGN))
    print(f"{out_path}: v{2 if packed else 1} dim={dim} hidden={hidden} layers={L} heads={H}/{KV} vocab={V} "
          f"seq_len={S} gs={gs} shared={shared} tensors={len(tensors)} "
          f"bytes={HDR_BYTES + len(body)}")


if __name__ == "__main__":
    main()
