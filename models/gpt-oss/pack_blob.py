#!/usr/bin/env python3
"""Pack an upstream llama2.c v2 (Q8_0) checkpoint into an llm-bm weight blob.

Usage: pack_blob.py [--packed] [--tp N --rank r] <in v2 .bin> <out blob .bin>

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

--tp N --rank r (plans/M5.md T1) writes rank r's shard of an N-way Megatron split,
in v1 or (with --packed) v2 form:
  wq wk wv: output rows of rank r's heads (n_heads/N heads, n_kv_heads/N kv heads)
  wo:       all dim rows, input columns of rank r's heads
  w1 w3:    output rows of rank r's hidden row blocks (32-row blocks, the first
            nb % N ranks get one more block)
  w2:       all dim rows, input columns of those hidden rows
  wcls:     output rows of rank r's vocab row blocks (same block split); always its
            own entry (shared_classifier = 0)
  rms_*, tok_emb: full, replicated
The header config holds the LOCAL n_heads, n_kv_heads, hidden_dim and vocab_size (the
classifier rows); the last 64 bytes of the header hold the TP block (blob.h BlobTP):
  u32 magic 'TP01', i32 n_chips, rank, head_size, n_heads, n_kv_heads, hidden_dim,
  vocab_size (global), hidden_off, vocab_off, q_off (first q row = rank's first head)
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
TP_MAGIC = 0x31305054  # 'TP01'
TP_FMT = struct.Struct("<I10i")


def split_blocks(n, N, r):
    """Rank r's [start, end) of n items split as evenly as possible (first n % N get one more)."""
    base, extra = divmod(n, N)
    start = r * base + min(r, extra)
    return start, start + base + (1 if r < extra else 0)


def q8_arrays(raw, qo, so, rows, cols, gs, sl=None):
    """(int8 rows x cols, fp32 rows x cols/gs) of a Q8_0 matrix, optionally sliced:
    sl = ("rows", r0, r1) or ("cols", c0, c1) (c0, c1 multiples of gs)."""
    import numpy as np
    ng = cols // gs
    q = np.frombuffer(raw, np.int8, rows * cols, qo).reshape(rows, cols)
    sc = np.frombuffer(raw, "<f4", rows * ng, so).reshape(rows, ng)
    if sl is not None:
        how, a, b = sl
        if how == "rows":
            q, sc = q[a:b], sc[a:b]
        else:
            assert a % gs == 0 and b % gs == 0, (a, b, gs)
            q, sc = q[:, a:b], sc[:, a // gs:b // gs]
    return np.ascontiguousarray(q), np.ascontiguousarray(sc)


CHUNK_MAX = 48 * 1024        # llm-bm/include/place.h
CHUNK_P_MAX = 4
CHUNK_SPLIT_RB = 64 * 1024


def rb_bytes(ng):
    """blob.h BLOB_PK_RB_BYTES: ng KiB of int8, then ng*128 B of scales padded to 256 B."""
    return ng * 1024 + ((ng * 128 + 255) & ~255)


def chunking(rows, cols):
    """place.c place_chunking: (P row blocks per chunk, ns groups per slice, nsl slices).
    Row blocks over CHUNK_SPLIT_RB are split along n (plans/M6.md S1)."""
    nb, ng = (rows + RB - 1) // RB, cols // RB
    if rb_bytes(ng) <= CHUNK_SPLIT_RB:
        return max(1, min(CHUNK_P_MAX, CHUNK_MAX // rb_bytes(ng))), ng, 1
    P = min(nb, CHUNK_P_MAX)
    ns = 1
    while ns < ng and P * rb_bytes(ns + 1) <= CHUNK_MAX:
        ns += 1
    return P, ns, -(-ng // ns)


def pack_q8(q_in, sc_in, gs):
    """Packed record bytes for one Q8_0 matrix (see the module docstring), in chunk
    order: for each group of P row blocks, for each slice of ns groups, the P
    records of that slice (format above with ng = the slice's groups). Unsplit
    (nsl = 1) this is the plain record sequence. Returns (bytes, full-row-block
    record size)."""
    import numpy as np
    assert gs == RB, "packed layout needs group_size 32"
    rows, cols = q_in.shape
    ng, nb = cols // gs, (rows + RB - 1) // RB
    P, ns, nsl = chunking(rows, cols)
    q = np.zeros((nb * RB, cols), np.int8)
    q[:rows] = q_in
    sc = np.zeros((nb * RB, ng), np.float32)
    sc[:rows] = sc_in
    q4 = q.reshape(nb, RB, ng, gs).transpose(0, 2, 3, 1)       # [rb][g][k][r]
    s3 = sc.reshape(nb, RB, ng).transpose(0, 2, 1)              # [rb][g][r]
    def recs(rb0, rb1, g0, g1):
        n = rb1 - rb0
        qp = q4[rb0:rb1, g0:g1].reshape(n, -1)
        sp = np.ascontiguousarray(s3[rb0:rb1, g0:g1]).reshape(n, -1).view(np.int8)
        pad = (-sp.shape[1]) % 256         # scales padded to 256 B (blob.h BLOB_PK_RB_BYTES)
        return np.concatenate([qp, sp, np.zeros((n, pad), np.int8)], axis=1).tobytes()
    if nsl == 1:
        return recs(0, nb, 0, ng), rb_bytes(ng)
    out = []
    for rb0 in range(0, nb, P):
        for g0 in range(0, ng, ns):
            out.append(recs(rb0, min(rb0 + P, nb), g0, min(g0 + ns, ng)))
    return b"".join(out), rb_bytes(ng)


def main():
    args = sys.argv[1:]
    packed = "--packed" in args
    args = [a for a in args if a != "--packed"]
    N, rank = 1, 0
    if "--tp" in args:
        i = args.index("--tp"); N = int(args[i + 1]); del args[i:i + 2]
        i = args.index("--rank"); rank = int(args[i + 1]); del args[i:i + 2]
        assert 0 <= rank < N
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

    # Compute-order tensor list: (kind, layer, rows, cols, segments, slice)
    # TP shard bounds (plans/M5.md T1); N = 1 is the whole model.
    tp = N > 1
    if tp:
        if H % N or KV % N:
            sys.exit(f"--tp {N}: heads {H}/{KV} don't split evenly")
        Hl, KVl = H // N, KV // N
        q0, q1 = rank * Hl * hs, (rank + 1) * Hl * hs
        k0, k1 = rank * KVl * hs, (rank + 1) * KVl * hs
        if (q1 - q0) % gs:
            sys.exit(f"--tp {N}: wo slice {q1 - q0} is not whole groups of {gs}")
        b0, b1 = split_blocks(hidden // RB, N, rank)
        h0, h1 = b0 * RB, min(b1 * RB, hidden)
        v0b, v1b = split_blocks((V + RB - 1) // RB, N, rank)
        v0, v1 = v0b * RB, min(v1b * RB, V)
    else:
        Hl, KVl, q0, q1, k0, k1, h0, h1, v0, v1 = H, KV, 0, dim, 0, kv_dim, 0, hidden, 0, V
    rows_sl = lambda a, b, full: None if (a, b) == (0, full) else ("rows", a, b)
    cols_sl = lambda a, b, full: None if (a, b) == (0, full) else ("cols", a, b)
    tensors = []
    for l in range(L):
        tensors.append(("rms_att", l, 1, dim, (rms_att[l], dim * 4, None, 0), None))
        tensors.append(("wq", l, dim, dim, wq[l], rows_sl(q0, q1, dim)))
        tensors.append(("wk", l, kv_dim, dim, wk[l], rows_sl(k0, k1, kv_dim)))
        tensors.append(("wv", l, kv_dim, dim, wv[l], rows_sl(k0, k1, kv_dim)))
        tensors.append(("wo", l, dim, dim, wo[l], cols_sl(q0, q1, dim)))
        tensors.append(("rms_ffn", l, 1, dim, (rms_ffn[l], dim * 4, None, 0), None))
        tensors.append(("w1", l, hidden, dim, w1[l], rows_sl(h0, h1, hidden)))
        tensors.append(("w3", l, hidden, dim, w3[l], rows_sl(h0, h1, hidden)))
        tensors.append(("w2", l, dim, hidden, w2[l], cols_sl(h0, h1, hidden)))
    tensors.append(("rms_final", 0, 1, dim, (rms_final, dim * 4, None, 0), None))
    tensors.append(("tok_emb", 0, V, dim, tok, None))
    if wcls is not None:
        tensors.append(("wcls", 0, V, dim, wcls, rows_sl(v0, v1, V)))
    elif packed or tp:
        tensors.append(("wcls", 0, V, dim, tok, rows_sl(v0, v1, V)))   # own copy of the shared classifier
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
    for kind, layer, rows, cols, (qo, qb, so, sb), sl in tensors:
        if kind in MATMUL and (packed or sl is not None):
            q, sc = q8_arrays(raw, qo, so, rows, cols, gs, sl)
            rows, cols = q.shape
            if packed:
                rec, rb_bytes = pack_q8(q, sc, gs)
                entries.append(ENTRY2.pack(KIND[kind], layer, rows, cols, 0, 0, 0, 0,
                                           place(rec), len(rec), rb_bytes, 0))
                continue
            qb, sb = q.nbytes, sc.nbytes
            q_off = place(q.tobytes())
            s_off = place(sc.astype("<f4").tobytes())
            entries.append(ENTRY.pack(KIND[kind], layer, rows, cols, q_off, qb, s_off, sb))
            continue
        q_off = place(raw[qo:qo + qb])
        s_off = place(raw[so:so + sb]) if so is not None else 0
        e = (KIND[kind], layer, rows, cols, q_off, qb, s_off, sb)
        entries.append(ENTRY2.pack(*e, 0, 0, 0, 0) if packed else ENTRY.pack(*e))

    hdr = struct.pack("<II7iiii", BLOB_MAGIC, 2 if packed else BLOB_VERSION, dim, h1 - h0, L, Hl, KVl,
                      v1 - v0, S, gs, len(tensors), 0 if tp else shared)
    hdr += b"".join(entries)
    if len(hdr) > HDR_BYTES - TP_FMT.size:
        sys.exit("header too small for tensor table and TP block")
    hdr += b"\0" * (HDR_BYTES - TP_FMT.size - len(hdr))
    hdr += TP_FMT.pack(TP_MAGIC, N, rank, hs, H, KV, hidden, V, h0, v0, q0) if tp else b"\0" * TP_FMT.size
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(body)
        f.write(b"\0" * ((-len(body)) % ALIGN))
    tpinfo = f" tp={rank}/{N} heads={Hl}/{KVl} hidden=[{h0},{h1}) vocab=[{v0},{v1}) q=[{q0},{q1})" if tp else ""
    print(f"{out_path}: v{2 if packed else 1} dim={dim} hidden={hidden} layers={L} heads={H}/{KV} vocab={V}{tpinfo} "
          f"seq_len={S} gs={gs} shared={shared} tensors={len(tensors)} "
          f"bytes={HDR_BYTES + len(body)}")


if __name__ == "__main__":
    main()
