#!/usr/bin/env python3
"""DLRM workload generator for the hetero BOOM+Iris case study (dlrm/PLAN.md).

Data generation follows the public DeepRecSys repo (third_party/DeepRecSys, MIT):
  - configs:  models/configs/dlrm_rm{1,2,3}.json
  - inputs:   data_generator/dlrm_data_caffe2.py, --data_generation random (imported as is)
  - weights:  models/dlrm_s_caffe2.py create_emb / create_mlp init (same as
              facebookresearch/dlrm dlrm_s_pytorch.py), same seed procedure and order:
              np.random.seed(seed); inputs; targets; embeddings; bottom MLP; top MLP.

Outputs (in -o DIR):
  boom.img    mkimage image for BOOM DRAM (+loadmem above Linux mem=): 'DLB1' container
              with fused 8-bit rowwise tables, indices, dense features, reference outputs
  iris.img    mkimage image for Iris DRAM (DATA_BASE): 'DLI1' container with packed Q8_0
              MLP weights + fp32 biases; with --script K, also BOOM's first K transfer blocks
  ref.npz     fp32 model outputs, quantized-model logits and probabilities, block bytes
  summary.json

  dlrm_gen.py --cfg rm1 --batch 64 --nbatches 32 -o out/rm1
"""
import argparse, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRS = os.path.join(HERE, "..", "third_party", "DeepRecSys")
sys.path.insert(0, DRS)
from data_generator.dlrm_data_caffe2 import DLRMDataGenerator  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))   # repository tools/mkimage.py
import mkimage  # noqa: E402

GS = 32
DLB_MAGIC, DLI_MAGIC, VERSION = 0x31424C44, 0x31494C44, 1   # 'DLB1', 'DLI1'
MAX_T, MAX_L = 32, 8
# BOOM container header ('<' little endian), padded to 4096:
#   magic, version, cfg, n_tables, dim, lookups, m_den, batch, n_batches, row_bytes,
#   d_bot, n_top, pad u32 x4, tables_off, idx_off, dense_off, ref_off, rows[32] u64, toff[32] u64
DLB_FMT = struct.Struct("<16I4Q32Q32Q")
# Iris container header: magic, version, cfg, n_bot, n_top, batch, m_den, d_bot, n_top_in,
#   n_blocks (script), pad u32 x6, blocks_off u64, block_bytes u64, then MAX_L*2 layer records
DLI_FMT = struct.Struct("<16I2Q")
LAYER_FMT = struct.Struct("<4I2Q")      # n_in, rows_pad, rows, relu(1)/sigmoid(0), pk_off, bias_off


def load_cfg(name):
    return json.load(open(os.path.join(DRS, "models", "configs", f"dlrm_{name}.json")))


class Args:
    pass


# ---------------------------------------------------------------- numerics (C mirror)
def q8_weights(w):
    """llama2.c quantize_q80 (as pack_qwen2.q80, numpy): per 32-group of a row."""
    t = np.ascontiguousarray(w, np.float32).reshape(-1, GS)
    scale = (np.abs(t).max(axis=1) / np.float32(127.0)).astype(np.float32)
    q = np.round(t / scale[:, None]).astype(np.int8)
    return q.reshape(w.shape), scale.reshape(w.shape[0], -1)


def round_away(v):
    """C round() on the double of a float32 value."""
    v = v.astype(np.float64)
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def q8_act(x):
    """kernels_ref.c k_quantize_q8 on rows of x (float32 [B, n]) -> (int8 [B, n], f32 [B, n/32])."""
    B, n = x.shape
    g = x.reshape(B, n // GS, GS).astype(np.float32)
    wmax = np.abs(g).max(axis=2)
    scale = (wmax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        qv = (g / scale[:, :, None]).astype(np.float32)
    qv = np.where(scale[:, :, None] == 0, 0, qv)       # 0/0 in C: q is irrelevant (scale 0)
    q = round_away(qv).astype(np.int8)
    return q.reshape(B, n), scale


def q8_matmul(xq, xs, wq, ws):
    """kernels_ref.c k_matmul_q8_packed order: per (b, i): val = 0f; for g: val += ((f)ival * ws) * xs."""
    B, n = xq.shape
    R = wq.shape[0]
    ng = n // GS
    xg = xq.reshape(B, ng, GS).astype(np.int32)
    wg = wq.reshape(R, ng, GS).astype(np.int32)
    ival = np.einsum("bgk,rgk->brg", xg, wg)                       # exact int32
    term = (ival.astype(np.float32) * ws[None, :, :]).astype(np.float32) * xs[:, None, :]
    term = term.astype(np.float32)
    acc = np.add.accumulate(term, axis=2, dtype=np.float32)        # sequential in g
    return acc[:, :, -1]


def fused_rowwise(W):
    """FBGEMM FloatToFused8BitRowwiseQuantized: per row uint8 + fp32 scale + fp32 bias."""
    mn = W.min(axis=1).astype(np.float32)
    mx = W.max(axis=1).astype(np.float32)
    rng = (mx - mn).astype(np.float32)
    scale = (rng / np.float32(255.0)).astype(np.float32)
    inv = (np.float32(255.0) / (rng + np.float32(1e-8))).astype(np.float32)
    q = np.rint((W - mn[:, None]) * inv[:, None]).clip(0, 255).astype(np.uint8)
    return q, scale, mn


def pool_q(q, scale, bias, idx, B, L):
    """BOOM's pooling: acc = 0f; for l: acc += ((f)q * scale) + bias  (no FMA)."""
    rows = idx.reshape(B, L)
    acc = np.zeros((B, q.shape[1]), np.float32)
    for l in range(L):
        r = rows[:, l]
        t = (q[r].astype(np.float32) * scale[r, None]).astype(np.float32)
        t = (t + bias[r, None]).astype(np.float32)
        acc = (acc + t).astype(np.float32)
    return acc


def sigmoid32(x):
    x = x.astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x, dtype=np.float32))).astype(np.float32)


def pack_plain(q, s):
    """Unsplit blob-v2 row-block records (pack_blob.py recs(0, nb, 0, ng))."""
    rows, cols = q.shape
    ng, nb = cols // GS, (rows + GS - 1) // GS
    qp = np.zeros((nb * GS, cols), np.int8); qp[:rows] = q
    sp = np.zeros((nb * GS, ng), np.float32); sp[:rows] = s
    q4 = qp.reshape(nb, GS, ng, GS).transpose(0, 2, 3, 1).reshape(nb, -1)
    s3 = np.ascontiguousarray(sp.reshape(nb, GS, ng).transpose(0, 2, 1)).reshape(nb, -1).view(np.int8)
    pad = (-s3.shape[1]) % 256
    return np.concatenate([q4, s3, np.zeros((nb, pad), np.int8)], axis=1).tobytes(), nb * GS


def align(n, a=4096):
    return (n + a - 1) // a * a


# ---------------------------------------------------------------- transfer block layout
def block_layout(B, m_den, n_top):
    """Offsets of BOOM's per-batch block (common/dlrm_mbox.h dlrm_block_layout)."""
    a = lambda n: (n + 63) // 64 * 64
    o = {}
    o["dq"] = 0
    o["ds"] = a(o["dq"] + B * m_den)
    o["tq"] = a(o["ds"] + B * (m_den // GS) * 4)
    o["ts"] = a(o["tq"] + B * n_top)
    o["bytes"] = a(o["ts"] + B * (n_top // GS) * 4)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=["rm1", "rm2", "rm3"])
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--nbatches", type=int, required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--script", type=int, default=0, help="embed the first K transfer blocks in iris.img")
    ap.add_argument("--no-boom-img", action="store_true", help="skip boom.img (sizing runs)")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    os.makedirs(a.o, exist_ok=True)
    c = load_cfg(a.cfg)
    ln_bot = np.fromstring(c["arch_mlp_bot"], dtype=int, sep="-")
    ln_emb = np.fromstring(c["arch_embedding_size"], dtype=int, sep="-")
    m_spa = int(c["arch_sparse_feature_size"])
    T, L, m_den, d_bot = len(ln_emb), int(c["num_indices_per_lookup"]), int(ln_bot[0]), int(ln_bot[-1])
    assert c["arch_interaction_op"] == "cat" and d_bot == m_spa
    n_top = (T + 1) * d_bot
    ln_top = np.array([n_top] + [int(x) for x in c["arch_mlp_top"].split("-")])
    B, NB = a.batch, a.nbatches

    # ---- DeepRecSys order: seed, inputs, targets, embeddings, bottom, top
    np.random.seed(a.seed)
    ar = Args()
    ar.arch_mlp_bot = c["arch_mlp_bot"]; ar.arch_embedding_size = c["arch_embedding_size"]
    ar.data_generation = "random"; ar.num_batches = NB; ar.max_mini_batch_size = B
    ar.round_targets = False; ar.num_indices_per_lookup = L
    ar.num_indices_per_lookup_fixed = bool(c["num_indices_per_lookup_fixed"])
    dc = DLRMDataGenerator(ar)
    nb_, lX, lS_l, lS_i = dc.generate_input_data()
    dc.generate_output_data()
    for j in range(NB):
        for t in range(T):
            assert all(x == L for x in lS_l[j][t]), "fixed lookups expected"
    X = np.stack(lX).astype(np.float32)                                    # [NB, B, m_den]
    I = np.array([[lS_i[j][t] for t in range(T)] for j in range(NB)], np.int32)   # [NB, T, B*L]

    # ---- embeddings: generate, quantize, pool (fp32 and quantized) one table at a time
    row_bytes = m_spa + 8
    pool32 = np.zeros((NB, B, T, m_spa), np.float32)
    poolq = np.zeros((NB, B, T, m_spa), np.float32)
    boom_path = os.path.join(a.o, "boom.payload")
    toff, off = [], 4096
    bf = None if a.no_boom_img else open(boom_path, "wb")
    for t, n in enumerate(ln_emb):
        W = np.random.uniform(low=-np.sqrt(1 / n), high=np.sqrt(1 / n), size=(n, m_spa)).astype(np.float32)
        q, sc, bi = fused_rowwise(W)
        for j in range(NB):
            r = I[j, t]
            pool32[j, :, t] = W[r].reshape(B, L, m_spa).astype(np.float32).sum(axis=1, dtype=np.float32)
            poolq[j, :, t] = pool_q(q, sc, bi, r, B, L)
        if bf is not None:
            rec = np.zeros((n, row_bytes), np.uint8)
            rec[:, :m_spa] = q
            rec[:, m_spa:m_spa + 4] = sc.view(np.uint8).reshape(n, 4)
            rec[:, m_spa + 4:] = bi.view(np.uint8).reshape(n, 4)
            bf.seek(off); bf.write(rec.tobytes())
        toff.append(off); off = align(off + n * row_bytes)
        print(f"table {t}: {n} rows", flush=True)
        del W, q

    # ---- MLPs (create_mlp order and init)
    def mlp(ln):
        out = []
        for i in range(1, ln.size):
            n, m = int(ln[i - 1]), int(ln[i])
            W = np.random.normal(0.0, np.sqrt(2 / (m + n)), size=(m, n)).astype(np.float32)
            b = np.random.normal(0.0, np.sqrt(1 / m), size=m).astype(np.float32)
            out.append((W, b))
        return out
    bot, top = mlp(ln_bot), mlp(ln_top)

    # ---- fp32 reference (the repo's semantics)
    def fwd32(x, P):
        h = x
        for W, b in bot: h = np.maximum(h @ W.T + b, 0).astype(np.float32)
        z = np.concatenate([h, P.reshape(P.shape[0], -1)], axis=1)
        for k, (W, b) in enumerate(top):
            z = (z @ W.T + b).astype(np.float32)
            z = np.maximum(z, 0) if k < len(top) - 1 else z
        return z[:, 0]
    logit32 = np.stack([fwd32(X[j], pool32[j]) for j in range(NB)])
    prob32 = sigmoid32(logit32)

    # ---- quantized model (what the chips compute)
    qbot = [(q8_weights(W), b) for W, b in bot]
    qtop = [(q8_weights(W), b) for W, b in top]
    lay = block_layout(B, m_den, n_top)
    blocks, logitq = [], []
    for j in range(NB):
        dq, ds = q8_act(X[j])
        pq, ps = q8_act(poolq[j].reshape(B, -1))
        h_q, h_s = dq, ds
        for k, ((wq, ws), b) in enumerate(qbot):
            y = (q8_matmul(h_q, h_s, wq, ws) + b).astype(np.float32)
            y = np.maximum(y, np.float32(0))
            h_q, h_s = q8_act(y)
        tq = np.concatenate([h_q, pq], axis=1); ts = np.concatenate([h_s, ps], axis=1)
        z = None
        for k, ((wq, ws), b) in enumerate(qtop):
            y = (q8_matmul(tq, ts, wq, ws) + b).astype(np.float32)
            if k < len(qtop) - 1:
                y = np.maximum(y, np.float32(0)); tq, ts = q8_act(y)
            else:
                z = y[:, 0]
        logitq.append(z)
        # BOOM's transfer block: dense q/s; top q/s with the bottom slots zero
        blk = bytearray(lay["bytes"])
        def put(o, arr): blk[o:o + arr.nbytes] = arr.tobytes()
        put(lay["dq"], dq); put(lay["ds"], ds.astype(np.float32))
        tq0 = np.concatenate([np.zeros((B, d_bot), np.int8), pq], axis=1)
        ts0 = np.concatenate([np.zeros((B, d_bot // GS), np.float32), ps], axis=1)
        put(lay["tq"], tq0); put(lay["ts"], ts0)
        blocks.append(bytes(blk))
    logitq = np.stack(logitq).astype(np.float32)
    probq = sigmoid32(logitq)

    # ---- BOOM container
    if bf is not None:
        idx_off = off; bf.seek(idx_off); bf.write(I.tobytes()); off = align(idx_off + I.nbytes)
        dense_off = off; bf.seek(dense_off); bf.write(X.tobytes()); off = align(dense_off + X.nbytes)
        ref_off = off; bf.seek(ref_off); bf.write(logitq.tobytes()); bf.write(probq.tobytes())
        off = align(ref_off + logitq.nbytes + probq.nbytes)
        rows = list(map(int, ln_emb)) + [0] * (MAX_T - T)
        toffs = toff + [0] * (MAX_T - T)
        hdr = DLB_FMT.pack(DLB_MAGIC, VERSION, int(a.cfg[2]), T, m_spa, L, m_den, B, NB, row_bytes, d_bot, n_top,
                           0, 0, 0, 0, 4096, idx_off, dense_off, ref_off, *rows, *toffs)
        bf.seek(0); bf.write(hdr.ljust(4096, b"\0")); bf.truncate(off); bf.close()
        mkimage.cmd_image(argparse.Namespace(payload=boom_path, bytes=0, offset=0, o=os.path.join(a.o, "boom.img")))
        os.remove(boom_path)

    # ---- Iris container
    recs, body = [], bytearray()
    def add(b):
        nonlocal body
        o = 4096 + len(body); body += b; body += b"\0" * (-len(body) % 4096); return o
    for k, ((wq, ws), b) in enumerate(qbot + qtop):
        pk, rows_pad = pack_plain(wq, ws)
        pk_off = add(pk)
        bpad = np.zeros(rows_pad, np.float32); bpad[:b.size] = b
        b_off = add(bpad.tobytes())
        last = k == len(qbot) + len(qtop) - 1
        recs.append(LAYER_FMT.pack(wq.shape[1], rows_pad, wq.shape[0], 0 if last else 1, pk_off, b_off))
    K = min(a.script, NB)
    blk_off = add(b"".join(blocks[:K])) if K else 0
    dli = DLI_FMT.pack(DLI_MAGIC, VERSION, int(a.cfg[2]), len(qbot), len(qtop), B, m_den, d_bot, n_top, K,
                       0, 0, 0, 0, 0, 0, blk_off, lay["bytes"])
    hdr = dli + b"".join(recs)
    assert len(hdr) <= 4096
    ipath = os.path.join(a.o, "iris.payload")
    open(ipath, "wb").write(hdr.ljust(4096, b"\0") + bytes(body))
    mkimage.cmd_image(argparse.Namespace(payload=ipath, bytes=0, offset=0, o=os.path.join(a.o, "iris.img")))
    os.remove(ipath)

    np.savez(os.path.join(a.o, "ref.npz"), logit32=logit32, prob32=prob32, logitq=logitq, probq=probq,
             blocks=np.frombuffer(b"".join(blocks), np.uint8))
    err = np.abs(probq - prob32)
    summ = dict(cfg=a.cfg, batch=B, nbatches=NB, seed=a.seed, tables=T, rows=list(map(int, ln_emb)), dim=m_spa,
                lookups=L, m_den=m_den, ln_bot=ln_bot.tolist(), ln_top=ln_top.tolist(), block_bytes=lay["bytes"],
                block_layout=lay, table_bytes=int(sum(int(n) * row_bytes for n in ln_emb)),
                quant_err_prob=dict(max=float(err.max()), mean=float(err.mean())),
                macs_per_sample=int(sum(W.size for W, _ in bot + top)))
    json.dump(summ, open(os.path.join(a.o, "summary.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
