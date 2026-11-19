#!/usr/bin/env python3
"""Pack one GPT-OSS layer (or the classifier) plus real dumped activations into
an llm-bm GPT-OSS image (plans/M6.md S3; layout: llm-bm/include/gptoss.h).

  pack_gptoss.py --model models/gpt-oss-20b --dump models/dumps/20b --layer 13 \
      [--windows 128 2048] [--nseq 4] [--ntok 17] [--tp N --rank r] -o L13.gos
  pack_gptoss.py --model ... --dump ... --cls [--nseq 4] -o cls.gos

Weights become Q8_0 (group 32) in the packed, chunk-ordered layout (place.h):
  - MXFP4 experts: EXACT. An MXFP4 group is 32 fp4 values e2m1 {0, .5, 1, 1.5,
    2, 3, 4, 6} x 2^(s - 127); 2 x fp4 is an integer in [-12, 12], so int8 =
    2 x fp4 with scale 2^(s - 128) represents the group exactly.
  - bf16 tensors (attention, router, lm_head): llama2.c export.py quantize_q80
    (scale = max|w| / 127, int8 = round(w / scale)).
  - gate_up: the checkpoint interleaves gate (even rows) and up (odd rows); the
    image stores the gate rows, then the up rows (bias likewise).
fp32: norms, biases, sinks, the YaRN inv_freq (HF rope init) and the dumped
activations (x_in of the timed tokens, K/V of positions before each window).
Expert order for placement: this layer's expert pick counts over every dumped
token (hottest first, ties by id).
--tp N --rank r (D6): Megatron split; heads by output rows (wq/wk/wv/sinks/biases),
wo by input columns; every expert's intermediate (90 groups of 32) split by
output rows of gate and up and input columns of down; bo and bdn on rank 0 only.
"""
import argparse, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_blob import pack_q8, chunking, rb_bytes, split_blocks  # noqa: E402

MAGIC, VERSION, HDR = 0x31534F47, 1, 65536
KINDS = ["rms_att", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo", "sinks", "rms_ffn", "wr", "br",
         "gu", "bgu", "dn", "bdn", "inv_freq", "expert_order", "x_in", "k_dump", "v_dump", "wcls", "cls_x"]
K = {n: i for i, n in enumerate(KINDS)}
ENTRY2 = struct.Struct("<12Q")
HDR_FMT = struct.Struct("<II" + "i" * 12 + "4f" + "i" + "3i4i" + "6i" + "16i")
FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)   # 2 x e2m1


def q80(w):
    """llama2.c export.py quantize_q80 on an fp32 (rows, cols) array -> int8, scales."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(w, np.float32)).reshape(-1, 32)
    wmax = t.abs().max(dim=1).values
    scale = wmax / 127.0
    q = torch.round(t / scale[:, None]).to(torch.int8)
    return q.reshape(w.shape).numpy(), scale.reshape(w.shape[0], -1).numpy().astype(np.float32)


def mxfp4_q8(blocks, scales):
    """MXFP4 (rows, G, 16) u8 + (rows, G) u8 -> exact Q8_0 int8 (rows, G*32), scales (rows, G)."""
    lo, hi = FP4[blocks & 0x0F], FP4[blocks >> 4]
    q = np.stack([lo, hi], axis=-1).reshape(blocks.shape[0], -1)       # element 2j = lo, 2j+1 = hi
    sc = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 128).astype(np.float32)
    return q, sc


class Ckpt:
    def __init__(self, path):
        from safetensors import safe_open
        idx = json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"]
        self.files = {k: f"{path}/{v}" for k, v in idx.items()}
        self.h = {}

    def get(self, name, sl=None):
        from safetensors import safe_open
        f = self.files[name]
        if f not in self.h:
            self.h[f] = safe_open(f, "pt")
        t = self.h[f].get_slice(name)
        t = t[sl] if sl is not None else t[:]
        import torch
        return t.float().numpy() if t.dtype in (torch.bfloat16, torch.float16, torch.float32) else t.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--cls", action="store_true")
    ap.add_argument("--windows", type=int, nargs="+", default=[128, 2048])
    ap.add_argument("--nseq", type=int, default=4)
    ap.add_argument("--ntok", type=int, default=17)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--experts", type=int, nargs="+", help="pack only these experts (gate 3 reduced image; "
                    "the binary stops if routing picks another)")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()

    cfg = json.load(open(f"{a.model}/config.json"))
    meta = json.load(open(f"{a.dump}/meta.json"))
    H, NH, NKV, HD = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    E, TOPK, I, V = cfg["num_local_experts"], cfg["experts_per_token"], cfg["intermediate_size"], cfg["vocab_size"]
    N, r = a.tp, a.rank
    ck = Ckpt(a.model)

    body = bytearray()
    entries = []

    def put(data):
        pad = (-(HDR + len(body))) % 256
        body.extend(b"\0" * pad)
        o = HDR + len(body)
        body.extend(data)
        return o

    def vec(kind, x, layer=0):
        x = np.ascontiguousarray(x, np.float32)
        entries.append((K[kind], layer, 1, x.size, put(x.tobytes()), x.nbytes, 0, 0, 0, 0, 0, 0))

    def mat(kind, q, sc, layer=0):
        rows, cols = q.shape
        rec, rbb = pack_q8(q, sc, 32)
        entries.append((K[kind], layer, rows, cols, 0, 0, 0, 0, put(rec), len(rec), rbb, 0))

    T = meta["T"]
    if a.cls:
        q, sc = q80(ck.get("lm_head.weight"))
        if N > 1:
            v0b, v1b = split_blocks((V + 31) // 32, N, r)
            v0, v1 = v0b * 32, min(v1b * 32, V)
            q, sc = q[v0:v1], sc[v0:v1]
        else:
            v0, v1 = 0, V
        mat("wcls", q, sc)
        cls_x = np.load(f"{a.dump}/cls_x.npy")                  # [P, n_cls_t, H]
        ct = meta["cls_t"]
        ntok = min(a.ntok, len(ct))
        vec("cls_x", cls_x[:a.nseq, :ntok])
        hdr_vals = dict(kind=1, layer=-1, sw=0, vocab=v1 - v0, nseq=a.nseq, ntok=ntok, wins=[], voff=v0)
    else:
        L = a.layer
        pre = f"model.layers.{L}."
        ltype = cfg["layer_types"][L]
        sw = cfg["sliding_window"] if ltype == "sliding_attention" else 0
        if NH % N or NKV % N:
            if not (N == 3 and NH == 64):
                sys.exit(f"--tp {N}: heads don't split")
        # head split (D6): N = 3 uses 24/24/16 q heads, 3/3/2 kv heads (8 q per kv)
        kv_split = [split_blocks(NKV, N, i) for i in range(N)]
        k0h, k1h = kv_split[r]
        q0h, q1h = k0h * (NH // NKV), k1h * (NH // NKV)
        q0, q1, k0, k1 = q0h * HD, q1h * HD, k0h * HD, k1h * HD
        g0b, g1b = split_blocks(I // 32, N, r)
        i0, i1 = g0b * 32, g1b * 32
        vec("rms_att", ck.get(pre + "input_layernorm.weight"))
        for nm, lo, hi in (("q", q0, q1), ("k", k0, k1), ("v", k0, k1)):
            w = ck.get(pre + f"self_attn.{nm}_proj.weight")[lo:hi]
            mat("w" + nm, *q80(w))
            vec("b" + nm, ck.get(pre + f"self_attn.{nm}_proj.bias")[lo:hi])
        mat("wo", *q80(ck.get(pre + "self_attn.o_proj.weight")[:, q0:q1]))
        bo = ck.get(pre + "self_attn.o_proj.bias")
        vec("bo", bo if r == 0 else np.zeros_like(bo))
        vec("sinks", ck.get(pre + "self_attn.sinks")[q0h:q1h])
        vec("rms_ffn", ck.get(pre + "post_attention_layernorm.weight"))
        mat("wr", *q80(ck.get(pre + "mlp.router.weight")))
        vec("br", ck.get(pre + "mlp.router.bias"))
        gub = ck.get(pre + "mlp.experts.gate_up_proj_blocks")       # [E, 2I, H/32, 16]
        gus = ck.get(pre + "mlp.experts.gate_up_proj_scales")
        gubias = ck.get(pre + "mlp.experts.gate_up_proj_bias")      # [E, 2I]
        dnb = ck.get(pre + "mlp.experts.down_proj_blocks")          # [E, H, I/32, 16]
        dns = ck.get(pre + "mlp.experts.down_proj_scales")
        dnbias = ck.get(pre + "mlp.experts.down_proj_bias")
        rows = np.concatenate([np.arange(0, 2 * I, 2)[i0:i1], np.arange(1, 2 * I, 2)[i0:i1]])  # gate, then up
        for e in (a.experts if a.experts else range(E)):
            q, sc = mxfp4_q8(gub[e][rows], gus[e][rows])
            mat("gu", q, sc, e)
            vec("bgu", gubias[e][rows], e)
            q, sc = mxfp4_q8(dnb[e][:, g0b:g1b], dns[e][:, g0b:g1b])
            mat("dn", q, sc, e)
            vec("bdn", dnbias[e] if r == 0 else np.zeros(H, np.float32), e)
        from transformers import AutoConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        hc = AutoConfig.from_pretrained(a.model)
        inv_freq, attn_scale = ROPE_INIT_FUNCTIONS[hc.rope_parameters["rope_type"]](hc)
        vec("inv_freq", inv_freq.numpy())
        ids = np.load(f"{a.dump}/route_ids.npy")[L]                # [P, T, k]
        cnt = np.bincount(ids.ravel(), minlength=E)
        order = sorted(range(E), key=lambda e: (-cnt[e], e))
        entries.append((K["expert_order"], 0, 1, E, put(np.array(order, np.int32).tobytes()), 4 * E, 0, 0, 0, 0, 0, 0))
        x_in = np.load(f"{a.dump}/L{L}_x_in.npy", mmap_mode="r")
        kd = np.load(f"{a.dump}/L{L}_k.npy", mmap_mode="r")
        vd = np.load(f"{a.dump}/L{L}_v.npy", mmap_mode="r")
        for w, p0 in enumerate(a.windows):
            assert p0 + a.ntok <= T, (p0, a.ntok, T)
            vec("x_in", x_in[:a.nseq, p0:p0 + a.ntok], w)
            vec("k_dump", kd[:a.nseq, :p0, k0:k1], w)
            vec("v_dump", vd[:a.nseq, :p0, k0:k1], w)
        hdr_vals = dict(kind=0, layer=L, sw=sw, vocab=V, nseq=a.nseq, ntok=a.ntok, wins=a.windows, voff=0,
                        attn_scale=attn_scale, nh=q1h - q0h, nkv=k1h - k0h, inter=i1 - i0,
                        qoff=q0h, kvoff=k0h, ioff=i0, order=order, counts=cnt.tolist())

    hv = hdr_vals
    wins = hv["wins"] + [0] * (4 - len(hv["wins"]))
    hdr = HDR_FMT.pack(MAGIC, VERSION, hv["kind"], hv["layer"], hv["sw"], H, hv.get("nh", NH), hv.get("nkv", NKV),
                       HD, E, TOPK, hv.get("inter", I), hv["vocab"], 32,
                       cfg["rms_norm_eps"], cfg["swiglu_limit"], 1.702, hv.get("attn_scale", 1.0),
                       len(entries), hv["nseq"], hv["ntok"], len(hv["wins"]), *wins,
                       N, r, hv.get("qoff", 0), hv.get("kvoff", 0), hv.get("ioff", 0), hv["voff"], *([0] * 16))
    hdr += b"".join(ENTRY2.pack(*e) for e in entries)
    assert len(hdr) <= HDR, "header too small"
    hdr += b"\0" * (HDR - len(hdr))
    with open(a.o, "wb") as f:
        f.write(hdr); f.write(body); f.write(b"\0" * (-len(body) % 64))
    info = dict(out=a.o, bytes=HDR + len(body), tensors=len(entries), **{k: v for k, v in hv.items()})
    json.dump(info, open(a.o + ".json", "w"), indent=1)
    print(f"{a.o}: {HDR + len(body)} bytes, {len(entries)} tensors" +
          ("" if a.cls else f", layer {hv['layer']} {'sliding' if hv['sw'] else 'full'}, top experts {hv['order'][:6]}"))


if __name__ == "__main__":
    main()
