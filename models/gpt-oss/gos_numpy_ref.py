#!/usr/bin/env python3
"""Error attribution for M6 gate 1: a NumPy (fp64) GPT-OSS layer with optional
Q8_0 weights (--qw) and Q8_0 activations (--qx), on dumped tokens, vs HF.
qw=0 qx=0 checks the layer semantics (expect ~1e-6); qw=1 qx=1 is what the C
reference computes; the two in between split the error between weights and
activations.
  gos_numpy_ref.py --model models/gpt-oss-20b --dump models/dumps/20b --layer 13 --pos 2048 --ntok 17 --nseq 4
"""
import argparse, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_gptoss import Ckpt, q80, mxfp4_q8


def deq(q, sc):
    return (q.astype(np.float64).reshape(q.shape[0], -1, 32) * sc[:, :, None]).reshape(q.shape)


def qx(x):
    """llm-bm k_quantize_q8: per 32-group scale max|x|/127, round half away."""
    g = x.reshape(-1, 32)
    s = np.abs(g).max(1, keepdims=True) / 127.0
    q = np.trunc(g / np.where(s == 0, 1, s) + np.copysign(0.5, g))
    return (q * s).reshape(x.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dump", required=True)
    ap.add_argument("--layer", type=int, required=True); ap.add_argument("--pos", type=int, default=2048)
    ap.add_argument("--ntok", type=int, default=17); ap.add_argument("--nseq", type=int, default=4)
    ap.add_argument("--cmp", help="C output (gptoss -O, [ntok][nseq][H] f32): compare with qw=1 qx=1 per token")
    a = ap.parse_args()
    cfg = json.load(open(f"{a.model}/config.json"))
    ck = Ckpt(a.model); L = a.layer; pre = f"model.layers.{L}."
    H, NH, NKV, HD, E, I = 2880, 64, 8, 64, cfg["num_local_experts"], 2880
    sw = cfg["sliding_window"] if cfg["layer_types"][L] == "sliding_attention" else 0
    W = {}
    for n in "qkvo":
        W[n] = ck.get(pre + f"self_attn.{n}_proj.weight").astype(np.float64)
        W["b" + n] = ck.get(pre + f"self_attn.{n}_proj.bias").astype(np.float64)
    W["r"] = ck.get(pre + "mlp.router.weight").astype(np.float64); W["br"] = ck.get(pre + "mlp.router.bias").astype(np.float64)
    W["Wq8"] = {n: deq(*q80(W[n].astype(np.float32))) for n in ("q", "k", "v", "o", "r")}
    n1 = ck.get(pre + "input_layernorm.weight").astype(np.float64); n2 = ck.get(pre + "post_attention_layernorm.weight").astype(np.float64)
    sinks = ck.get(pre + "self_attn.sinks").astype(np.float64)
    gub = ck.get(pre + "mlp.experts.gate_up_proj_blocks"); gus = ck.get(pre + "mlp.experts.gate_up_proj_scales")
    gubias = ck.get(pre + "mlp.experts.gate_up_proj_bias").astype(np.float64)
    dnb = ck.get(pre + "mlp.experts.down_proj_blocks"); dns = ck.get(pre + "mlp.experts.down_proj_scales")
    dnbias = ck.get(pre + "mlp.experts.down_proj_bias").astype(np.float64)
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    hc = AutoConfig.from_pretrained(a.model)
    inv_freq, sc = ROPE_INIT_FUNCTIONS[hc.rope_parameters["rope_type"]](hc)
    inv_freq = inv_freq.numpy().astype(np.float64)
    x_in = np.load(f"{a.dump}/L{L}_x_in.npy", mmap_mode="r"); x_out = np.load(f"{a.dump}/L{L}_x_out.npy", mmap_mode="r")
    Kd = np.load(f"{a.dump}/L{L}_k.npy", mmap_mode="r"); Vd = np.load(f"{a.dump}/L{L}_v.npy", mmap_mode="r")
    rid = np.load(f"{a.dump}/route_ids.npy")[L]
    experts = {}

    def expert(e):
        if e not in experts:
            rows = np.concatenate([np.arange(0, 2 * I, 2), np.arange(1, 2 * I, 2)])
            experts[e] = (deq(*mxfp4_q8(gub[e][rows], gus[e][rows])), gubias[e][rows], deq(*mxfp4_q8(dnb[e], dns[e])), dnbias[e])
        return experts[e]

    def rms(x, w): return w * (x / np.sqrt((x * x).mean() + 1e-5))

    def rope(x, pos):
        f = pos * inv_freq; c, s = np.cos(f) * sc, np.sin(f) * sc
        x = x.reshape(-1, HD); x1, x2 = x[:, :32], x[:, 32:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], 1).reshape(-1)

    def layer(b, pos, qw, qa):
        Q = (lambda v: qx(v)) if qa else (lambda v: v)
        Wm = (lambda n: W["Wq8"][n]) if qw else (lambda n: W[n])
        x = np.asarray(x_in[b, pos], np.float64)
        h = Q(rms(x, n1))
        q = rope(Wm("q") @ h + W["bq"], pos); k = rope(Wm("k") @ h + W["bk"], pos); v = Wm("v") @ h + W["bv"]
        t0 = max(0, pos - sw + 1) if sw else 0
        Ks = np.asarray(Kd[b, t0:pos], np.float64); Vs = np.asarray(Vd[b, t0:pos], np.float64)
        Ks = np.vstack([Ks, k]); Vs = np.vstack([Vs, v])
        att = np.zeros(NH * HD)
        for hh in range(NH):
            kv = hh // 8
            s_ = Ks[:, kv * HD:(kv + 1) * HD] @ q[hh * HD:(hh + 1) * HD] * 0.125
            z = np.append(s_, sinks[hh]); p = np.exp(z - z.max()); p /= p.sum()
            att[hh * HD:(hh + 1) * HD] = p[:-1] @ Vs[:, kv * HD:(kv + 1) * HD]
        x = x + Wm("o") @ Q(att) + W["bo"]
        h = Q(rms(x, n2))
        lg = Wm("r") @ h + W["br"]
        ids = np.argsort(-lg, kind="stable")[:4]; g = np.exp(lg[ids] - lg[ids].max()); g /= g.sum()
        moe = np.zeros(H)
        for e, gw in sorted(zip(ids, g)):
            gu, bgu, dn, bdn = expert(e)
            z = gu @ h + bgu; gt, up = np.minimum(z[:I], 7), np.clip(z[I:], -7, 7)
            act = (up + 1) * gt / (1 + np.exp(-1.702 * gt))
            moe += (dn @ Q(act) + bdn) * gw
        return x + moe, set(ids.tolist())

    if a.cmp:
        c = np.fromfile(a.cmp, np.float32).reshape(a.ntok, a.nseq, -1)
        for i in range(a.ntok):
            for b in range(a.nseq):
                o, ids = layer(b, a.pos + i, 1, 1)
                d = np.linalg.norm(c[i, b] - o) / np.linalg.norm(o)
                print(f"CMP b={b} pos={a.pos + i} C-vs-q8numpy {d:.2e} hf_ids {sorted(rid[b, a.pos + i].tolist())} q8_ids {sorted(ids)}")
        return
    for qw, qa in ((0, 0), (1, 0), (0, 1), (1, 1)):
        rel, agr = [], 0
        for i in range(a.ntok):
            for b in range(a.nseq):
                o, ids = layer(b, a.pos + i, qw, qa)
                hf = np.asarray(x_out[b, a.pos + i], np.float64)
                rel.append(np.linalg.norm(o - hf) / np.linalg.norm(hf)); agr += ids == set(rid[b, a.pos + i].tolist())
        print(f"L{L} pos0={a.pos} qw={qw} qx={qa}: rel err max {max(rel):.2e} mean {np.mean(rel):.2e} top-k agree {agr}/{len(rel)}", flush=True)


if __name__ == "__main__":
    main()
