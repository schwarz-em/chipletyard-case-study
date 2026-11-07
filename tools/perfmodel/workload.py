"""Decode-step workload of llm-bm, as a list of ops in forward() order.

Every op is labelled with the llm-bm PHASE it belongs to, so model output and
FireSim PHASE lines compare one-to-one. Byte and MAC counts follow
tools/workload_stats.py exactly (gate 1 checks this).

Two constructors:
  from_blob(path)      reads the LBM1 header (tensor byte counts from the blob)
  from_config(...)     derives the same tensors from the model shape alone,
                       for extrapolation (e.g. Llama-2-7B)
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

KINDS = ["rms_att", "wq", "wk", "wv", "wo", "rms_ffn", "w1", "w3", "w2", "rms_final", "tok_emb", "wcls"]
MATS = ("wq", "wk", "wv", "wo", "w1", "w3", "w2")
HDR_BYTES = 16384


@dataclass(frozen=True)
class Config:
    dim: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    seq_len: int
    gs: int
    shared: bool = True

    @property
    def head_size(self):
        return self.dim // self.heads

    @property
    def kv_dim(self):
        return self.kv_heads * self.head_size


@dataclass(frozen=True)
class Tensor:
    name: str        # "L3.wq", "cls", "rms_final", ...
    kind: str        # one of KINDS
    layer: int       # -1 for non-layer tensors
    rows: int        # output dimension for matrices (number of length-cols rows)
    cols: int        # input dimension for matrices; length for fp32 vectors
    bytes: int       # int8 values + fp32 scales (matrices) or fp32 data (vectors)


@dataclass
class Op:
    """One kernel call (or a group that runs as one phase) for all B sequences."""
    name: str
    phase: str               # llm-bm phase name
    kind: str                # "matmul" | "attn" | "vec" | "embed"
    layer: int
    tensor: str | None = None    # weight tensor read (matmul / vec weights)
    rows: int = 0                # matmul: output rows; vec: vector length
    cols: int = 0                # matmul: input length
    weight_bytes: int = 0        # bytes of weights read this step (whole tensor)
    kv_read: int = 0
    kv_write: int = 0
    int8_macs: int = 0
    attn_macs: int = 0           # fp32 MACs (QK^T and AV)
    fp_ops: int = 0              # other fp32 element ops (norms, softmax arithmetic, ...)
    exps: int = 0                # expf calls (softmax, SiLU)
    groups: int = 0              # Q8_0 groups touched (matmul epilogue: rows*cols/gs*B)
    act_bytes: int = 0           # activation vector bytes produced (all B), for collectives
    extra: dict = field(default_factory=dict)


class Workload:
    def __init__(self, cfg: Config, tensors: list[Tensor]):
        self.cfg = cfg
        self.tensors = {t.name: t for t in tensors}
        self.tensor_list = tensors

    # ---------------------------------------------------------------- constructors
    @classmethod
    def from_blob(cls, path: str) -> "Workload":
        raw = open(path, "rb").read(HDR_BYTES)
        magic, ver, dim, hid, L, H, KV, V, S, gs, nt, shared = struct.unpack_from("<II7iiii", raw, 0)
        if magic != 0x314D424C:
            raise ValueError(f"{path}: not an LBM1 blob")
        off = struct.calcsize("<II7iiii")
        cfg = Config(dim, hid, L, H, KV, V, S, gs, bool(shared))
        tensors = []
        for i in range(nt):
            kind, layer, rows, cols, qo, qb, so, sb = struct.unpack_from("<8Q", raw, off + 64 * i)
            k = KINDS[kind]
            in_layer = k in MATS or k in ("rms_att", "rms_ffn")
            tensors.append(Tensor(_tname(k, layer), k, layer if in_layer else -1, rows, cols, qb + sb))
        return cls(cfg, tensors)

    @classmethod
    def from_config(cls, cfg: Config) -> "Workload":
        d, h, kv, V, gs = cfg.dim, cfg.hidden, cfg.kv_dim, cfg.vocab, cfg.gs
        if d % gs or h % gs:
            raise ValueError(f"gs={gs} must divide dim={d} and hidden={h}")

        def q8(rows, cols):
            return rows * cols + rows * cols // gs * 4

        tensors = []
        for l in range(cfg.layers):
            tensors += [
                Tensor(f"L{l}.rms_att", "rms_att", l, 1, d, d * 4),
                Tensor(f"L{l}.wq", "wq", l, d, d, q8(d, d)),
                Tensor(f"L{l}.wk", "wk", l, kv, d, q8(kv, d)),
                Tensor(f"L{l}.wv", "wv", l, kv, d, q8(kv, d)),
                Tensor(f"L{l}.wo", "wo", l, d, d, q8(d, d)),
                Tensor(f"L{l}.rms_ffn", "rms_ffn", l, 1, d, d * 4),
                Tensor(f"L{l}.w1", "w1", l, h, d, q8(h, d)),
                Tensor(f"L{l}.w3", "w3", l, h, d, q8(h, d)),
                Tensor(f"L{l}.w2", "w2", l, d, h, q8(d, h)),
            ]
        tensors.append(Tensor("rms_final", "rms_final", -1, 1, d, d * 4))
        tensors.append(Tensor("tok_emb", "tok_emb", -1, V, d, q8(V, d)))
        if not cfg.shared:
            tensors.append(Tensor("wcls", "wcls", -1, V, d, q8(V, d)))
        return cls(cfg, tensors)

    # ---------------------------------------------------------------- op list
    def cls_tensor(self) -> Tensor:
        return self.tensors["tok_emb"] if self.cfg.shared else self.tensors["wcls"]

    def ops(self, B: int, pos: int) -> list[Op]:
        """Ops of one decode step at position `pos` (0-based) for B sequences."""
        c, T = self.cfg, self.tensors
        d, h, kv, hs, gs = c.dim, c.hidden, c.kv_dim, c.head_size, c.gs
        ctx = pos + 1
        emb = T["tok_emb"]
        ops = [Op("embed", "embed", "embed", -1, tensor="tok_emb", rows=d,
                  weight_bytes=B * (d + d // gs * 4), act_bytes=B * d * 4)]

        def mm(name, t, l, phase):
            tt = T[t]
            return Op(name, phase, "matmul", l, tensor=t, rows=tt.rows, cols=tt.cols,
                      weight_bytes=tt.bytes, int8_macs=tt.rows * tt.cols * B,
                      groups=tt.rows * (tt.cols // gs) * B, act_bytes=tt.rows * B * 4)

        def vec(name, phase, l, n, fp_per_elem, tensor=None, exps_per_elem=0):
            wb = T[tensor].bytes if tensor else 0
            return Op(name, phase, "vec", l, tensor=tensor, rows=n, weight_bytes=wb,
                      fp_ops=fp_per_elem * n * B, exps=exps_per_elem * n * B, act_bytes=n * B * 4)

        for l in range(c.layers):
            p = f"L{l}."
            ops += [
                vec(p + "rms_att", "rmsnorm", l, d, 4, tensor=p + "rms_att"),
                vec(p + "quant_att", "quant", l, d, 3),
                mm(p + "wq", p + "wq", l, "qkv"),
                mm(p + "wk", p + "wk", l, "qkv"),
                mm(p + "wv", p + "wv", l, "qkv"),
                vec(p + "rope", "rope", l, d + kv, 6),
                Op(p + "attn", "attn", "attn", l, rows=d,
                   kv_read=2 * B * ctx * kv * 4, kv_write=2 * B * kv * 4,
                   attn_macs=2 * B * ctx * c.heads * hs,
                   fp_ops=B * c.heads * ctx * 3, exps=B * c.heads * ctx, act_bytes=B * d * 4,
                   extra={"ctx": ctx, "head_steps": B * c.heads * ctx}),
                vec(p + "quant_wo", "quant", l, d, 3),
                mm(p + "wo", p + "wo", l, "wo"),
                vec(p + "res_att", "eltwise", l, d, 1),
                vec(p + "rms_ffn", "rmsnorm", l, d, 4, tensor=p + "rms_ffn"),
                vec(p + "quant_ffn", "quant", l, d, 3),
                mm(p + "w1", p + "w1", l, "w13"),
                mm(p + "w3", p + "w3", l, "w13"),
                vec(p + "swiglu", "eltwise", l, h, 3, exps_per_elem=1),
                vec(p + "quant_w2", "quant", l, h, 3),
                mm(p + "w2", p + "w2", l, "w2"),
                vec(p + "res_ffn", "eltwise", l, d, 1),
            ]
        ops.append(vec("rms_final", "rmsnorm", -1, d, 4, tensor="rms_final"))
        ops.append(vec("quant_cls", "quant", -1, d, 3))
        ct = self.cls_tensor()
        ops.append(mm("cls", ct.name, -1, "cls"))
        return ops

    # ---------------------------------------------------------------- totals
    def totals(self, B: int, pos: int) -> dict:
        """Same quantities as tools/workload_stats.py's stats()."""
        ops = self.ops(B, pos)
        cls_name = self.cls_tensor().name
        w = sum(o.weight_bytes for o in ops)
        layer_w = sum(o.weight_bytes for o in ops if o.kind == "matmul" and o.layer >= 0)
        cls_b = sum(o.weight_bytes for o in ops if o.tensor == cls_name and o.kind == "matmul")
        kr = sum(o.kv_read for o in ops)
        kw = sum(o.kv_write for o in ops)
        return dict(B=B, ctx=pos + 1, weight_bytes=w, layer_weight_bytes=layer_w, cls_bytes=cls_b,
                    kv_read_bytes=kr, kv_write_bytes=kw, total_bytes=w + kr + kw,
                    int8_macs=sum(o.int8_macs for o in ops), attn_macs=sum(o.attn_macs for o in ops),
                    kv_cache_bytes=kr)


def _tname(kind, layer):
    if kind in MATS or kind in ("rms_att", "rms_ffn"):
        return f"L{layer}.{kind}"
    return kind


# Llama-2-7B for extrapolation (gs=32 so it matches the study's scheme).
LLAMA2_7B = Config(dim=4096, hidden=11008, layers=32, heads=32, kv_heads=32, vocab=32000,
                   seq_len=4096, gs=32, shared=False)
