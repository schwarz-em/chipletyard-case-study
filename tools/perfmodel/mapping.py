"""Map a decode step onto N chiplets: TP (Megatron or column-parallel) or PP,
plus weight / KV placement for a per-chiplet SRAM capacity.

Output is a Plan: per-chiplet Programs (lists of Task / Coll items) executed as
sequential Segments. TP is SPMD, so one Program stands for every chiplet: it is
built for the chiplet with the largest share (uneven splits are reported as
imbalance). PP runs its stages one after another (B=1 has no pipelining).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .workload import Op, Workload


# --------------------------------------------------------------------- program items
@dataclass
class Task:
    op: Op
    loads: list = field(default_factory=list)    # [(bytes, src)] DMA'd into TCM before compute
    stores: list = field(default_factory=list)   # [(bytes, dst)] DMA'd out after compute
    chunked: bool = False   # loads are already one entry per staging chunk (no re-splitting)
    fence: bool = False     # loads may not start before the previous task's compute ends
                            # (llm-bm stage_gos.c: experts are posted after the router)


@dataclass
class Coll:
    name: str
    kind: str            # "allreduce" | "allgather" | "bcast" | "p2p" | "reduce"
    payload: int         # bytes of the full vector (all B)
    n: int               # participants
    steps: int
    step_bytes: int      # bytes each chiplet sends per step
    reduce_ops: int = 0  # fp adds done locally (all-reduce)


@dataclass
class Segment:
    name: str
    program: list
    warm: bool = False   # first staging buffers already filled (idle chiplet prefetched)


@dataclass
class Plan:
    mapping: str
    n: int
    segments: list
    shards: dict          # tensor shard name -> bytes on the (largest) chiplet
    placement: dict       # shard name -> resident fraction in SRAM
    kv_home: str          # "sp" | "hbm"
    kv_bytes: int         # KV footprint per chiplet
    capacity: float
    notes: list = field(default_factory=list)
    imbalance: float = 1.0
    sram_used: float = 0.0


def ring_allreduce(name, payload, n):
    return Coll(name, "allreduce", payload, n, 2 * (n - 1), math.ceil(payload / n),
                reduce_ops=(n - 1) * math.ceil(payload / 4 / n))


def direct_allreduce(name, payload, n):
    # M5 implementation (llm-bm/src/tp.c): every chiplet pushes its partial to every
    # peer in one round (N <= 3: every pair has a link), then sums in rank order.
    return Coll(name, "allreduce", payload, n, 1, (n - 1) * payload,
                reduce_ops=(n - 1) * math.ceil(payload / 4))


def direct_reduce(name, payload, n):
    # (value, index) top-1 exchange, all-to-all in one round (tp.c tp_argmax)
    return Coll(name, "reduce", payload, n, 1, (n - 1) * payload)


def ring_allgather(name, payload, n):
    return Coll(name, "allgather", payload, n, n - 1, math.ceil(payload / n))


def ring_bcast(name, payload, n):
    # pipelined ring broadcast of the full vector: n-1 hops
    return Coll(name, "bcast", payload, n, n - 1, payload)


def small_reduce(name, payload, n):
    # (value, index) argmax reduction: latency-bound, n-1 hops of a few bytes
    return Coll(name, "reduce", payload, n, n - 1, payload)


def p2p(name, payload):
    return Coll(name, "p2p", payload, 2, 1, payload)


def _ceil_to(x, a):
    return -(-x // a) * a


# --------------------------------------------------------------------- shard ops
def _scale(op: Op, f: float, **kw) -> Op:
    """Op with its per-step quantities scaled by f (a shard of the op)."""
    return replace(op, weight_bytes=round(op.weight_bytes * f), kv_read=round(op.kv_read * f),
                   kv_write=round(op.kv_write * f), int8_macs=round(op.int8_macs * f),
                   attn_macs=round(op.attn_macs * f), fp_ops=round(op.fp_ops * f),
                   exps=round(op.exps * f), groups=round(op.groups * f),
                   act_bytes=round(op.act_bytes * f), **kw)


def tp_ops(wl: Workload, B: int, pos: int, n: int, scheme: str = "megatron", coll_algo: str = "ring"):
    """Ops for the largest-share chiplet under TP, with collectives inserted.

    coll_algo: "ring" (ring all-reduce, n-1 hop argmax) or "direct" (one-round push
    to every peer, as llm-bm/src/tp.c implements for N <= 3).
    Returns (items, notes, imbalance). items is a list of Op | Coll.
    """
    allreduce = direct_allreduce if coll_algo == "direct" else ring_allreduce
    argmax_reduce = direct_reduce if coll_algo == "direct" else small_reduce
    c = wl.cfg
    d, h, hs, gs, V = c.dim, c.hidden, c.head_size, c.gs, c.vocab
    notes = []
    if n == 1:
        return list(wl.ops(B, pos)), notes, 1.0
    hp = math.ceil(c.heads / n)
    kvp = math.ceil(c.kv_heads / n)
    fh, fkv = hp / c.heads, kvp / c.kv_heads
    hid_p = _ceil_to(math.ceil(h / n), gs)            # GS-aligned hidden slice
    fhid = hid_p / h
    # classifier rows split in 32-row blocks (tools/pack_blob.py --tp): largest share
    vp = min(math.ceil(math.ceil(V / 32) / n) * 32, V)
    fv = vp / V
    imb = max(fh * n, fhid * n, fv * n)
    if hp * n != c.heads:
        notes.append(f"heads {c.heads} not divisible by N={n}: largest chiplet gets {hp} heads")
    att_cols = hp * hs
    if scheme == "megatron" and att_cols % gs:
        notes.append(f"wo input slice {att_cols} (= {hp} heads x {hs}) not GS={gs}-aligned: "
                     f"costed as {_ceil_to(att_cols, gs)} (needs a cross-chiplet fix-up in hardware)")
        att_cols = _ceil_to(att_cols, gs)
    fatt = att_cols / d

    out = []
    for op in wl.ops(B, pos):
        t = op.tensor.split(".")[-1] if op.tensor else None
        nm = op.name.split(".")[-1]
        if op.kind == "matmul":
            if t in ("wq",):
                out.append(_scale(op, fh, rows=hp * hs))
            elif t in ("wk", "wv"):
                out.append(_scale(op, fkv, rows=kvp * hs))
            elif t == "wo":
                if scheme == "megatron":
                    out.append(_scale(op, fatt, cols=att_cols))
                    out.append(allreduce(op.name + ".ar", d * 4 * B, n))
                else:
                    out.append(_scale(op, math.ceil(d / n) / d, rows=math.ceil(d / n)))
                    out.append(ring_allgather(op.name + ".ag_out", d * 4 * B, n))
            elif t in ("w1", "w3"):
                out.append(_scale(op, fhid, rows=hid_p))
            elif t == "w2":
                if scheme == "megatron":
                    out.append(_scale(op, fhid, cols=hid_p))
                    out.append(allreduce(op.name + ".ar", d * 4 * B, n))
                else:
                    out.append(_scale(op, math.ceil(d / n) / d, rows=math.ceil(d / n)))
                    out.append(ring_allgather(op.name + ".ag_out", d * 4 * B, n))
            elif op.name == "cls":
                out.append(_scale(op, fv, rows=vp))
                out.append(argmax_reduce("cls.argmax", 8 * B, n))
            else:
                raise AssertionError(op.name)
        elif op.kind == "attn":
            out.append(_scale(op, fh, extra=dict(op.extra, kv_frac=fkv)))
            out[-1].kv_read = round(op.kv_read * fkv)
            out[-1].kv_write = round(op.kv_write * fkv)
        elif nm == "rope":
            out.append(_scale(op, (hp * hs + kvp * hs) / (d + c.kv_dim)))
        elif nm == "quant_wo":
            if scheme == "megatron":
                out.append(_scale(op, fatt))
            else:   # gather the attention output (heads are split), quantize it whole
                out.append(ring_allgather(f"L{op.layer}.attn.ag", d * 4 * B, n))
                out.append(op)
        elif nm in ("swiglu",):
            out.append(_scale(op, fhid))
        elif nm == "quant_w2":
            if scheme == "megatron":
                out.append(_scale(op, fhid))
            else:
                out.append(ring_allgather(f"L{op.layer}.hb.ag", h * 4 * B, n))
                out.append(op)
        else:
            out.append(op)   # replicated: embed, rmsnorm, quant on full x, residuals
    return out, notes, imb


# --------------------------------------------------------------------- placement
POLICIES = ("cls_first", "last_layers_first", "small_first", "uniform")


def place(shards: list[tuple[str, int, int]], capacity: float, policy: str,
          kv_bytes: int, kv_policy: str = "after_weights"):
    """Decide SRAM residency.

    shards: [(name, bytes, compute_index)] for this chiplet.
    Returns (fraction resident per shard, kv_home, sram_used).
    Spilling is by whole shards in policy order, except that the last one is
    split by rows so the capacity is used exactly ("uniform" spills the same
    fraction of every shard).
    """
    total = sum(b for _, b, _ in shards)
    cap = capacity
    kv_home = "hbm"
    if kv_policy == "sram_first" and kv_bytes <= cap:
        kv_home, cap = "sp", cap - kv_bytes
    frac = {nm: 1.0 for nm, _, _ in shards}
    if total > cap:
        need = total - cap      # bytes to spill
        if policy == "uniform":
            f = cap / total if total else 1.0
            frac = {nm: f for nm, _, _ in shards}
        else:
            if policy == "cls_first":
                order = sorted(shards, key=lambda s: (s[0] != "cls", -s[2]))
            elif policy == "last_layers_first":
                order = sorted(shards, key=lambda s: (s[0] == "cls", -s[2]))
            elif policy == "small_first":
                order = sorted(shards, key=lambda s: (s[1], -s[2]))
            else:
                raise ValueError(policy)
            for nm, b, _ in order:
                if need <= 0:
                    break
                take = min(b, need)
                frac[nm] = 1.0 - take / b if b else 0.0
                need -= take
    used = sum(b * frac[nm] for nm, b, _ in shards)
    if kv_policy == "after_weights" and kv_bytes <= cap - used:
        kv_home = "sp"
        used += kv_bytes
    elif kv_policy == "sram_first" and kv_home == "sp":
        used += kv_bytes
    return frac, kv_home, used


# --------------------------------------------------------------------- build plans
# KV cache access (plans/M4.md S5): "direct" = attention reads/writes K and V in
# place (scratchpad or HBM through the coherent path), as llm-bm M4 does; tagged
# "spd"/"hbmd": compute-path traffic, not DMA. "dma" = staged like weights (M1 D2).
KV_PATH = "direct"


def _tasks(items, frac: dict, kv_home: str, resident_path: str = "tcm"):
    """Turn ops into Tasks with DMA loads/stores according to placement.

    resident_path "tcm" (D2 decision): resident weights are DMA'd scratchpad -> TCM.
    "direct" (path A, sensitivity only): Saturn reads resident weights straight
    from the scratchpad; those bytes are tagged "spd" and bound compute instead
    of occupying the DMA engine.
    """
    sp_tag = "sp" if resident_path == "tcm" else "spd"
    prog = []
    for it in items:
        if isinstance(it, Coll):
            prog.append(it)
            continue
        op = it
        loads, stores = [], []
        if op.kind == "embed":
            loads.append((op.weight_bytes, "hbm"))      # replica of the embedding table in HBM
        elif op.weight_bytes:
            f = frac.get(_shard_name(op), 1.0)
            if f > 0:
                loads.append((op.weight_bytes * f, sp_tag))
            if f < 1:
                loads.append((op.weight_bytes * (1 - f), "hbm"))
        kv_tag = kv_home if KV_PATH == "dma" else {"sp": "spd", "hbm": "hbmd"}[kv_home]
        if op.kv_read:
            loads.append((op.kv_read, kv_tag))
        if op.kv_write:
            stores.append((op.kv_write, kv_tag))
        prog.append(Task(op, loads, stores))
    return prog


def _shard_name(op: Op) -> str:
    return "cls" if op.kind == "matmul" and op.name == "cls" else op.tensor


def _shards(items) -> list[tuple[str, int, int]]:
    out = []
    for i, it in enumerate(items):
        if isinstance(it, Op) and it.weight_bytes and it.kind != "embed":
            out.append((_shard_name(it), it.weight_bytes, i))
    return out


def kv_footprint(wl: Workload, B: int, ctx: int, kv_frac: float = 1.0, layers=None) -> int:
    c = wl.cfg
    L = c.layers if layers is None else layers
    return round(2 * L * B * ctx * c.kv_dim * 4 * kv_frac)


def build(wl: Workload, B: int, pos: int, n: int, capacity: float, mapping: str = "tp",
          scheme: str = "megatron", policy: str = "uniform", kv_policy: str = "after_weights",
          cls_mode: str = "split", include_cls: bool = True, resident_path: str = "tcm",
          coll_algo: str = "ring") -> Plan:
    """capacity: SRAM bytes per chiplet available for weights (+KV)."""
    c = wl.cfg
    ctx = pos + 1
    if mapping == "tp":
        items, notes, imb = tp_ops(wl, B, pos, n, scheme, coll_algo)
        if not include_cls:
            items = [it for it in items if not (isinstance(it, Op) and it.name == "cls")
                     and not (isinstance(it, Coll) and it.name == "cls.argmax")]
        sh = _shards(items)
        kvp = math.ceil(c.kv_heads / n) / c.kv_heads if n > 1 else 1.0
        kvb = kv_footprint(wl, B, ctx, kvp)
        frac, kv_home, used = place(sh, capacity, policy, kvb, kv_policy)
        prog = _tasks(items, frac, kv_home, resident_path)
        return Plan("tp-" + scheme, n, [Segment("tp", prog)], {s[0]: s[1] for s in sh}, frac,
                    kv_home, kvb, capacity, notes, imb, used)
    if mapping == "pp":
        if resident_path != "tcm":
            raise NotImplementedError("path A is modelled for TP only")
        return _build_pp(wl, B, pos, n, capacity, policy, kv_policy, cls_mode, include_cls)
    raise ValueError(mapping)


def _build_pp(wl, B, pos, n, capacity, policy, kv_policy, cls_mode, include_cls):
    c = wl.cfg
    ctx = pos + 1
    per = math.ceil(c.layers / n)
    base, extra = divmod(c.layers, n)        # balanced: the first `extra` stages get one more
    bounds = [0]
    for s in range(n):
        bounds.append(bounds[-1] + base + (1 if s < extra else 0))
    stages = [list(range(bounds[s], bounds[s + 1])) for s in range(n)]
    notes = []
    if c.layers % n:
        notes.append(f"layers {c.layers} not divisible by N={n}: stages {[len(s) for s in stages]}")
    ops = wl.ops(B, pos)
    segs, all_shards, all_frac = [], {}, {}
    kv_home_any, used_max = "sp", 0.0
    x_bytes = c.dim * 4 * B
    cls_ops = [o for o in ops if o.layer == -1 and o.kind != "embed"]   # rms_final, quant_cls, cls
    for s, layers in enumerate(stages):
        items = [o for o in ops if o.layer in layers]
        if s == 0:
            items = [ops[0]] + items
        cls_here = []
        if include_cls:
            if cls_mode == "last" and s == n - 1:
                cls_here = cls_ops
            elif cls_mode == "split":
                vp = math.ceil(c.vocab / n)
                cls_here = [_scale(cls_ops[-1], vp / c.vocab, rows=vp)]
        place_items = items + cls_here
        sh = _shards(place_items)
        kvb = kv_footprint(wl, B, ctx, layers=len(layers))
        frac, kv_home, used = place(sh, capacity, policy, kvb, kv_policy)
        all_shards.update({f"s{s}:{k}": v for k, v in dict((x[0], x[1]) for x in sh).items()})
        all_frac.update({f"s{s}:{k}": v for k, v in frac.items()})
        if kv_home == "hbm":
            kv_home_any = "hbm"
        used_max = max(used_max, used)
        prog = _tasks(items, frac, kv_home)
        if s < n - 1:
            prog.append(p2p(f"s{s}->s{s + 1}", x_bytes))
        if cls_mode == "last" and s == n - 1 and include_cls:
            prog += _tasks(cls_ops, frac, kv_home)
        segs.append(Segment(f"stage{s}", prog, warm=(n > 1)))
        if cls_mode == "split" and s == 0 and include_cls:
            cls_frac = frac.get("cls", 1.0)
    if include_cls and cls_mode == "split":
        # last stage does rms_final + quant, broadcasts x, every chiplet runs its
        # vocab shard (in parallel; the program is any one chiplet's), argmax-reduce
        vp = math.ceil(c.vocab / n)
        prog = _tasks(cls_ops[:2], {}, "sp")
        if n > 1:
            prog.append(ring_bcast("cls.bcast", x_bytes, n))
        prog += _tasks([_scale(cls_ops[-1], vp / c.vocab, rows=vp)], {"cls": cls_frac}, "sp")
        if n > 1:
            prog.append(small_reduce("cls.argmax", 8 * B, n))
        segs.append(Segment("cls", prog, warm=(n > 1)))
    return Plan("pp-" + cls_mode, n, segs, all_shards, all_frac, kv_home_any,
                kv_footprint(wl, B, ctx, layers=per), capacity, notes, 1.0, used_max)
