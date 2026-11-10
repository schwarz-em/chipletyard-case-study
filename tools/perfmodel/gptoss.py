"""One GPT-OSS MoE layer's decode step, as the llm-bm `gptoss` binary runs it
(plans/M6.md S5; llm-bm/src/gptoss.c, gptoss_main.c, place.c, stage_gos.c).

What is mirrored exactly:
  - chunk geometry (place.c place_chunking, incl. the split along n), so packed
    bytes and DMA bytes equal the binary's `DMA` counters;
  - placement (place.c place_priority, gptoss_main.c -P): policy 0 = attention
    wq wk wv wo, then experts by descending pick count over all dumped tokens of
    the layer (ties by id), gate_up then down, then the router; policy 1 =
    experts first, then attention, then the router; resident at chunk granularity until C,
    stopping at the first chunk that doesn't fit;
  - op order (gptoss.c gos_layer) and the staging queue (stage_gos.c): hart 1
    streams every chunk (resident ones from the scratchpad, spilled ones from
    HBM) through the 2-slot TCM ring in compute order; the chosen experts are
    posted only after the router's top-k (Task.fence), the next step's prefix
    right after them (so each step starts with the ring full: warm);
  - routing: fixed = experts 0..k-1; uniform = the binary's xorshift64 (seed 1,
    one draw sequence across steps incl. the warm-up); model = the dumped HF
    router picks (route_ids.npy) of passages 0..B-1 at the timed tokens.

What is a cost model (params/gptoss_layer.yaml, all derived or assumed): the
attention head-step rate at head_dim 64, the KV read from DRAM, the small
ops (bias, axpy, rope, top-k). Matmul rates are the measured M4 table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mapping import Coll, Task, direct_allreduce, ring_allreduce
from .workload import Op

GS = 32
CHUNK_MAX = 48 * 1024
CHUNK_SPLIT_RB = 64 * 1024
CHUNK_P_MAX = 4


@dataclass(frozen=True)
class GosConfig:
    name: str
    layers: int
    experts: int
    hidden: int = 2880
    heads: int = 64
    kv_heads: int = 8
    head_dim: int = 64
    top_k: int = 4
    inter: int = 2880
    vocab: int = 201088
    window: int = 128

    @property
    def q_dim(self):
        return self.heads * self.head_dim

    @property
    def kv_dim(self):
        return self.kv_heads * self.head_dim

    def sliding(self, layer: int) -> bool:
        return layer % 2 == 0          # alternating, starting with sliding


GOS_20B = GosConfig("20b", 24, 32)
GOS_120B = GosConfig("120b", 36, 128)


# ------------------------------------------------------------------ chunking (place.c)
def rb_bytes(ng: int) -> int:
    """Packed bytes of one 32-row block of ng groups (blob.h BLOB_PK_RB_BYTES)."""
    return ng * 1024 + ((ng * 128 + 255) & ~255)


@dataclass(frozen=True)
class MatGeo:
    name: str
    d: int
    n: int
    P: int
    ns: int
    nsl: int
    chunks: tuple

    @property
    def bytes(self) -> int:
        return sum(self.chunks)

    def resident_bytes(self, r: int) -> int:
        return sum(self.chunks[:r])


def chunking(name: str, d: int, n: int) -> MatGeo:
    nb, ng = (d + 31) // 32, n // 32
    if rb_bytes(ng) <= CHUNK_SPLIT_RB:
        P, ns = max(1, min(CHUNK_P_MAX, CHUNK_MAX // rb_bytes(ng))), ng
    else:
        P, ns = min(nb, CHUNK_P_MAX), 1
        while ns < ng and P * rb_bytes(ns + 1) <= CHUNK_MAX:
            ns += 1
    nsl = -(-ng // ns)
    ch = []
    for c in range(-(-nb // P) * nsl):
        nbc = min(P, nb - (c // nsl) * P)
        ch.append(nbc * rb_bytes(min(ns, ng - (c % nsl) * ns)))
    return MatGeo(name, d, n, P, ns, nsl, tuple(ch))


def place_priority(mats: dict, order: list, cap: int) -> dict:
    """place.c place_priority: resident chunk count per matrix name."""
    res = {k: 0 for k in mats}
    used = 0
    for nm in order:
        g = mats[nm]
        while res[nm] < len(g.chunks):
            if used + g.chunks[res[nm]] > cap:
                return res
            used += g.chunks[res[nm]]
            res[nm] += 1
    return res


# ------------------------------------------------------------------ routing
def xorshift_uniform(E: int, K: int, B: int, steps: int, seed: int = 1) -> list:
    """gptoss.c route() ROUTE_UNIFORM: per step, per sequence, K distinct ids."""
    s = seed or 1
    M = (1 << 64) - 1
    out = []
    for _ in range(steps):
        step = []
        for _b in range(B):
            ids = []
            while len(ids) < K:
                s ^= (s << 13) & M
                s ^= s >> 7
                s ^= (s << 17) & M
                e = s % E
                if e not in ids:
                    ids.append(e)
            step.append(ids)
        out.append(step)
    return out


def route_steps(cfg: GosConfig, mode: str, B: int, steps: int, layer: int = None, pos0: int = None,
                route_ids=None, seed: int = 1) -> list:
    """Per step (all `steps`, incl. the warm-up step 0): per sequence, K expert ids."""
    K, E = cfg.top_k, cfg.experts
    if mode == "fixed":
        return [[list(range(K)) for _ in range(B)] for _ in range(steps)]
    if mode == "uniform":
        return xorshift_uniform(E, K, B, steps, seed)
    if mode == "model":
        r = np.asarray(route_ids)[layer]                   # [P, T, K]
        return [[[int(x) for x in r[b, pos0 + i]] for b in range(B)] for i in range(steps)]
    raise ValueError(mode)


def expected_union_uniform(E: int, K: int, B: int) -> float:
    """E[# distinct experts] when each of B sequences picks K distinct of E uniformly."""
    return E * (1 - (1 - K / E) ** B)


def p_used(cfg: GosConfig, mode: str, B: int, layer: int = None, route_ids=None) -> np.ndarray:
    """P(expert e is read in a step) for the analytic expected-bytes column.
    model: per-token pick probability p_e over all dumped tokens of the layer,
    union over B sequences assumed independent: 1 - (1 - p_e)^B."""
    E, K = cfg.experts, cfg.top_k
    if mode == "fixed":
        return np.array([1.0 if e < K else 0.0 for e in range(E)])
    if mode == "uniform":
        return np.full(E, 1 - (1 - K / E) ** B)
    if mode == "model":
        ids = np.asarray(route_ids)[layer]
        p = np.bincount(ids.ravel(), minlength=E) / (ids.shape[0] * ids.shape[1])
        return 1 - (1 - p) ** B
    raise ValueError(mode)


def expert_order(cfg: GosConfig, layer: int, route_ids) -> list:
    """pack_gptoss.py: experts by descending pick count over all dumped tokens, ties by id."""
    cnt = np.bincount(np.asarray(route_ids)[layer].ravel(), minlength=cfg.experts)
    return sorted(range(cfg.experts), key=lambda e: (-cnt[e], e))


# ------------------------------------------------------------------ the layer
def _vec(name, phase, layer, n, B, fixed=0.0):
    # compute_cycles charges rows * B * vec_elem_cycles[key in name]
    return Op(name, phase, "vec", layer, rows=n, extra={"fixed_cycles": fixed} if fixed else {})


def _mm_task(name, phase, layer, g: MatGeo, r: int, B: int, fence=False) -> Task:
    op = Op(name, phase, "matmul", layer, tensor=g.name, rows=g.d, cols=g.n, weight_bytes=g.bytes,
            int8_macs=g.d * g.n * B, groups=g.d * (g.n // GS) * B, act_bytes=g.d * B * 4,
            extra={"P": g.P})
    loads = [(b, "sp") for b in g.chunks[:r]] + [(b, "hbm") for b in g.chunks[r:]]
    return Task(op, loads, chunked=True, fence=fence)


@dataclass
class StepCost:
    cycles: float
    phases: dict
    compute: float
    dma: float
    sp_bytes: int
    hbm_bytes: int
    kv_bytes: int
    experts: int
    extra: dict = field(default_factory=dict)


def split_blocks(n: int, N: int, r: int) -> tuple:
    """tools/pack_blob.py: rank r's [start, end) of n items (the first n % N get one more)."""
    base, extra = divmod(n, N)
    start = r * base + min(r, extra)
    return start, start + base + (1 if r < extra else 0)


class GosLayer:
    """Matrices of one layer (binary ids: wq wk wv wo wr gu0 dn0 gu1 dn1 ...).

    tp > 1: rank `rank`'s shard as pack_gptoss.py --tp writes it (D6): KV heads
    split_blocks(8, N) with their 8 q heads each, expert intermediate
    split_blocks(90 groups, N); router replicated; all-reduces of the hidden
    vector after wo and after the MoE sum (replace the two residual adds)."""

    def __init__(self, cfg: GosConfig, layer: int, tp: int = 1, rank: int = 0):
        self.cfg, self.layer, self.tp, self.rank = cfg, layer, tp, rank
        H = cfg.hidden
        k0, k1 = split_blocks(cfg.kv_heads, tp, rank)
        g0, g1 = split_blocks(cfg.inter // GS, tp, rank)
        self.kvh = k1 - k0
        self.nh = self.kvh * (cfg.heads // cfg.kv_heads)
        self.qd, self.kvd = self.nh * cfg.head_dim, self.kvh * cfg.head_dim
        self.inter = I = (g1 - g0) * GS
        m = {"wq": chunking("wq", self.qd, H), "wk": chunking("wk", self.kvd, H),
             "wv": chunking("wv", self.kvd, H), "wo": chunking("wo", H, self.qd),
             "wr": chunking("wr", cfg.experts, H)}
        gu, dn = chunking("gu", 2 * I, H), chunking("dn", H, I)
        for e in range(cfg.experts):
            m[f"gu{e}"] = MatGeo(f"gu{e}", gu.d, gu.n, gu.P, gu.ns, gu.nsl, gu.chunks)
            m[f"dn{e}"] = MatGeo(f"dn{e}", dn.d, dn.n, dn.P, dn.ns, dn.nsl, dn.chunks)
        self.mats = m

    ATTN = ("wq", "wk", "wv", "wo")

    def attn_bytes(self) -> int:
        return sum(self.mats[k].bytes for k in self.ATTN)

    def expert_bytes(self) -> int:
        return self.mats["gu0"].bytes + self.mats["dn0"].bytes

    def total_bytes(self) -> int:
        return sum(g.bytes for g in self.mats.values())

    def priority(self, order: list, policy: int = 0) -> list:
        """gptoss_main.c -P: 0 = attention first (D4), 1 = experts first."""
        ex = [f"{p}{e}" for e in order for p in ("gu", "dn")]
        if policy == 0:
            return list(self.ATTN) + ex + ["wr"]
        if policy == 1:
            return ex + list(self.ATTN) + ["wr"]
        raise ValueError(policy)

    def place(self, cap: int, order: list, policy: int = 0) -> dict:
        return place_priority(self.mats, self.priority(order, policy), cap)

    def spilled(self, res: dict, nm: str) -> int:
        g = self.mats[nm]
        return g.bytes - g.resident_bytes(res[nm])

    def expected_bytes(self, res: dict, pu) -> tuple:
        """(sp, hbm) bytes per step in expectation: attention + router always,
        expert e with probability pu[e]."""
        hbm = sum(self.spilled(res, k) for k in self.ATTN + ("wr",))
        sp = sum(self.mats[k].resident_bytes(res[k]) for k in self.ATTN + ("wr",))
        for e in range(self.cfg.experts):
            for p in ("gu", "dn"):
                nm = f"{p}{e}"
                hbm += pu[e] * self.spilled(res, nm)
                sp += pu[e] * self.mats[nm].resident_bytes(res[nm])
        return sp, hbm

    def program(self, B: int, pos: int, ids: list, res: dict, only: int = 0) -> list:
        """Tasks of one gos_layer() call at position pos; ids[b] = K expert ids
        of sequence b. only: 0 whole layer, 1 attention only, 2 router + the
        lowest chosen expert (gate 3)."""
        c, l = self.cfg, self.layer
        H, I, QD, KVD = c.hidden, self.inter, self.qd, self.kvd
        M = self.mats
        tp = self.tp

        def allreduce(name):
            # tp.c: direct push to every peer (N <= 3), ring (TP_RING) for N = 4
            f = direct_allreduce if tp <= 3 else ring_allreduce
            return f(name, H * B * 4, tp)
        T = []

        def v(*a, **k):
            T.append(Task(_vec(*a, **k)))

        if only != 2:
            ctx = min(pos + 1, c.window) if c.sliding(l) else pos + 1
            v("rms_att", "rmsnorm", l, H, B)
            v("quant_att", "quant", l, H, B)
            for k in ("wq", "wk", "wv"):
                T.append(_mm_task(k, "qkv", l, M[k], res[k], B))
            v("bias_qkv", "eltwise", l, QD + 2 * KVD, B)
            v("rope", "rope", l, QD + KVD, B)
            kv_rd = 2 * B * ctx * KVD * 4
            att = Op("attn", "attn", "attn", l, rows=QD, kv_read=kv_rd, kv_write=2 * B * KVD * 4,
                     attn_macs=2 * B * ctx * self.nh * c.head_dim,
                     extra={"ctx": ctx, "head_steps": B * self.nh * ctx})
            T.append(Task(att, [(kv_rd, "hbmd")], [(2 * B * KVD * 4, "hbmd")]))
            v("quant_wo", "quant", l, QD, B)
            T.append(_mm_task("wo", "wo", l, M["wo"], res["wo"], B))
            v("bias_o", "eltwise", l, H, B)
            if tp > 1:
                T.append(allreduce("ar_att"))
            else:
                v("res_att", "eltwise", l, H, B)
            if only == 1:
                return T
        v("rms_ffn", "rmsnorm", l, H, B)
        v("quant_ffn", "quant", l, H, B)
        T.append(_mm_task("wr", "embed", l, M["wr"], res["wr"], B))
        v("bias_r", "embed", l, c.experts, B)
        v("topk", "embed", l, c.experts, B)
        used = sorted({e for s in ids for e in s})
        if only == 2:
            used = used[:1]
        for i, e in enumerate(used):
            npick = sum(s.count(e) for s in ids)
            T.append(_mm_task(f"gu{e}", "w13", l, M[f"gu{e}"], res[f"gu{e}"], B, fence=(i == 0)))
            v(f"bias_gu{e}", "eltwise", l, 2 * I, B)
            v(f"swiglu{e}", "eltwise", l, I, B)
            v(f"quant_dn{e}", "quant", l, I, B)
            T.append(_mm_task(f"dn{e}", "w2", l, M[f"dn{e}"], res[f"dn{e}"], B))
            v(f"bias_dn{e}", "eltwise", l, H, B)
            v(f"axpy{e}", "eltwise", l, H * npick / B, B)   # npick axpys over all B
        if tp > 1:
            T.append(allreduce("ar_ffn"))
        else:
            v("res_moe", "eltwise", l, H, B)
        return T


def cls_geo(cfg: GosConfig) -> MatGeo:
    return chunking("cls", cfg.vocab, cfg.hidden)


def cls_program(cfg: GosConfig, B: int, res: int) -> list:
    """gos_cls(): quantize x, then the lm_head matmul (rows split as place.c)."""
    g = cls_geo(cfg)
    return [Task(_vec("quant_cls", "quant", -1, cfg.hidden, B)), _mm_task("cls", "cls", -1, g, res, B)]


# ------------------------------------------------------------------ costing
def program_bytes(program) -> tuple:
    sp = hbm = kv = 0
    for t in program:
        if isinstance(t, Coll):
            continue
        for b, s in t.loads:
            if s == "sp":
                sp += b
            elif s == "hbm":
                hbm += b
            elif s == "hbmd":
                kv += b
    return sp, hbm, kv


def step_cost(hw, program, B: int, ids=None) -> StepCost:
    from . import timing
    scale = hw.p["matmul_chunk_scale"].value if "matmul_chunk_scale" in hw.p else None
    for t in program:
        if isinstance(t, Coll):
            continue
        if t.op.name == "rope":   # rope table: scalar cosf/sinf once per step (not per sequence)
            t.op.extra["fixed_cycles"] = float(getattr(hw, "rope_table_cycles", 0.0))
        if t.op.kind == "matmul" and scale:
            # gate 8 F2: split chunks (P = 4) vs one-row-block chunks (P < 4) run at
            # different fractions of the M4 table
            t.op.extra["rate_scale"] = float(scale[4] if t.op.extra.get("P", 4) >= 4 else scale[1])
    cyc, ph, busy = timing.simulate_step(hw, program, B, warm=True)
    sp, hbm, kv = program_bytes(program)
    nexp = len({e for s in ids for e in s}) if ids else 0
    return StepCost(cyc, ph, busy["compute"], busy["dma"], sp, hbm, kv, nexp)
