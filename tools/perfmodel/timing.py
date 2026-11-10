"""Step-time estimators for a Plan on given HW.

  no_overlap   every DMA load, compute and collective serialised (upper bound)
  perfect      per-resource totals overlap perfectly; collective latencies stay
               on the critical path (lower bound; the bandwidth+latency
               abstraction high-level chiplet simulators use)
  pipelined    discrete-event schedule: weight/KV chunks stream through a
               `staging_depth`-deep TCM buffer ahead of compute, collectives
               and KV stores share the DMA engine(s) with priority, compute
               waits on data and on collectives

All times are uncore cycles for one decode step (all B sequences).
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

from .hw import HW
from .mapping import Coll, Plan, Task

PHASES = ["embed", "rmsnorm", "quant", "qkv", "rope", "attn", "wo", "w13", "w2", "eltwise", "cls", "comm"]


# --------------------------------------------------------------------- unit costs
def measured_matmul_rate(table: dict, B: int) -> float:
    """MAC/cycle/tile from a measured {batch: rate} table, linear in B between
    points and clamped outside them."""
    pts = sorted((int(b), float(r)) for b, r in table.items())
    if B <= pts[0][0]:
        return pts[0][1]
    for (b0, r0), (b1, r1) in zip(pts, pts[1:]):
        if B <= b1:
            return r0 + (r1 - r0) * (B - b0) / (b1 - b0)
    return pts[-1][1]


def _measured(hw: HW, name: str):
    return hw.p[name].value if name in hw.p else None


def _vec_rate(hw: HW, op_name: str):
    """Measured cycles/element for a vec op: the first vec_elem_cycles key that is
    a substring of the op name (e.g. "quant" matches "L3.quant_ffn")."""
    table = _measured(hw, "vec_elem_cycles")
    if not table:
        return None
    for key, rate in table.items():
        if key in op_name:
            return float(rate)
    return None


def compute_cycles(hw: HW, task: Task, B: int) -> float:
    op = task.op
    nt = hw.n_tiles
    table = hw.p["matmul_macs"].value if "matmul_macs" in hw.p else None
    if op.kind == "matmul" and table:
        # measured end-to-end kernel rate (MACs, readout and epilogue together)
        core = op.int8_macs / (measured_matmul_rate(table, B) * nt * op.extra.get("rate_scale", 1.0))
    elif op.kind == "matmul":
        if B >= hw.opu_min_batch:
            rate = hw.opu_rows * min(B, hw.opu_rows)        # MAC/cycle/tile
        else:
            rate = hw.vec_int8_macs
        mac = op.int8_macs / (rate * nt)
        epi = op.groups * hw.epilogue_ops / (hw.fp32_ops * nt)
        core = max(mac, epi) if hw.epilogue_overlap else mac + epi
    elif op.kind == "attn" and _measured(hw, "attn_head_step_cycles"):
        # measured kernel: cycles per (sequence, head, timestep), all phases together
        rate = hw.attn_head_step_cycles
        short, rs = _measured(hw, "attn_short_ctx"), _measured(hw, "attn_head_step_cycles_short")
        if short is not None and rs is not None and op.extra.get("ctx", 1 << 30) <= short:
            rate = rs                                    # cache-resident K/V (short context)
        core = op.extra["head_steps"] * rate / nt
    elif op.kind == "attn":
        core = (op.attn_macs * hw.fp_ops_per_mac + op.fp_ops) / (hw.fp32_ops * nt) \
            + op.exps * hw.exp_cycles / nt
    elif op.kind == "vec" and _vec_rate(hw, op.name) is not None:
        # measured kernel: cycles per element (all B), exps included
        core = op.rows * B * _vec_rate(hw, op.name) / nt
    else:   # vec / embed
        core = op.fp_ops / (hw.fp32_ops * nt) + op.exps * hw.exp_cycles / nt
    core += op.extra.get("fixed_cycles", 0.0)      # e.g. scalar setup independent of B
    if op.kind == "attn" and _measured(hw, "kv_direct_bw"):
        # KV read in place from DRAM through the cached path (KV_PATH "direct")
        kv = sum(b for b, s in task.loads if s == "hbmd")
        core = max(core, kv / hw.kv_direct_bw)
    core /= hw.core_ratio
    direct = sum(b for b, s in task.loads if s == "spd")
    if direct:   # path A: Saturn streams resident weights from the scratchpad itself
        core = max(core, direct / hw.direct_bw())
    return core + hw.op_overhead / hw.core_ratio


DIRECT = ("spd", "hbmd")     # compute-path traffic (no DMA): see mapping.KV_PATH


def dma_loads(task: Task):
    return [(b, s) for b, s in task.loads if s not in DIRECT]


def dma_stores(task: Task):
    return [(b, s) for b, s in task.stores if s not in DIRECT]


def dma_cycles(hw: HW, nbytes: float, src: str) -> float:
    return hw.dma_setup + nbytes / hw.stream_bw(src)


def coll_parts(hw: HW, c: Coll):
    """(DMA-busy cycles per step, latency cycles per step, local reduce cycles).

    coll_push "core" (llm-bm/src/tp.c: hart 0 pushes with vector stores): the
    transfer occupies the core, not the copy engine, so it is returned as latency
    and the DMA-busy part is 0."""
    core = getattr(hw, "coll_push", "dma") == "core"
    bw = (_measured(hw, "d2d_push_bw") or hw.d2d_bw()) if core else hw.d2d_bw()
    xfer = c.step_bytes / bw
    lat = hw.d2d_one_way + hw.coll_sw_overhead
    rate = _measured(hw, "coll_red_elem_cycles")
    red = (c.reduce_ops * rate if rate else c.reduce_ops / (hw.fp32_ops * hw.n_tiles)) / max(c.steps, 1)
    if core:
        return 0.0, lat + xfer, red
    return xfer, lat, red


def coll_cycles(hw: HW, c: Coll) -> float:
    xfer, lat, red = coll_parts(hw, c)
    return c.steps * (hw.dma_setup + xfer + lat + red)


# --------------------------------------------------------------------- estimators
@dataclass
class Result:
    cycles: float
    phases: dict = field(default_factory=dict)
    util: dict = field(default_factory=dict)


def _bytes(plan: Plan):
    sp = hbm = d2d = 0.0
    for seg in plan.segments:
        for it in seg.program:
            if isinstance(it, Coll):
                d2d += it.steps * it.step_bytes
                continue
            for b, src in it.loads + it.stores:
                if src in ("sp", "spd"):
                    sp += b
                else:
                    hbm += b
    return dict(sp_bytes=sp, hbm_bytes=hbm, d2d_bytes=d2d)


def no_overlap(hw: HW, plan: Plan, B: int) -> Result:
    ph = defaultdict(float)
    for seg in plan.segments:
        for it in seg.program:
            if isinstance(it, Coll):
                ph["comm"] += coll_cycles(hw, it)
                continue
            t = compute_cycles(hw, it, B)
            t += sum(dma_cycles(hw, b, s) for b, s in dma_loads(it) + dma_stores(it))
            ph[it.op.phase] += t
    return Result(sum(ph.values()), dict(ph), _bytes(plan))


def perfect(hw: HW, plan: Plan, B: int) -> Result:
    total = 0.0
    for seg in plan.segments:
        comp = dma = lat = 0.0
        sp = hbm = 0.0
        for it in seg.program:
            if isinstance(it, Coll):
                xfer, l, red = coll_parts(hw, it)
                dma += it.steps * (xfer + hw.dma_setup)
                lat += it.steps * (l + red)
                continue
            comp += compute_cycles(hw, it, B)
            for b, s in it.loads:
                if s == "spd":
                    sp += b
            for b, s in dma_loads(it) + dma_stores(it):
                dma += dma_cycles(hw, b, s)
                if s == "sp":
                    sp += b
                else:
                    hbm += b
        dma_t = dma / hw.n_dma
        res = max(comp, dma_t, sp / hw.sp_port_bytes, hbm / hw.hbm_bytes)
        total += res + lat
    return Result(total, {}, _bytes(plan))


def pipelined(hw: HW, plan: Plan, B: int) -> Result:
    total = 0.0
    ph = defaultdict(float)
    busy = defaultdict(float)
    for seg in plan.segments:
        if seg.warm or len(plan.segments) > 1:
            t, p, u = _simulate(hw, seg.program, B, warm=True, reps=1)
        else:
            t, p, u = _simulate(hw, seg.program, B, warm=False, reps=2)
        total += t
        for k, v in p.items():
            ph[k] += v
        for k, v in u.items():
            busy[k] += v
    util = _bytes(plan)
    util.update({f"{k}_util": v / total for k, v in busy.items()} if total else {})
    return Result(total, dict(ph), util)


def _simulate(hw: HW, program, B: int, warm: bool, reps: int):
    """Discrete-event schedule of `reps` back-to-back steps; returns the last
    step's duration, its per-phase time (compute + stalls, summing to the
    duration) and resource busy cycles in that step."""
    chunk = hw.chunk_bytes
    depth = int(hw.staging_depth)
    # ---- expand into compute chunks and load jobs
    cchunks = []    # dict(dur, phase, load (index|None), coll_dep (cid|None), post [jobs], rep)
    loads = []      # dict(dur, cchunk)
    colls = []      # dict(steps, xfer, lat, red, after (cchunk index))
    for rep in range(reps):
        last_coll = None
        pending_post_coll = []
        for it in program:
            if isinstance(it, Coll):
                xfer, lat, red = coll_parts(hw, it)
                colls.append(dict(steps=it.steps, xfer=hw.dma_setup + xfer, lat=lat + red,
                                  after=len(cchunks) - 1, rep=rep))
                last_coll = len(colls) - 1
                continue
            comp = compute_cycles(hw, it, B)
            pieces = []
            if it.chunked:
                pieces = [(b, src) for b, src in dma_loads(it) if b > 0]
            else:
                for b, src in dma_loads(it):
                    while b > 0:
                        take = min(b, chunk)
                        pieces.append((take, src))
                        b -= take
            if not pieces:
                pieces = [(0, None)]
            tot = sum(p[0] for p in pieces) or 1
            fence = len(cchunks) - 1 if it.fence else None
            for i, (b, src) in enumerate(pieces):
                li = None
                if src is not None:
                    li = len(loads)
                    loads.append(dict(dur=dma_cycles(hw, b, src), cchunk=len(cchunks), fence=fence))
                cchunks.append(dict(dur=comp * (b / tot if b else 1.0), phase=it.op.phase,
                                    load=li, coll_dep=last_coll, rep=rep,
                                    stores=[dma_cycles(hw, sb, ss) for sb, ss in dma_stores(it)]
                                    if i == len(pieces) - 1 else []))
    # ---- schedule
    n_c, n_l = len(cchunks), len(loads)
    c_start = [None] * n_c
    c_end = [None] * n_c
    l_end = [None] * n_l
    coll_done = [None] * len(colls)
    coll_after = defaultdict(list)
    for ci, cl in enumerate(colls):
        coll_after[cl["after"]].append(ci)
    engines = [0.0] * int(hw.n_dma)
    heapq.heapify(engines)
    prio = []           # heap of (ready, seq, dur, callback-key)
    seq = 0
    next_load = 0
    next_c = 0
    if warm:            # idle chiplet: first `depth` chunks already in TCM
        for li in range(min(depth, n_l)):
            l_end[li] = 0.0
        next_load = min(depth, n_l)
    coll_state = {}     # ci -> (step, t)
    dma_busy = 0.0
    phase_t = defaultdict(float)
    comp_busy = 0.0
    prev_end = 0.0
    rep_end = [0.0] * reps

    def push_prio(ready, dur, key):
        nonlocal seq
        heapq.heappush(prio, (ready, seq, dur, key))
        seq += 1

    # collectives with after == -1 (none in practice) start at 0
    for ci in coll_after.get(-1, []):
        push_prio(0.0, colls[ci]["xfer"], ("coll", ci, 0))

    while next_c < n_c or prio or next_load < n_l:
        progressed = False
        # 1) start every compute chunk whose dependencies are known
        while next_c < n_c:
            ch = cchunks[next_c]
            deps = [prev_end]
            if ch["load"] is not None:
                if l_end[ch["load"]] is None:
                    break
                deps.append(l_end[ch["load"]])
            if ch["coll_dep"] is not None:
                if coll_done[ch["coll_dep"]] is None:
                    break
                deps.append(coll_done[ch["coll_dep"]])
            start = max(deps)
            # attribute the stall to what bound it
            stall = start - prev_end
            if stall > 0:
                bound = deps.index(start)
                if ch["coll_dep"] is not None and start == coll_done[ch["coll_dep"]]:
                    phase_t[(ch["rep"], "comm")] += stall
                else:
                    phase_t[(ch["rep"], ch["phase"])] += stall
            end = start + ch["dur"]
            c_start[next_c], c_end[next_c] = start, end
            phase_t[(ch["rep"], ch["phase"])] += ch["dur"]
            comp_busy += ch["dur"] if ch["rep"] == reps - 1 else 0.0
            prev_end = end
            rep_end[ch["rep"]] = max(rep_end[ch["rep"]], end)
            for sd in ch["stores"]:
                push_prio(end, sd, ("store", ch["rep"]))
            for ci in coll_after.get(next_c, []):
                push_prio(end, colls[ci]["xfer"], ("coll", ci, 0))
            next_c += 1
            progressed = True
        # 2) give one DMA job to the earliest-free engine
        e_free = engines[0]
        cand_l = None
        if next_load < n_l:
            gate = next_load - depth           # buffer reuse: wait for compute of that chunk
            if gate < 0:
                cand_l = 0.0
            else:
                ci = loads[gate]["cchunk"]
                cand_l = c_end[ci]             # None if not yet scheduled
            fc = loads[next_load]["fence"]
            if cand_l is not None and fc is not None and fc >= 0:
                cand_l = None if c_end[fc] is None else max(cand_l, c_end[fc])
        cand_p = prio[0][0] if prio else None
        choice = None
        if cand_p is not None and (cand_l is None or max(e_free, cand_p) <= max(e_free, cand_l)):
            choice = "p"
        elif cand_l is not None:
            choice = "l"
        if choice is None:
            if not progressed:
                raise RuntimeError("schedule deadlock")
            continue
        heapq.heappop(engines)
        if choice == "l":
            st = max(e_free, cand_l)
            en = st + loads[next_load]["dur"]
            l_end[next_load] = en
            rep = cchunks[loads[next_load]["cchunk"]]["rep"]
            next_load += 1
        else:
            ready, _, dur, key = heapq.heappop(prio)
            st = max(e_free, ready)
            en = st + dur
            rep = key[1] if key[0] == "store" else colls[key[1]]["rep"]
            if key[0] == "coll":
                ci, step = key[1], key[2]
                cl = colls[ci]
                done = en + cl["lat"]
                if step + 1 < cl["steps"]:
                    push_prio(done, cl["xfer"], ("coll", ci, step + 1))
                else:
                    coll_done[ci] = done
                    rep_end[cl["rep"]] = max(rep_end[cl["rep"]], done)
            else:
                rep_end[rep] = max(rep_end[rep], en)
        if rep == reps - 1:
            dma_busy += en - st
        heapq.heappush(engines, en)
    dur = rep_end[-1] - (rep_end[-2] if reps > 1 else 0.0)
    phases = {p: phase_t.get((reps - 1, p), 0.0) for p in PHASES}
    # the step's duration also includes waiting on the previous step's tail
    # and on trailing DMA (KV stores); put the remainder under its own key
    phases["other"] = dur - sum(phases.values())
    return dur, phases, dict(compute=comp_busy, dma=dma_busy / hw.n_dma)


ESTIMATORS = dict(no_overlap=no_overlap, perfect=perfect, pipelined=pipelined)


def estimate(hw: HW, plan: Plan, B: int) -> dict:
    return {k: f(hw, plan, B) for k, f in ESTIMATORS.items()}


def simulate_step(hw: HW, program, B: int, warm: bool = True):
    """One step of `program` through the pipelined schedule. warm: the first
    `staging_depth` chunks are already in the TCM (the copy engine filled them
    between steps). Returns (cycles, phases, busy) as _simulate."""
    return _simulate(hw, program, B, warm=warm, reps=1)
