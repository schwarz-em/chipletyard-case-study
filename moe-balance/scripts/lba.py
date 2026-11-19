#!/usr/bin/env python3
"""LBA host model (plans/LBA.md rev 4, Phase 0): hot-expert balancing across 8 chiplets.

Replays GPT-OSS-20B decode routing (models/dumps/20b/route_ids.npy) through the planners
and predicts each step's MoE time per chip:
  P0   no balancing (expert parallelism, 4 experts per chip)
  P1   link-oblivious: remote weights are free
  P1a  analytic: nominal link (16 B/cycle) + 2L per hop per transfer, no in-flight limit,
       no size-dependent cost, no owner contention, small-shape kernel rates (M3 rev 4)
  P2   RTL-calibrated: measured pull rate by (L, hops, chunk), exposed first chunk, owner
       HBM contention (owner-L*-q32), measured expert rates at the real shape (Phase 0)
All planners share one water-filling search; only the cost model differs. Every plan is
also scored under P2's model, which is the best prediction available before Phase 3.

Usage:
  lba.py layers                     # pick 3 layers by skew (D2)
  lba.py predict [--out results/lba/predict.csv] [--steps 8]
  lba.py freeze [--tag v1]          # snapshot tables + this script to results/lba/models/<tag>/
  LBA_FROZEN=moe-balance/models/v3 lba.py predict    # run from a frozen snapshot
Release paths: pull microbenchmarks from eval/d2d-pull/raw (override: LBA_D2D), expert rates from
moe-balance/raw/phase0-expert, routing from moe-balance/routing-skew/20b/route_ids.npy.
The frozen copies in moe-balance/models/v{2,3}/lba.py are the originals, kept byte for byte.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

MB = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))          # moe-balance/
ROOT = os.path.dirname(MB)                                                   # repository root
D2D = os.environ.get("LBA_D2D", os.path.join(ROOT, "eval", "d2d-pull", "raw"))   # pull microbenchmark logs
EXPRAW = os.path.join(MB, "raw", "phase0-expert")                             # expert-rate logs
ROUTES = os.path.join(MB, "routing-skew", "20b", "route_ids.npy")
NCHIP, E, TOPK, H, I = 8, 32, 4, 2880, 2880
MACS_PER_TOKEN = 3 * H * I                      # gate_up 2I x H + down H x I
W_BYTES = int(MACS_PER_TOKEN * (1 + 4 / 32))    # int8 + fp32 scale per 32 (packed records)
LS = tuple(int(x) for x in os.environ.get("LBA_LS", "32,83,160").split(","))   # link latencies (cycles/hop)
# Executable grid (v3, Phase 2): moe_bal.c streams 34,560-B chunks (pull table key 32 KiB) and
# splits an expert in NSL = 15 slices of 192 intermediate units (llm-bm/include/lba_img.h).
# v1/v2 used C in {16, 64, 256} KiB and f in 1/45 steps (results/lba/models/v1, v2).
CHUNKS = (32768,)
NSL = 15
# Helpers' maximum ring distance for bulk transfers. 1 since 2026-11-13: concurrent multi-hop
# bulk pulls deadlock the n8 ring (results/lba/README.md, LBA3c; user: neighbours only).
MAXHOP = int(os.environ.get("LBA_MAXHOP", "1"))
FGRID = [g / NSL for g in range(1, 11)]          # row-split fraction in slices, up to 2/3


def ring_hops(a: int, b: int) -> int:
    d = abs(a - b) % NCHIP
    return min(d, NCHIP - d)


# ---------------------------------------------------------------- measured tables
def pull_table() -> dict:
    """R[(L, hops, bytes)] = B/cycle for q32 pulls from the owner's HBM (bypass alias)."""
    R = {}
    for L in LS:
        for path in glob.glob(f"{D2D}/sizes-L{L}-q32/c1.uartlog"):
            for line in open(path, errors="ignore"):
                m = re.match(r"PULL unc spad (\d+) (\d+) (\d+) min (\d+)", line)
                if m:
                    _, h, n, c = map(int, m.groups())
                    R[(L, h, n)] = n / c
                m = re.match(r"LOCAL unc spad (\d+) min (\d+)", line)
                if m:
                    n, c = map(int, m.groups())
                    R[(L, 0, n)] = n / c
    return R


def owner_table() -> dict:
    """At q32, mean over L: owner's own stream and each puller's rate, by number of pullers."""
    own, pul = {}, {}
    for L in LS:
        path = f"{D2D}/owner-L{L}-q32/c1.uartlog"
        if not os.path.exists(path):
            continue
        for line in open(path, errors="ignore"):
            m = re.match(r"OWNER k (\d+) stream_Bx100 (\d+)", line)
            if m:
                k, v = int(m.group(1)), int(m.group(2)) / 100
                own.setdefault(k, []).append(v)
    for path in glob.glob(f"{D2D}/owner-L*-q32/c*.uartlog"):
        for line in open(path, errors="ignore"):
            m = re.match(r"OWNERPULL k (\d+) rank \d+ hops \d+ bytes \d+ cycles \d+ Bx100 (\d+)", line)
            if m:
                pul.setdefault(int(m.group(1)), []).append(int(m.group(2)) / 100)
    return {"own": {k: float(np.mean(v)) for k, v in own.items()},
            "pull": {k: float(np.mean(v)) for k, v in pul.items()}}


def link_table(R: dict) -> dict:
    """LBA1l (results/d2dpull/link-L*-q32): request/grant round trip and relay efficiency.
    rtt[(L, hops)] = idle flag ping-pong cycles (min); rtt_load[(L, hops)] = mean with the
    peer pulling; relay_eff[(L, C)] = relay rate / slower leg's direct pull rate, mean over
    the measured paths (1+1, 2+2). RREAD is not used: the D2D window hits in hart 0's L1."""
    out = {"rtt": {}, "rtt_load": {}, "relay_eff": {}}
    effs = {}
    for L in LS:
        d = f"{D2D}/link-L{L}-q32"
        for f in ("c1", "c3", "c5"):
            path = f"{d}/{f}.uartlog"
            if not os.path.exists(path):
                continue
            for line in open(path, errors="ignore"):
                m = re.match(r"RTT (idle|load) \d+ hops (\d+) n \d+ min (\d+) mean (\d+)", line)
                if m:
                    if m.group(1) == "idle":
                        out["rtt"][(L, int(m.group(2)))] = int(m.group(3))
                    else:
                        out["rtt_load"][(L, int(m.group(2)))] = int(m.group(4))
                m = re.match(r"RELAY \d+ via \d+ hops (\d+)\+(\d+) chunk (\d+) bytes (\d+) cycles (\d+) Bx100 \d+ PASS", line)
                if m:
                    a, b, C, n, c = map(int, m.groups())
                    leg = min(R[(L, a, C)], R[(L, b, C)])
                    effs.setdefault((L, C), []).append(n / c / leg)
    out["relay_eff"] = {k: float(np.mean(v)) for k, v in effs.items()}
    return out


SMALL_MAC = {1: 8.6, 2: 10.4, 4: 13.1, 8: 15.1, 16: 16.3}    # M3 rev 4, 256x288, TCM


def interp_k(table: dict, k: float) -> float:
    ks = sorted(table)
    return float(np.interp(math.log2(max(k, 1)), [math.log2(x) for x in ks], [table[x] for x in ks]))


def expert_table() -> dict | None:
    """Phase 0: cycles[(mode, k, fI)] from results/lba/phase0-expert/c1.uartlog (None if absent)."""
    path = f"{EXPRAW}/c1.uartlog"
    if not os.path.exists(path):
        return None
    T = {}
    for line in open(path, errors="ignore"):
        m = re.match(r"EXP (STREAM|COMPUTE|COPY) k (\d+) fI (\d+) bytes \d+ cycles (\d+)", line)
        if m:
            T[(m.group(1), int(m.group(2)), int(m.group(3)))] = int(m.group(4))
    path5 = f"{EXPRAW}/c5.uartlog"           # RVV GEMV at k = 1
    if os.path.exists(path5):
        for line in open(path5, errors="ignore"):
            m = re.match(r"EXP (STREAM|COMPUTE) k 1 fI (\d+) bytes \d+ cycles (\d+)", line)
            if m:
                key = (m.group(1), 1, int(m.group(2)))
                T[key] = min(T.get(key, 1 << 62), int(m.group(3)))
    return T


# ---------------------------------------------------------------- cost models
class Model:
    name = "?"

    def __init__(self, L: int):
        self.L = L

    def compute(self, k: int, f: float) -> float:          # resident weights, cycles
        raise NotImplementedError

    def local(self, k: int, f: float, npull: int) -> float:  # owner's own share, streamed locally
        raise NotImplementedError

    def remote(self, k: int, f: float, h: int, C: int, npull: int) -> float:  # a helper's share
        raise NotImplementedError

    def msg(self, nbytes: int, h: int) -> float:            # activations out / partials back
        raise NotImplementedError


class SmallShape:
    def compute(self, k, f):
        return k * MACS_PER_TOKEN * f / interp_k(SMALL_MAC, k)


class P1(SmallShape, Model):
    """Link-oblivious; uses the best compute numbers available (measured if Phase 0 is in)."""
    name = "P1"

    def __init__(self, L, exp=None):
        super().__init__(L)
        self.exp = exp

    def compute(self, k, f):
        return measured_compute(self.exp, k, f) if self.exp else SmallShape.compute(self, k, f)

    def local(self, k, f, npull):
        return self.compute(k, f)

    def remote(self, k, f, h, C, npull):
        return self.compute(k, f)

    def msg(self, nbytes, h):
        return 0.0


class P1a(SmallShape, Model):
    name = "P1a"
    BW = 16.0

    def local(self, k, f, npull):
        return max(self.compute(k, f), f * W_BYTES / 13.8)

    def remote(self, k, f, h, C, npull):
        nb = f * W_BYTES
        return 2 * self.L * h + max(self.compute(k, f), nb / self.BW)

    def msg(self, nbytes, h):
        return 2 * self.L * h + nbytes / self.BW


def measured_compute(T, k, f, mode="COMPUTE"):
    fis = sorted({fi for (m, kk, fi) in T if m == mode})
    ks = sorted({kk for (m, kk, fi) in T if m == mode and kk > 0})
    fI = f * I

    def at_f(fi):
        tab = {kk: T[(mode, kk, fi)] / kk for kk in ks if (mode, kk, fi) in T}   # cycles per token
        return interp_k(tab, k) * k

    xs = [fi for fi in fis]
    ys = [at_f(fi) for fi in fis]
    return float(np.interp(fI, xs, ys, left=ys[0] * fI / xs[0]))


class P2(Model):
    name = "P2"

    def __init__(self, L, R, OWN, exp, LK=None):
        super().__init__(L)
        self.R, self.OWN, self.exp = R, OWN, exp
        self.LK = LK or {"relay_eff": {}}

    def relay_rate(self, h1, h2, C):
        """Far helper fed by a nearer helper h1 hops from the owner, h2 hops on (LBA1l)."""
        eff = {c: v for (L, c), v in self.LK["relay_eff"].items() if L == self.L}
        if not eff:
            return None
        e = eff.get(C, eff[min(eff, key=lambda c: abs(math.log2(c / C)))])
        return e * min(self.rate(h1, C), self.rate(h2, C))

    def rate(self, h, C):
        return self.R[(self.L, h, C)]

    def compute(self, k, f):
        return measured_compute(self.exp, k, f) if self.exp else k * MACS_PER_TOKEN * f / interp_k(SMALL_MAC, k)

    def own_rate(self, npull):
        o = self.OWN["own"]
        return o.get(npull, o[max(o)]) if npull in o or npull > max(o) else float(np.interp(npull, sorted(o), [o[x] for x in sorted(o)]))

    def pull_cap(self, npull):
        p = self.OWN["pull"]
        if not p or npull <= 0:
            return 1e9
        return float(np.interp(npull, sorted(p), [p[x] for x in sorted(p)]))

    def local(self, k, f, npull):
        if self.exp and npull == 0:
            return measured_compute(self.exp, k, f, "STREAM")
        return max(self.compute(k, f), f * W_BYTES / self.own_rate(npull))

    def remote(self, k, f, h, C, npull):
        r = min(self.rate(h, C), self.pull_cap(npull))
        return C / self.rate(h, C) + max(self.compute(k, f), f * W_BYTES / r)

    def msg(self, nbytes, h):
        sizes = sorted(n for (L, hh, n) in self.R if L == self.L and hh == h)
        n = max([x for x in sizes if x <= nbytes] or [sizes[0]])
        return max(n, nbytes) / self.R[(self.L, h, n)]


# ---------------------------------------------------------------- freezing (plan: models fixed before Phase 3)
FROZEN = os.environ.get("LBA_FROZEN")          # e.g. results/lba/models/v1: use frozen tables


def _k(t):
    return "|".join(map(str, t))


def _unk(s):
    return tuple(int(x) if x.lstrip("-").isdigit() else x for x in s.split("|"))


def tables():
    """(R, OWN, exp) from the frozen snapshot if LBA_FROZEN is set, else from the logs."""
    if FROZEN:
        d = json.load(open(os.path.join(FROZEN, "params.json")))
        R = {_unk(k): v for k, v in d["pull"].items()}
        OWN = {s: {int(k): v for k, v in d["owner"][s].items()} for s in ("own", "pull")}
        exp = {_unk(k): v for k, v in d["expert"].items()} if d["expert"] else None
        LK = {t: {_unk(k): v for k, v in d.get("link", {}).get(t, {}).items()} for t in ("rtt", "rtt_load", "relay_eff")}
        return R, OWN, exp, LK
    R = pull_table()
    return R, owner_table(), expert_table(), link_table(R)


def cmd_freeze(tag):
    import hashlib
    import shutil
    out = os.path.join(MB, "models", tag)
    if os.path.exists(out):
        sys.exit(f"{out} exists; frozen models are never overwritten")
    os.makedirs(out)
    R, OWN, exp = pull_table(), owner_table(), expert_table()
    LK = link_table(R)
    srcs = sorted(glob.glob(f"{D2D}/sizes-L*-q32/c1.uartlog")
                  + glob.glob(f"{D2D}/link-L*-q32/c[135].uartlog")
                  + glob.glob(f"{D2D}/owner-L*-q32/c*.uartlog")
                  + [f"{EXPRAW}/c1.uartlog", f"{EXPRAW}/c5.uartlog"])
    d = {
        "tag": tag,
        "pull": {_k(k): v for k, v in sorted(R.items())},
        "owner": OWN,
        "expert": {_k(k): v for k, v in sorted(exp.items())} if exp else None,
        "link": {t: {_k(k): v for k, v in sorted(LK[t].items())} for t in LK},
        "small_mac": SMALL_MAC,
        "p1a": {"link_Bpc": P1a.BW, "local_Bpc": 13.8, "per_hop_cycles": "2L"},
        "consts": {"NCHIP": NCHIP, "E": E, "TOPK": TOPK, "H": H, "I": I, "W_BYTES": W_BYTES,
                   "LS": LS, "CHUNKS": CHUNKS},
        "sources": {os.path.relpath(f, ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()
                    for f in srcs if os.path.exists(f)},
    }
    json.dump(d, open(os.path.join(out, "params.json"), "w"), indent=1)
    shutil.copy(__file__, os.path.join(out, "lba.py"))
    print(f"froze {len(R)} pull points, owner {OWN}, {len(exp or {})} expert points -> {out}")


# ---------------------------------------------------------------- planning
def placement_by_id():
    return [e // (E // NCHIP) for e in range(E)]


def placement_by_freq(ids_layer: np.ndarray):
    cnt = np.bincount(ids_layer.reshape(-1), minlength=E)
    order = np.argsort(-cnt, kind="stable")
    load = [0] * NCHIP
    nown = [0] * NCHIP
    pl = [0] * E
    for e in order:
        c = min((c for c in range(NCHIP) if nown[c] < E // NCHIP), key=lambda c: load[c])
        pl[e] = c
        load[c] += int(cnt[e])
        nown[c] += 1
    return pl


def plan_step(kv: np.ndarray, place, M: Model, B: int, allow_token=True):
    """Water-filling on one step under model M. kv[e] = tokens on expert e.

    Each move takes the busiest chip's best expert and gives part of it to one more helper:
    a row slice f (the helper pulls f of the weights and computes all k tokens on it) or,
    while the expert is unsplit, kh of its tokens (token split: the helper pulls it whole).
    Returns (chip loads, decisions, plan)."""
    work = {e: [(place[e], "own", 1.0, 0, 0)] for e in range(E) if kv[e]}
    decisions = []
    def obj(load):                      # ~max, but rewards relieving near-tied busy chips
        return sum(x ** 8 for x in load) ** (1 / 8)

    for _ in range(32):
        load = evaluate(work, kv, place, M)
        span = obj(load)
        order = np.argsort(load)[::-1]
        best = None
        for e, parts in work.items():
            if place[e] not in order[:3]:
                continue
            cs = place[e]
            k = int(kv[e])
            fo = parts[0][2]
            has_tok = any(p[1] == "tok" for p in parts)
            has_row = any(p[1] == "row" for p in parts)
            for hchip in range(NCHIP):
                if hchip == cs or any(p[0] == hchip for p in parts):
                    continue
                h = ring_hops(cs, hchip)
                if h > MAXHOP:
                    continue
                for C in CHUNKS:
                    opts = [] if has_tok else [("row", f) for f in FGRID if f < fo - 1e-9]
                    if allow_token and not has_row and k >= 2:
                        given = sum(int(p[2]) for p in parts if p[1] == "tok")
                        opts += [("tok", kh) for kh in range(1, k - given)]
                    for kind, x in opts:
                        trial = list(parts)
                        if kind == "row":
                            trial[0] = (cs, "own", fo - x, 0, 0)
                        trial.append((hchip, kind, x, h, C))
                        work[e] = trial
                        ns = obj(evaluate(work, kv, place, M))
                        work[e] = parts
                        if best is None or ns < best[0]:
                            best = (ns, e, trial, kind, x, h, C)
        if best is None or best[0] > span * 0.998:
            break
        ns, e, trial, kind, x, h, C = best
        work[e] = trial
        decisions.append((int(e), kind, round(float(x), 3), int(h), int(C)))
    return evaluate(work, kv, place, M), decisions, work


def relay_pairs(parts, cs, M):
    """P2 only: far row helpers fed by a nearer row helper on the same ring path, when the
    measured relay rate beats the far helper's direct pull. Returns {far index: near index}."""
    if not hasattr(M, "relay_rate"):
        return {}
    rows = [i for i, p in enumerate(parts) if p[1] == "row"]
    out = {}
    for i in rows:
        c, _, _, h, C = parts[i]
        best = None
        for j in rows:
            if j == i or j in out:
                continue
            cj, hj = parts[j][0], parts[j][3]
            if 0 < hj < h and hj + ring_hops(cj, c) == h:
                rr = M.relay_rate(hj, h - hj, C)
                if rr and rr > M.rate(h, C) and (best is None or rr > best[0]):
                    best = (rr, j)
        if best:
            out[i] = best[1]
    for i in list(out):                       # a relay node is not itself relayed
        if i in out.values():
            del out[i]
    return out


def evaluate(work, kv, place, M: Model):
    """Score a plan under model M: per-chip cycles of MoE work."""
    load = [0.0] * NCHIP
    act_in, part_out = 2880 + 360, 2880 * 4
    for e, parts in work.items():
        k = int(kv[e])
        rel = relay_pairs(parts, place[e], M)
        npull = sum(1 for i, p in enumerate(parts) if p[1] in ("row", "tok") and i not in rel)
        tok_given = sum(int(p[2]) for p in parts if p[1] == "tok")
        fwd = {}
        for i, j in rel.items():
            fwd[j] = fwd.get(j, 0.0) + parts[i][2]
        for i, (c, kind, x, h, C) in enumerate(parts):
            if kind == "own":
                load[c] += M.local(k - tok_given, x, npull) if k - tok_given > 0 else 0.0
            elif kind == "row":
                if i in rel:                  # fed by the relay node
                    rr = M.relay_rate(parts[rel[i]][3], h - parts[rel[i]][3], C)
                    t = C / rr + max(M.compute(k, x), x * W_BYTES / rr)
                elif i in fwd:                # pulls its own slice and the far helpers'
                    r = min(M.rate(h, C), M.pull_cap(npull))
                    t = C / M.rate(h, C) + max(M.compute(k, x), (x + fwd[i]) * W_BYTES / r)
                else:
                    t = M.remote(k, x, h, C, npull)
                load[c] += t + M.msg(k * act_in, h) + M.msg(k * part_out, h)
            else:
                load[c] += M.remote(int(x), 1.0, h, C, npull) + M.msg(int(x) * act_in, h) + M.msg(int(x) * part_out, h)
    return load


# ---------------------------------------------------------------- fixed options (measured best)
FIXED = ([("F-r%d-%d" % (h, n), "row", h, n) for h in range(1, MAXHOP + 1) for n in (2, 4, 6, 8)]
         + [("F-tok", "tok", 1, 0)])


def fixed_plan(kv, place, M, kind, h, nsl):
    """One fixed option applied to every expert on a chip whose P0 load is above the mean:
    row split giving nsl/NSL of it to a helper at exactly h hops, or token split giving half
    its tokens to a 1-hop helper. Helper = the less loaded chip at that distance (under M)."""
    work = {e: [(place[e], "own", 1.0, 0, 0)] for e in range(E) if kv[e]}
    load0 = evaluate(work, kv, place, M)
    heavy = [c for c in range(NCHIP) if load0[c] > np.mean(load0)]
    for c in heavy:
        for e in sorted((e for e in work if place[e] == c), key=lambda e: -kv[e]):
            k = int(kv[e])
            if kind == "tok" and k < 2:
                continue
            load = evaluate(work, kv, place, M)
            cand = [d for d in range(NCHIP) if ring_hops(c, d) == h]
            hc = min(cand, key=lambda d: (load[d], d))
            if kind == "row":
                f = nsl / NSL
                work[e] = [(c, "own", 1.0 - f, 0, 0), (hc, "row", f, h, CHUNKS[0])]
            else:
                work[e] = [(c, "own", 1.0, 0, 0), (hc, "tok", k // 2, h, CHUNKS[0])]
    return work


def plan_items(work, kv, place):
    """A plan as executable items (e, owner, worker, s0, s1, t0, t1): helpers take slices from
    0 (row split) or token ranges from the end (token split); the owner keeps the rest."""
    items = []
    for e, parts in sorted(work.items()):
        k, o = int(kv[e]), place[e]
        s, t_end = 0, k
        for (c, kind, x, h, C) in parts[1:]:
            if kind == "row":
                n = int(round(x * NSL))
                items.append((e, o, c, s, s + n, 0, k))
                s += n
            else:
                items.append((e, o, c, 0, NSL, t_end - int(x), t_end))
                t_end -= int(x)
        assert s < NSL and t_end > 0, (e, parts)
        items.append((e, o, o, s, NSL, 0, t_end))
    return items


def _export_job(args):
    L, B, l, ids_path, nsteps = args
    ids = np.load(ids_path).astype(int)
    R, OWN, EXP, LK = tables()
    M2 = P2(L, R, OWN, EXP, LK)
    models = {"P1": P1(L, EXP), "P1a": P1a(L), "P2": M2}
    place = placement_by_freq(ids[l])
    out = []
    for s, kv in enumerate(steps_for(ids[l], B, 200, nsteps, 37)):
        plans = [("P0", {e: [(place[e], "own", 1.0, 0, 0)] for e in range(E) if kv[e]})]
        for nm, M in models.items():
            plans.append((nm, plan_step(kv.copy(), place, M, B)[2]))
        for nm, kind, h, n in FIXED:
            plans.append((nm, fixed_plan(kv, place, M2, kind, h, n)))
        for nm, work in plans:
            pred = max(evaluate(work, kv, place, M2))
            out.append((L, B, l, s, nm, pred, plan_items(work, kv, place)))
    return out


def cmd_export(ids_path, layers, Bs, nsteps, outdir):
    """Plans for moe_bal.c: plans-L<L>.h per link latency, plus plans.csv (predictions)."""
    from multiprocessing import Pool
    jobs = [(L, B, l, ids_path, nsteps) for L in LS for B in Bs for l in layers]
    with Pool(min(48, len(jobs))) as pool:
        res = [r for rows in pool.map(_export_job, jobs) for r in rows]
    names = ["P0", "P1", "P1a", "P2"] + [f[0] for f in FIXED]
    os.makedirs(outdir, exist_ok=True)
    w = csv.writer(open(os.path.join(outdir, "plans.csv"), "w", newline=""))
    w.writerow(["L", "B", "layer", "step", "plan", "pred_P2", "items"])
    for L in LS:
        rows = {(B, l, s, nm): (pred, it) for (LL, B, l, s, nm, pred, it) in res if LL == L}
        items, table = [], []
        for li, l in enumerate(layers):
            for bi, B in enumerate(Bs):
                for s in range(nsteps):
                    for nm in names:
                        pred, it = rows[(B, l, s, nm)]
                        table.append((len(items), len(it), int(pred)))
                        items += it
                        w.writerow([L, B, l, s, nm, int(pred), json.dumps(it)])
        with open(os.path.join(outdir, f"plans-L{L}.h"), "w") as h:
            h.write(f"// Generated by tools/perfmodel/lba.py export (L = {L}); do not edit.\n")
            h.write(f"#define LBA_PLAN_L {L}\n#define LBA_NPLAN {len(names)}\n#define LBA_NSTEP {nsteps}\n")
            h.write("static const char *const lba_plan_names[LBA_NPLAN] = { " + ", ".join(f'"{n}"' for n in names) + " };\n")
            h.write(f"static const lba_item_t lba_items[{len(items)}] = {{\n")
            for it in items:
                h.write("  {" + ", ".join(str(int(v)) for v in it) + "},\n")
            h.write("};\n")
            h.write(f"static const lba_plan_t lba_plans[{len(table)}] = {{\n")
            for a0, n, p in table:
                h.write(f"  {{{a0}, {n}, {p}}},\n")
            h.write("};\n")
        print(f"L{L}: {len(table)} plans, {len(items)} items")


# ---------------------------------------------------------------- driver
def steps_for(ids_l, B, t0, nsteps, stride=1):
    P, T, _ = ids_l.shape
    out = []
    for i in range(nsteps):
        t = t0 + i * stride
        tok = []
        for b in range(B):
            p, off = b % P, (b // P) * (T // 2)
            tok.append(ids_l[p, t + off])
        out.append(np.bincount(np.concatenate(tok), minlength=E))
    return out


def cmd_layers(ids):
    rows = []
    for l in range(ids.shape[0]):
        pl = placement_by_freq(ids[l])
        imb = []
        for kv in steps_for(ids[l], 8, 64, 400):
            load = np.zeros(NCHIP)
            for e in range(E):
                if kv[e]:
                    load[pl[e]] += kv[e] / interp_k(SMALL_MAC, kv[e])
            imb.append(load.max() / load.mean())
        rows.append((l, float(np.median(imb))))
    rows.sort(key=lambda r: r[1])
    pick = [rows[-1][0], rows[len(rows) // 2][0], rows[0][0]]
    for l, v in rows:
        print(f"layer {l:2d}  median chip imbalance at B=8 (freq placement) {v:.2f}")
    print("PICK high/median/low:", pick)
    return pick


def _predict_job(args):
    L, B, l, pname, nsteps, ids_path = args
    ids = np.load(ids_path).astype(int)
    R, OWN, EXP, LK = tables()
    models = {"P1": P1(L, EXP), "P1a": P1a(L), "P2": P2(L, R, OWN, EXP, LK)}
    place = placement_by_id() if pname == "id" else placement_by_freq(ids[l])
    rows = []
    for s, kv in enumerate(steps_for(ids[l], B, 200, nsteps, 37)):
        own = {e: [(place[e], "own", 1.0, 0, 0)] for e in range(E) if kv[e]}
        p0 = max(evaluate(own, kv, place, models["P2"]))
        rows.append([L, B, l, s, pname, "P0", f"{p0:.0f}", f"{p0:.0f}", ""])
        for nm, M in models.items():
            load, dec, work = plan_step(kv.copy(), place, M, B)
            true = max(evaluate(work, kv, place, models["P2"]))
            rows.append([L, B, l, s, pname, nm, f"{max(load):.0f}", f"{true:.0f}", json.dumps(dec)])
    return rows


def cmd_predict(ids_path, layers, nsteps, out):
    from multiprocessing import Pool
    R, _, EXP, _ = tables()
    if not R:
        sys.exit("no d2dpull sizes tables found")
    print(f"# pull points {len(R)}, phase0 expert table {'yes' if EXP else 'NO (small-shape fallback)'}")
    jobs = [(L, B, l, pn, nsteps, ids_path) for L in LS for B in (2, 4, 8, 16) for l in layers for pn in ("id", "freq")]
    with Pool(min(48, len(jobs))) as pool:
        res = pool.map(_predict_job, jobs)
    w = csv.writer(open(out, "w", newline=""))
    w.writerow(["L", "B", "layer", "step", "placement", "planner", "pred_own", "pred_P2", "decisions"])
    summary = {}
    for rows in res:
        for r in rows:
            w.writerow(r)
        p0 = {(r[2], r[3], r[4]): float(r[7]) for r in rows if r[5] == "P0"}
        for r in rows:
            summary.setdefault((r[0], r[1], r[4], r[5]), []).append(float(r[7]) / p0[(r[2], r[3], r[4])])
    for pn in ("freq", "id"):
        print(f"mean step time vs P0 ({pn} placement), every plan scored under P2's model:")
        print("| L | B | P1 | P1a | P2 |")
        print("|---|---|---|---|---|")
        for L in LS:
            for B in (2, 4, 8, 16):
                r = [np.mean(summary[(L, B, pn, n)]) for n in ("P1", "P1a", "P2")]
                print(f"| {L} | {B} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layers", "predict", "freeze", "export"])
    ap.add_argument("--Bs", type=int, nargs="*", default=[2, 4, 8, 16])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--ids", default=ROUTES)
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(MB, "results", "predict.csv"))
    a = ap.parse_args()
    if a.cmd == "freeze":
        return cmd_freeze(a.tag)
    ids = np.load(a.ids).astype(int)
    if a.cmd == "export":
        return cmd_export(a.ids, a.layers or [22, 4, 15], a.Bs, a.steps, a.out)
    if a.cmd == "layers":
        cmd_layers(ids)
    else:
        layers = a.layers or cmd_layers(ids)
        cmd_predict(a.ids, layers, a.steps, a.out)


if __name__ == "__main__":
    main()
