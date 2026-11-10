"""GPT-OSS layer workload (plans/M6.md S5). Byte counts must equal the llm-bm
gptoss binary's DMA counters (sp + hbm bytes per step)."""
import math
import os

import numpy as np
import pytest

from perfmodel import gptoss as G
from perfmodel import timing
from perfmodel.hw import HW

MiB = 1 << 20
CFG = G.GOS_20B
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@pytest.fixture(scope="module")
def layer():
    return G.GosLayer(CFG, 13)


@pytest.fixture(scope="module")
def hw():
    return HW.load("iris_nominal.yaml", "iris_measured.yaml", "iris_m6.yaml", "gptoss_layer.yaml")


ORDER = list(range(CFG.experts))     # byte checks don't depend on the expert order
FIXED = [[0, 1, 2, 3]]


def _bytes(prog):
    sp, hbm, _ = G.program_bytes(prog)
    return sp, hbm


def test_chunk_geometry():
    # n = 2880: rb 103680 B > 64 KiB -> split: P = 4 row blocks x 10 groups = 46080 B, 9 slices
    g = G.chunking("gu", 5760, 2880)
    assert (g.P, g.ns, g.nsl, len(g.chunks), max(g.chunks)) == (4, 10, 9, 405, 46080)
    wo = G.chunking("wo", 2880, 4096)                  # 128 groups: 12 slices of 10 + one of 8
    assert (wo.nsl, len(wo.chunks), wo.bytes) == (13, 299, 13271040)
    wr = G.chunking("wr", 32, 2880)                    # one row block: P = 1, 42 groups/slice
    assert (wr.P, wr.ns, wr.chunks) == (1, 42, (48384, 48384, 6912))


def test_tensor_bytes(layer):
    assert layer.attn_bytes() == 29_859_840
    assert layer.mats["wr"].bytes + layer.expert_bytes() == 28_097_280
    assert G.cls_geo(CFG).bytes == 651_525_120


def test_dma_bytes_match_binary_C0(layer):
    res = layer.place(0, ORDER)
    # whole layer, 4 experts: 141,937,920 B, all from HBM
    assert _bytes(layer.program(1, 2049, FIXED, res)) == (0, 141_937_920)
    # attention only (-o 1)
    assert _bytes(layer.program(1, 2049, FIXED, res, only=1)) == (0, 29_859_840)
    # router + one expert (-o 2, gate 3)
    assert _bytes(layer.program(1, 2049, FIXED, res, only=2)) == (0, 28_097_280)


def test_dma_bytes_match_binary_C(layer):
    # whole layer at C = 4 MiB: 91 wq chunks resident
    res = layer.place(4 * MiB, ORDER)
    assert _bytes(layer.program(1, 2049, FIXED, res)) == (4_193_280, 137_744_640)
    # attention only at C = 2 MiB
    res = layer.place(2 * MiB, ORDER)
    assert _bytes(layer.program(1, 2049, FIXED, res, only=1)) == (2_073_600, 27_786_240)


def test_place_priority_stops_at_first_misfit(layer):
    # C just above attention + one chunk: the next chunk in order (expert 7's
    # gate_up) takes it; nothing later (e.g. the small router) is placed
    order = [7] + [e for e in range(CFG.experts) if e != 7]
    cap = layer.attn_bytes() + 46080 + 100
    res = layer.place(cap, order)
    assert all(res[k] == len(layer.mats[k].chunks) for k in layer.ATTN)
    assert res["gu7"] == 1 and res["wr"] == 0
    assert sum(layer.mats[k].resident_bytes(r) for k, r in res.items()) <= cap


def test_uniform_union_formula():
    E, K = 32, 4
    assert G.expected_union_uniform(E, K, 1) == pytest.approx(4)
    assert G.expected_union_uniform(E, K, 4) == pytest.approx(32 * (1 - (28 / 32) ** 4))
    assert G.p_used(CFG, "uniform", 4).sum() == pytest.approx(G.expected_union_uniform(E, K, 4))
    # the binary's xorshift draws agree with the formula
    steps = G.xorshift_uniform(E, K, 4, 4000)
    mc = np.mean([len({e for s in st for e in s}) for st in steps])
    assert mc == pytest.approx(G.expected_union_uniform(E, K, 4), rel=0.01)
    assert all(len(set(s)) == K for st in steps for s in st)


def test_expected_bytes_fixed_equals_program(layer):
    res = layer.place(4 * MiB, ORDER)
    sp, hbm = layer.expected_bytes(res, G.p_used(CFG, "fixed", 1))
    assert (sp, hbm) == (4_193_280, 137_744_640)


def test_model_routing_from_dump():
    p = os.path.join(ROOT, "models", "dumps", "20b", "route_ids.npy")
    if not os.path.exists(p):
        pytest.skip("no 20b dump")
    ri = np.load(p)
    order = G.expert_order(CFG, 13, ri)
    cnt = np.bincount(ri[13].ravel(), minlength=32)
    assert all(cnt[a] >= cnt[b] for a, b in zip(order, order[1:]))
    st = G.route_steps(CFG, "model", 2, 3, 13, 2048, ri)
    assert st[1][1] == [int(x) for x in ri[13, 1, 2049]]
    assert G.p_used(CFG, "model", 1, 13, ri).sum() == pytest.approx(4)


def test_fence_delays_expert_loads(layer, hw):
    # experts are posted after the router: never faster than without the fence
    res = layer.place(0, ORDER)
    prog = layer.program(1, 2049, FIXED, res)
    t_f = timing.simulate_step(hw, prog, 1)[0]
    for t in prog:
        t.fence = False
    assert timing.simulate_step(hw, prog, 1)[0] <= t_f


def test_q8_step_is_memory_bound(hw):
    lay = G.GosLayer(CFG, 13)
    res = lay.place(0, ORDER)
    q8 = hw.with_(hbm_bytes=5.11)
    c = G.step_cost(q8, lay.program(1, 2049, FIXED, res), 1, FIXED)
    assert c.cycles > 141_937_920 / 5.11          # streaming alone, plus attention
    assert c.cycles > 1.05 * c.compute
    c32 = G.step_cost(hw, lay.program(1, 2049, FIXED, res), 1, FIXED)
    assert math.isclose(c32.cycles, c32.compute, rel_tol=0.05)


def test_experts_first_C16M_matches_binary():
    # gptoss -P 1 -C 16777216 -X 1 on the 20B L13 image: GU(5) 364/405, nothing else
    p = os.path.join(ROOT, "models", "dumps", "20b", "route_ids.npy")
    if not os.path.exists(p):
        pytest.skip("no 20b dump")
    lay = G.GosLayer(CFG, 13)
    order = G.expert_order(CFG, 13, np.load(p))
    assert order[0] == 5
    res = lay.place(16 * MiB, order, policy=1)
    assert res["gu5"] == 364 and len(lay.mats["gu5"].chunks) == 405
    assert all(r == 0 for k, r in res.items() if k != "gu5")
    # policy 0 at the same C: attention only (wq whole, wk... partial), no expert
    res0 = lay.place(16 * MiB, order, policy=0)
    assert all(res0[f"gu{e}"] == 0 and res0[f"dn{e}"] == 0 for e in range(CFG.experts))


def test_tp_shards_match_gate8_binary():
    # gate 8 (results/m6/gate8-f2): N=3 chip 1 DMA 48,625,920 B per step at C=0, 24 q heads
    lay = G.GosLayer(CFG, 13, tp=3, rank=0)
    assert (lay.nh, lay.kvh, lay.inter) == (24, 3, 960)
    prog = lay.program(1, 2049, FIXED, lay.place(0, ORDER))
    assert _bytes([t for t in prog if not isinstance(t, G.Coll)]) == (0, 48_625_920)
    assert sum(isinstance(t, G.Coll) for t in prog) == 2
    assert G.GosLayer(CFG, 13, tp=3, rank=2).nh == 16
    l4 = G.GosLayer(CFG, 13, tp=4, rank=0)
    assert (l4.nh, l4.inter) == (16, 23 * 32)
