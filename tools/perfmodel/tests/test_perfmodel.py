"""M1 gates 1-4. Run: .venv/bin/python -m pytest tools/perfmodel/tests -q"""
import csv
import itertools
import math
import os

import pytest

from perfmodel import mapping, timing
from perfmodel.hw import HW
from perfmodel.mapping import Coll, Task
from perfmodel.workload import Config, Workload

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODELS = ["stories15M", "stories42M"]
INF = 1e18


def blob(m):
    return Workload.from_blob(os.path.join(ROOT, "models", "blob", f"{m}.lbm"))


@pytest.fixture(scope="module")
def hw():
    return HW.load()


# ----------------------------------------------------------------- gate 1
@pytest.mark.parametrize("m", MODELS)
def test_totals_match_workload_stats(m):
    wl = blob(m)
    with open(os.path.join(ROOT, "results", "m0", f"workload_{m}.csv")) as f:
        rows = list(csv.DictReader(f))
    assert rows
    for r in rows:
        t = wl.totals(int(r["B"]), int(r["ctx"]) - 1)
        for k in ("weight_bytes", "layer_weight_bytes", "cls_bytes", "kv_read_bytes",
                  "kv_write_bytes", "total_bytes", "int8_macs", "attn_macs"):
            assert t[k] == int(r[k]), (m, r["B"], r["ctx"], k)


@pytest.mark.parametrize("m", MODELS)
def test_from_config_equals_from_blob(m):
    wb = blob(m)
    wc = Workload.from_config(wb.cfg)
    assert {n: t.bytes for n, t in wb.tensors.items()} == {n: t.bytes for n, t in wc.tensors.items()}
    for B, pos in [(1, 0), (4, 100)]:
        assert wb.totals(B, pos) == wc.totals(B, pos)


@pytest.mark.parametrize("m", MODELS)
def test_tensor_bytes_from_header(m):
    import struct
    raw = open(os.path.join(ROOT, "models", "blob", f"{m}.lbm"), "rb").read(16384)
    nt = struct.unpack_from("<II7iiii", raw, 0)[10]
    off = struct.calcsize("<II7iiii")
    hdr = sum(qb + sb for _, _, _, _, _, qb, _, sb in
              (struct.unpack_from("<8Q", raw, off + 64 * i) for i in range(nt)))
    assert hdr == sum(t.bytes for t in blob(m).tensor_list)


# ----------------------------------------------------------------- gate 2
def _sum_shards(plan):
    return sum(plan.shards.values())


@pytest.mark.parametrize("m,n", list(itertools.product(MODELS, [1, 2, 3, 4, 5, 6, 8])))
def test_tp_split_conservation(m, n):
    wl = blob(m)
    c = wl.cfg
    t = wl.totals(1, 10)
    plan = mapping.build(wl, 1, 10, n, INF, "tp")
    w_largest = _sum_shards(plan)
    w_all = t["weight_bytes"] - (c.dim + c.dim // c.gs * 4)   # minus the embedding row
    rms = sum(x.bytes for x in wl.tensor_list if x.kind.startswith("rms"))
    # replicated rms vectors aside, N x largest share covers the total, and an
    # even split is exact
    assert (w_largest - rms) * n >= w_all - rms - 1
    even = c.heads % n == 0 and (c.dim // n) % c.gs == 0 and (c.hidden // n) % c.gs == 0 \
        and c.vocab % n == 0
    if even:
        assert abs((w_largest - rms) * n - (w_all - rms)) <= n, (w_largest, w_all)
    ops = [it for it in plan.segments[0].program if isinstance(it, Task)]
    macs = sum(o.op.int8_macs for o in ops)
    if even:
        assert abs(macs * n - t["int8_macs"]) <= n * 8


EVEN = Config(dim=256, hidden=1024, layers=4, heads=8, kv_heads=8, vocab=32000, seq_len=256, gs=32)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_tp_even_split_exact(n):
    # neither study model splits evenly (15M: 6 heads, 288 = 9 groups; 42M: hidden = 43 groups),
    # so exactness of the split arithmetic is checked on a synthetic shape
    wl = Workload.from_config(EVEN)
    t = wl.totals(2, 20)
    plan = mapping.build(wl, 2, 20, n, INF, "tp")
    assert plan.imbalance == 1.0 and not plan.notes
    tasks = [it for it in plan.segments[0].program if isinstance(it, Task)]
    rms = sum(x.bytes for x in wl.tensor_list if x.kind.startswith("rms"))
    emb = 2 * (EVEN.dim + EVEN.dim // EVEN.gs * 4)
    w = sum(x.op.weight_bytes for x in tasks) - rms - emb
    assert w * n == t["weight_bytes"] - rms - emb
    assert sum(x.op.int8_macs for x in tasks) * n == t["int8_macs"]
    assert sum(x.op.kv_read for x in tasks) * n == t["kv_read_bytes"]
    assert sum(x.op.attn_macs for x in tasks) * n == t["attn_macs"]


@pytest.mark.parametrize("m,n", list(itertools.product(MODELS, [1, 2, 3, 4, 5, 6, 8])))
def test_pp_split_conservation(m, n):
    wl = blob(m)
    t = wl.totals(1, 10)
    plan = mapping.build(wl, 1, 10, n, INF, "pp", cls_mode="last")
    tasks = [it for s in plan.segments for it in s.program if isinstance(it, Task)]
    assert sum(x.op.weight_bytes for x in tasks) == t["weight_bytes"]
    assert sum(x.op.kv_read for x in tasks) == t["kv_read_bytes"]
    assert sum(x.op.int8_macs for x in tasks) == t["int8_macs"]


@pytest.mark.parametrize("m,n", list(itertools.product(MODELS, [2, 3, 4, 6, 8])))
def test_megatron_input_slices_gs_aligned_or_flagged(m, n):
    wl = blob(m)
    c = wl.cfg
    plan = mapping.build(wl, 1, 10, n, INF, "tp")
    hp = math.ceil(c.heads / n)
    aligned = (hp * c.head_size) % c.gs == 0
    flagged = any("not GS" in s for s in plan.notes)
    assert aligned != flagged
    for it in plan.segments[0].program:
        if isinstance(it, Task) and it.op.kind == "matmul" and it.op.tensor.split(".")[-1] in ("wo", "w2"):
            assert it.op.cols % c.gs == 0


# ----------------------------------------------------------------- gate 3
def _fast_compute(hw):
    return hw.with_(vec_int8_macs=INF, opu_rows=1e9, fp32_ops=INF, exp_cycles=0, op_overhead=0,
                    dma_setup=0, coll_sw_overhead=0)


def test_all_resident_is_sram_bound(hw, monkeypatch):
    monkeypatch.setattr(mapping, "KV_PATH", "dma")     # KV staged like weights: pure DMA bound
    wl = blob("stories15M")
    h = _fast_compute(hw).with_(sp_rtt=1e-9)
    plan = mapping.build(wl, 1, 0, 1, INF, "tp", kv_policy="after_weights")
    sp_bytes = sum(b for it in plan.segments[0].program if isinstance(it, Task)
                   for b, s in it.loads + it.stores if s == "sp")
    hbm_bytes = sum(b for it in plan.segments[0].program if isinstance(it, Task)
                    for b, s in it.loads + it.stores if s == "hbm")
    bw = h.stream_bw("sp")
    want = sp_bytes / bw + hbm_bytes / h.stream_bw("hbm")   # embedding row comes from HBM
    for k, r in timing.estimate(h, plan, 1).items():
        assert r.cycles == pytest.approx(want, rel=1e-6), k


def test_all_spilled_is_hbm_bound(hw, monkeypatch):
    monkeypatch.setattr(mapping, "KV_PATH", "dma")     # KV staged like weights: pure DMA bound
    wl = blob("stories15M")
    h = _fast_compute(hw).with_(sp_port_bytes=INF, hbm_rtt=1e-9, dma_bytes=INF, tile_port_bytes=INF)
    plan = mapping.build(wl, 1, 0, 1, 0.0, "tp", kv_policy="hbm")
    hbm_bytes = sum(b for it in plan.segments[0].program if isinstance(it, Task)
                    for b, s in it.loads + it.stores)
    r = timing.estimate(h, plan, 1)
    assert r["perfect"].cycles == pytest.approx(hbm_bytes / h.hbm_bytes, rel=1e-6)
    assert r["no_overlap"].cycles == pytest.approx(hbm_bytes / h.hbm_bytes, rel=1e-6)


def test_n1_has_no_collectives():
    for m in MODELS:
        plan = mapping.build(blob(m), 4, 50, 1, 8e6, "tp")
        assert not any(isinstance(it, Coll) for it in plan.segments[0].program)


@pytest.mark.parametrize("m,n,cap,B", list(itertools.product(MODELS, [1, 2, 4], [64e6, 8e6, 1e6], [1, 4])))
def test_bounds_ordered(hw, m, n, cap, B):
    wl = blob(m)
    for mp in ("tp", "pp"):
        plan = mapping.build(wl, B, 63, n, cap, mp)
        r = timing.estimate(hw, plan, B)
        assert r["perfect"].cycles <= r["pipelined"].cycles * (1 + 1e-9) + 1e-6, (mp,)
        assert r["pipelined"].cycles <= r["no_overlap"].cycles * (1 + 1e-9) + 1e-6, (mp,)


BW_KNOBS = dict(sbus_bytes=2, sp_port_bytes=2, hbm_bytes=2, dma_bytes=2, tile_port_bytes=2,
                dma_outstanding=2, d2d_frames=2, d2d_outstanding=2, fp32_ops=2, vec_int8_macs=2)


@pytest.mark.parametrize("knob", sorted(BW_KNOBS))
def test_monotone_in_bandwidth(hw, knob):
    wl = blob("stories15M")
    for n, cap, B in itertools.product([1, 2, 4], [32e6, 4e6, 0.5e6], [1, 4]):
        plan = mapping.build(wl, B, 63, n, cap, "tp")
        base = timing.estimate(hw, plan, B)
        more = timing.estimate(hw.with_(**{knob: getattr(hw, knob) * BW_KNOBS[knob]}), plan, B)
        for k in base:
            assert more[k].cycles <= base[k].cycles * (1 + 1e-9), (knob, n, cap, B, k)


# ----------------------------------------------------------------- gate 4
def test_d2d_reproduces_measured_rate(hw):
    # UCIE_LINK_MODEL_RESULTS.md s3, 1 GHz numbers: 32 in flight / ~175 RTT = 0.18 beats/cycle,
    # and the 0.5 frames/cycle limit does not bind
    h = hw.with_(d2d_rtt=175)
    beats = h.d2d_bw() / h.d2d_beat_bytes
    assert beats == pytest.approx(0.183, abs=0.002)
    assert beats < h.d2d_frames


def test_measured_matmul_rate_interpolates_and_clamps():
    from perfmodel.timing import measured_matmul_rate
    t = {1: 8.0, 2: 10.0, 4: 13.0, 16: 16.0}
    assert measured_matmul_rate(t, 1) == 8.0
    assert measured_matmul_rate(t, 3) == 11.5
    assert measured_matmul_rate(t, 10) == 14.5
    assert measured_matmul_rate(t, 64) == 16.0


def test_matmul_macs_table_overrides_formula():
    from perfmodel.hw import HW
    from perfmodel.timing import compute_cycles
    from perfmodel.workload import Config, Workload
    from perfmodel.mapping import Task
    hw = HW.load("iris_nominal.yaml").with_(matmul_macs={1: 4.0}, n_tiles=1, op_overhead=0)
    wl = Workload.from_config(Config(dim=64, hidden=192, layers=1, heads=4, kv_heads=4,
                                     vocab=512, seq_len=64, gs=32))
    op = next(o for o in wl.ops(1, 0) if o.kind == "matmul")
    assert compute_cycles(hw, Task(op=op, loads=[]), 1) == op.int8_macs / 4.0


def test_kv_is_direct_read_by_default():
    # plans/M4.md S5: attention reads K/V in place, so KV bytes are compute-path
    # traffic ("spd"/"hbmd"), never DMA jobs.
    wl = blob("stories15M")
    for cap, home in ((INF, "spd"), (0.0, "hbmd")):
        plan = mapping.build(wl, 1, 63, 1, cap, "tp")
        attn = [it for it in plan.segments[0].program if isinstance(it, Task) and it.op.kind == "attn"]
        assert attn and all(s == home for it in attn for _, s in it.loads + it.stores)
        assert all(not timing.dma_loads(it) and not timing.dma_stores(it) for it in attn)
