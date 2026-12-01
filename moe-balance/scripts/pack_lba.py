#!/usr/bin/env python3
"""LBA Phase 2 per-chip images (plans/LBA.md; layout: llm-bm/include/lba_img.h).

  pack_lba.py --model <gpt-oss-20b HF dir> --xin <dump dir with L{22,4,15}_x_in.npy> --out <dir>
              [--layers 22 4 15] [--Bs 2 4 8 16]
              [--steps 8]                      # real GPT-OSS-20B weights, 8 chips
  pack_lba.py --small --out models/lba-small [--nchip 2]   # synthetic H = I = 384, for Spike/metasim

Weights: MXFP4 experts -> exact Q8_0 (pack_gptoss.mxfp4_q8), gate/up de-interleaved per slice.
Steps: the tokens lba.py replays (steps_for: B tokens per step, t0 = 200, stride 37), routed by
models/dumps/20b/route_ids.npy. MoE input: not dumped, so a stand-in: the block input x_in
(models/dumps/20b-all, passage p % 4) through the layer's post-attention RMSNorm, quantized
Q8_0 here (the chip uses these bytes as they are). Reference: fp64 from the same Q8 inputs and
weights, the intermediate quantized like k_quantize_q8 (scale max|x|/127, round half even).
Placement: frequency-balanced (lba.placement_by_freq) per layer, as the planners assume.
"""
import argparse, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "models", "gpt-oss"))   # pack_gptoss.py
import lba  # noqa: E402

RB, GS, SU_G = 32, 32, 6              # rows per block, group size, groups per slice
MAGIC, VERSION = 0x3141424C, 1
MAXL, MAXB, MAXS, E, EPC, KMAX = 4, 4, 16, 32, 4, 16
HDR_BYTES = 65536
T0, STRIDE = 200, 37


def rb_bytes(ng):
    return ng * 1024 + ((ng * 128 + 255) & ~255)


def recs(q, sc, rb0, rb1, g0, g1):
    """Packed records (src/kernels_pack.h) of row blocks [rb0, rb1), groups [g0, g1)."""
    nb, ng = rb1 - rb0, g1 - g0
    qb = q[rb0 * RB:rb1 * RB, g0 * GS:g1 * GS].reshape(nb, RB, ng, GS).transpose(0, 2, 3, 1)   # [rb][g][k][r]
    sb = sc[rb0 * RB:rb1 * RB, g0:g1].reshape(nb, RB, ng).transpose(0, 2, 1)                     # [rb][g][r]
    sp = np.ascontiguousarray(sb, np.float32).reshape(nb, -1).view(np.int8)
    pad = (-sp.shape[1]) % 256
    return np.concatenate([qb.reshape(nb, -1), sp, np.zeros((nb, pad), np.int8)], axis=1).tobytes()


class Geo:
    def __init__(self, H, I):
        self.H, self.I = H, I
        self.SU = SU_G * GS
        self.NS = I // self.SU
        self.gu_slg = min(30, H // GS)                    # groups per gu record
        assert (H // GS) % self.gu_slg == 0
        self.gu_nsl = (H // GS) // self.gu_slg
        self.gu_cps = (2 * self.SU // RB) * self.gu_nsl    # gu chunks per slice
        self.dn_p = 5 if (H // RB) % 5 == 0 else 4         # dn row blocks per chunk
        assert (H // RB) % self.dn_p == 0
        self.dn_cps = (H // RB) // self.dn_p
        self.chunk = rb_bytes(self.gu_slg)
        assert self.chunk == self.dn_p * rb_bytes(SU_G) or H != 2880, (self.chunk, self.dn_p * rb_bytes(SU_G))
        self.gu_bytes = self.NS * self.gu_cps * self.chunk
        self.dn_bytes = self.NS * self.dn_cps * self.dn_p * rb_bytes(SU_G)
        self.stride = -(-(self.gu_bytes + self.dn_bytes) // (1 << 20)) << 20

    def pack_expert(self, gu_q, gu_s, dn_q, dn_s):
        """gu_q [2I, H] gate rows then up rows; dn_q [H, I]. Returns the expert's bytes."""
        H, I, SU = self.H, self.I, self.SU
        out = []
        for s in range(self.NS):
            rows = np.r_[s * SU:(s + 1) * SU, I + s * SU:I + (s + 1) * SU]
            q, sc = gu_q[rows], gu_s[rows]
            for rb in range(2 * SU // RB):
                for j in range(self.gu_nsl):
                    out.append(recs(q, sc, rb, rb + 1, j * self.gu_slg, (j + 1) * self.gu_slg))
        assert sum(map(len, out)) == self.gu_bytes
        for s in range(self.NS):
            for rb0 in range(0, H // RB, self.dn_p):
                out.append(recs(dn_q, dn_s, rb0, rb0 + self.dn_p, s * SU_G, (s + 1) * SU_G))
        b = b"".join(out)
        assert len(b) == self.gu_bytes + self.dn_bytes
        return b

    def bgu_order(self, bg):            # [2I] gate then up -> per slice gate, up
        I, SU = self.I, self.SU
        return np.concatenate([np.r_[bg[s * SU:(s + 1) * SU], bg[I + s * SU:I + (s + 1) * SU]] for s in range(self.NS)])


def quant_q8(x):
    """k_quantize_q8 on fp32 rows: scale = max|x|/127 per 32, q = round half even (x / scale)."""
    x = np.asarray(x, np.float32)
    g = x.reshape(x.shape[0], -1, GS)
    sc = (np.abs(g).max(axis=2) / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(sc[..., None] > 0, np.rint(g / sc[..., None]), 0).astype(np.int8)
    return q.reshape(x.shape), sc


def expert_ref(xq, xs, W, alpha=1.702, limit=7.0):
    """fp64 reference of one expert for Q8 inputs (k, H). W: dict of dequantized fp64 arrays."""
    x = (xq.reshape(xq.shape[0], -1, GS).astype(np.float64) * xs[..., None]).reshape(xq.shape)
    hb = x @ W["gu"].T + W["bgu"]
    I = W["dn"].shape[1]
    g, u = np.minimum(hb[:, :I], limit), np.clip(hb[:, I:], -limit, limit)
    h = (u + 1) * g / (1 + np.exp(-alpha * g))
    hq, hs = quant_q8(h.astype(np.float32))
    hd = (hq.reshape(hq.shape[0], -1, GS).astype(np.float64) * hs[..., None]).reshape(hq.shape)
    return (hd @ W["dn"].T + W["bdn"]).astype(np.float32)


def deq(q, sc):
    return (q.reshape(q.shape[0], -1, GS).astype(np.float64) * sc[..., None].astype(np.float64)).reshape(q.shape)


# ------------------------------------------------------------------------------- sources
class RealSource:
    def __init__(self, model, layer):
        from pack_gptoss import Ckpt, mxfp4_q8
        self.mx = mxfp4_q8
        ck = Ckpt(model)
        pre = f"model.layers.{layer}."
        self.gub = ck.get(pre + "mlp.experts.gate_up_proj_blocks")
        self.gus = ck.get(pre + "mlp.experts.gate_up_proj_scales")
        self.gubias = ck.get(pre + "mlp.experts.gate_up_proj_bias")
        self.dnb = ck.get(pre + "mlp.experts.down_proj_blocks")
        self.dns = ck.get(pre + "mlp.experts.down_proj_scales")
        self.dnbias = ck.get(pre + "mlp.experts.down_proj_bias")
        self.rms = ck.get(pre + "post_attention_layernorm.weight").astype(np.float32)
        self.H, self.I = self.dnb.shape[1], self.dnb.shape[2] * 32
        self.cache = {}

    def expert(self, e):
        if e not in self.cache:
            I = self.I
            rows = np.concatenate([np.arange(0, 2 * I, 2), np.arange(1, 2 * I, 2)])
            gq, gs = self.mx(self.gub[e][rows], self.gus[e][rows])
            dq, ds = self.mx(self.dnb[e], self.dns[e])
            self.cache = {e: dict(gu_q=gq, gu_s=gs, dn_q=dq, dn_s=ds,
                                  bgu=self.gubias[e][rows].astype(np.float32), bdn=self.dnbias[e].astype(np.float32))}
        return self.cache[e]


class SmallSource:
    def __init__(self, layer, H=384, I=384):
        self.H, self.I, self.layer = H, I, layer
        self.rms = np.ones(H, np.float32)

    def expert(self, e):
        r = np.random.default_rng(1000 * self.layer + e)
        H, I = self.H, self.I
        return dict(gu_q=r.integers(-12, 13, (2 * I, H), dtype=np.int8),
                    gu_s=np.ldexp(np.float32(1), r.integers(-9, -6, (2 * I, H // GS))).astype(np.float32),
                    dn_q=r.integers(-12, 13, (H, I), dtype=np.int8),
                    dn_s=np.ldexp(np.float32(1), r.integers(-9, -6, (H, I // GS))).astype(np.float32),
                    bgu=r.normal(0, 0.1, 2 * I).astype(np.float32), bdn=r.normal(0, 0.1, H).astype(np.float32))


def tokens_for(ids_l, B, step):
    """The B tokens of one replayed step (lba.steps_for): [(passage, position, top-4 ids)]."""
    P, T, _ = ids_l.shape
    t = T0 + step * STRIDE
    return [(b % P, t + (b // P) * (T // 2), ids_l[b % P, t + (b // P) * (T // 2)]) for b in range(B)]


def write_small_plans(a, steps, place, E_eff, geo, nl, nb, ns):
    """plans-small.h for the protocol smoke test: P0; R (each expert's first slice to the
    other chip, both directions at once); T (half of each expert's tokens to the other chip)."""
    names = ["P0", "R", "T"]
    items, table = [], []
    for li, L in enumerate(a.layers):
        pl = place[L]
        for bi in range(nb):
            for si in range(ns):
                kv = steps[(li, bi, si)]["kv"]
                for nm in names:
                    it = []
                    for e in range(E_eff):
                        k = int(kv[e])
                        if not k:
                            continue
                        o, hlp = pl[e], (pl[e] + 1) % a.nchip
                        if nm == "R":
                            it += [(e, o, hlp, 0, 1, 0, k), (e, o, o, 1, geo.NS, 0, k)]
                        elif nm == "T" and k >= 2:
                            it += [(e, o, hlp, 0, geo.NS, k - k // 2, k), (e, o, o, 0, geo.NS, 0, k - k // 2)]
                        else:
                            it += [(e, o, o, 0, geo.NS, 0, k)]
                    table.append((len(items), len(it), 0))
                    items += it
    with open(f"{a.out}/plans-small.h", "w") as h:
        h.write("// Generated by tools/pack_lba.py --small; do not edit.\n")
        h.write(f"#define LBA_PLAN_L 0\n#define LBA_NPLAN {len(names)}\n#define LBA_NSTEP {ns}\n")
        h.write("static const char *const lba_plan_names[LBA_NPLAN] = { " + ", ".join(f'"{n}"' for n in names) + " };\n")
        h.write(f"static const lba_item_t lba_items[{len(items)}] = {{\n" + "".join(
            "  {" + ", ".join(map(str, x)) + "},\n" for x in items) + "};\n")
        h.write(f"static const lba_plan_t lba_plans[{len(table)}] = {{\n" + "".join(
            f"  {{{x}, {n}, {p}}},\n" for x, n, p in table) + "};\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gpt-oss-20b")
    ap.add_argument("--ids", default=lba.ROUTES)
    ap.add_argument("--xin", default="models/dumps/20b-all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=[22, 4, 15])
    ap.add_argument("--Bs", type=int, nargs="*", default=[2, 4, 8, 16])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--nchip", type=int, default=8)
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    if a.small:
        a.layers = a.layers[:1] if a.layers != [22, 4, 15] else [22]
        a.Bs = [b for b in a.Bs if b <= 4] if a.Bs != [2, 4, 8, 16] else [2, 4]
        a.steps = min(a.steps, 2)
    os.makedirs(a.out, exist_ok=True)
    ids = np.load(a.ids).astype(int)
    nl, nb, ns = len(a.layers), len(a.Bs), a.steps
    assert nl <= MAXL and nb <= MAXB and ns <= MAXS and max(a.Bs) <= KMAX and a.nchip * EPC == E or a.small

    srcs = {L: (SmallSource(L) if a.small else RealSource(a.model, L)) for L in a.layers}
    H, I = srcs[a.layers[0]].H, srcs[a.layers[0]].I
    geo = Geo(H, I)
    epc = E // a.nchip if not a.small else EPC
    if a.small:          # 2 chips x 4 experts = 8 experts; route ids folded to 8
        E_eff = a.nchip * EPC
        ids = ids % E_eff
    else:
        E_eff = E
    place = {L: (lba.placement_by_freq(ids[L]) if not a.small else
                 [e % a.nchip for e in range(E_eff)] + [0] * (E - E_eff)) for L in a.layers}
    print(f"H {H} I {I} NS {geo.NS} chunk {geo.chunk} gu/dn chunks per slice {geo.gu_cps}/{geo.dn_cps} "
          f"expert {geo.gu_bytes + geo.dn_bytes} stride {geo.stride}", flush=True)

    # Steps (shared by all chips): kv, token lists, Q8 inputs; references per expert.
    xin = {L: (np.load(f"{a.xin}/L{L}_x_in.npy", mmap_mode="r") if not a.small else None) for L in a.layers}
    steps = {}
    for li, L in enumerate(a.layers):
        for bi, B in enumerate(a.Bs):
            for si in range(ns):
                toks = tokens_for(ids[L], B, si)
                kv = np.zeros(E, np.uint8)
                tok = np.zeros((E, KMAX), np.uint8)
                for b, (_, _, top) in enumerate(toks):
                    for e in top:
                        tok[e, kv[e]] = b
                        kv[e] += 1
                if a.small:
                    r = np.random.default_rng(7 * li + 13 * bi + si)
                    x = r.normal(0, 1, (B, H)).astype(np.float32)
                else:
                    raw = np.stack([np.asarray(xin[L][p % xin[L].shape[0], t], np.float32) for p, t, _ in toks])
                    x = raw / np.sqrt(np.mean(raw.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-5) * srcs[L].rms
                xq, xs = quant_q8(x.astype(np.float32))
                steps[(li, bi, si)] = dict(kv=kv, tok=tok, xq=xq, xs=xs, B=B)
    # Sanity: the counts match the model's replay.
    for li, L in enumerate(a.layers):
        for bi, B in enumerate(a.Bs):
            ref_kv = lba.steps_for(ids[L], B, T0, ns, STRIDE)
            for si in range(ns):
                assert (steps[(li, bi, si)]["kv"][:E_eff] == ref_kv[si][:E_eff]).all(), (L, B, si)

    # References, once per (layer, expert) over every step it is routed in.
    refs = {}
    for li, L in enumerate(a.layers):
        for e in range(E_eff):
            todo = [(bi, si) for bi in range(nb) for si in range(ns) if steps[(li, bi, si)]["kv"][e]]
            if not todo:
                continue
            ex = srcs[L].expert(e)
            W = dict(gu=deq(ex["gu_q"], ex["gu_s"]), dn=deq(ex["dn_q"], ex["dn_s"]),
                     bgu=ex["bgu"].astype(np.float64), bdn=ex["bdn"].astype(np.float64))
            for bi, si in todo:
                st = steps[(li, bi, si)]
                tk = st["tok"][e, :int(st["kv"][e])]
                refs[(li, bi, si, e)] = expert_ref(st["xq"][tk], st["xs"][tk], W)
        print(f"layer {L}: references done", flush=True)

    if a.small:
        write_small_plans(a, steps, place, E_eff, geo, nl, nb, ns)

    for chip in range(a.nchip):
        path = f"{a.out}/lba-c{chip + 1}.img"
        f = open(path, "wb")
        f.write(b"\0" * HDR_BYTES)
        def put(b, align=4096):
            pos = f.tell()
            pad = (-pos) % align
            f.write(b"\0" * pad)
            pos += pad
            f.write(b)
            return pos
        mine = np.zeros((MAXL, EPC), np.uint8)
        local = np.zeros((MAXL, E), np.uint8)
        place_a = np.zeros((MAXL, E), np.uint8)
        w_off = None
        for li, L in enumerate(a.layers):
            pl = place[L]
            for e in range(E_eff):
                place_a[li, e] = pl[e]
                local[li, e] = sum(1 for x in range(e) if pl[x] == pl[e])
            mine[li] = [e for e in range(E_eff) if pl[e] == chip][:EPC]
        # weights: [layer][local] at w_off + (li * EPC + le) * stride
        for li, L in enumerate(a.layers):
            for le in range(EPC):
                ex = srcs[L].expert(int(mine[li, le]))
                pos = put(geo.pack_expert(ex["gu_q"], ex["gu_s"], ex["dn_q"], ex["dn_s"]), 1 << 20)
                if w_off is None:
                    w_off = pos
                assert pos == w_off + (li * EPC + le) * geo.stride, (pos, w_off)
                if pos + geo.stride > f.tell():
                    f.write(b"\0" * (w_off + (li * EPC + le + 1) * geo.stride - f.tell()))
            print(f"chip {chip + 1} layer {L} experts {list(mine[li])}", flush=True)
        b_stride = (2 * I + H) * 4
        b_off = None
        for li, L in enumerate(a.layers):
            for le in range(EPC):
                ex = srcs[L].expert(int(mine[li, le]))
                pos = put(np.concatenate([geo.bgu_order(ex["bgu"]), ex["bdn"]]).astype(np.float32).tobytes(), 256)
                b_off = pos if b_off is None else b_off
                assert pos == b_off + (li * EPC + le) * b_stride
        act = np.zeros((MAXL, MAXB, MAXS), np.uint64)
        ref = np.zeros((MAXL, MAXB, MAXS, EPC), np.uint64)
        nref = 0
        for (li, bi, si), st in steps.items():
            blk = bytearray(1024)
            blk[0:E] = st["kv"].tobytes()
            blk[64:64 + E * KMAX] = st["tok"].tobytes()
            xs_off = 1024 + -(-st["B"] * H // 256) * 256
            body = st["xq"].tobytes() + b"\0" * (xs_off - 1024 - st["B"] * H) + st["xs"].astype(np.float32).tobytes()
            act[li, bi, si] = put(bytes(blk) + body, 4096)
            L = a.layers[li]
            for le in range(EPC):
                e = int(mine[li, le])
                if (li, bi, si, e) not in refs:
                    continue
                y = refs[(li, bi, si, e)]
                ref[li, bi, si, le] = put(y.tobytes(), 256)
                nref += 1
        size = f.tell()
        hdr = struct.pack("<16I", MAGIC, VERSION, H, I, geo.NS, geo.SU, nl, nb, ns, geo.gu_slg, geo.dn_p,
                          geo.chunk, geo.gu_cps, geo.dn_cps, chip, a.nchip)
        hdr += struct.pack("<4I", *(a.layers + [0] * (MAXL - nl)))
        hdr += struct.pack("<4I", *(a.Bs + [0] * (MAXB - nb)))
        hdr += place_a.tobytes() + local.tobytes() + mine.tobytes()
        hdr += struct.pack("<4Q", geo.stride, w_off, b_off, b_stride)
        hdr += act.tobytes() + ref.tobytes()
        assert len(hdr) <= HDR_BYTES
        f.seek(0)
        f.write(hdr)
        f.close()
        print(f"{path}: {size / 2**20:.1f} MiB, header {len(hdr)} B, {nref} references", flush=True)


if __name__ == "__main__":
    main()
