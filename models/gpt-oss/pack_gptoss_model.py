#!/usr/bin/env python3
"""Whole-model GPT-OSS image for one chip (plans/M7.md W1/W3; layout: llm-bm/include/gptoss_model.h).

  pack_gptoss_model.py --model models/gpt-oss-20b --dump models/dumps/20b-all \
      --tp N --rank r [--pos0 2048] [--nseq 4] [--ntok 17] [--jobs 8] -o 20b-tp8-r0.gosm

Container ('GOSM'), little-endian, every part 4096-byte aligned:
  [0, 4096)        GosmHeader (offsets from the container start)
  layer l          a GOS layer image (tools/pack_gptoss.py --layer l --tp N --rank r
                   --windows pos0): this rank's shard of layer l, plus the HF K/V of
                   positions 0 .. pos0-1 (the prefilled cache) and x_in of the timed tokens
  cls              a GOS classifier image (this rank's vocab rows of lm_head, Q8_0)
  emb              embed_tokens, bf16 [vocab][hidden], exact (every rank: full table)
  norm             model.norm.weight, f32 [hidden]
  tok              int32 [nseq][ntok + 1]: tokens at positions pos0 .. pos0 + ntok
                   (teacher forcing feeds tok[b][i] at step i)
  hf               int32 [nseq][ntok]: HF's argmax at positions pos0 .. pos0 + ntok - 1
                   (the next token HF predicts; fp32 HF, cls_argmax of the dump)
The layer and classifier parts are built by pack_gptoss.py (subprocesses, --jobs at a time).
"""
import argparse, json, os, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAGIC, VERSION, HDR, MAXL = 0x4D534F47, 1, 4096, 32           # 'GOSM'
HDR_FMT = struct.Struct("<II" + "10i" + "6i" + f"{MAXL}Q{MAXL}Q" + "7Q")


def align(n, a=4096):
    return (n + a - 1) // a * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--pos0", type=int, default=2048)
    ap.add_argument("--nseq", type=int, default=4)
    ap.add_argument("--ntok", type=int, default=17)
    ap.add_argument("--layers", type=int, default=0, help="pack only the first L layers (debug; 0 = all)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tmp", default=None, help="directory for the per-layer parts (default: next to -o)")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()

    cfg = json.load(open(f"{a.model}/config.json"))
    meta = json.load(open(f"{a.dump}/meta.json"))
    H, V = cfg["hidden_size"], cfg["vocab_size"]
    L = a.layers or cfg["num_hidden_layers"]
    missing = [l for l in range(L) if not os.path.exists(f"{a.dump}/L{l}_k.npy")]
    if missing:
        sys.exit(f"dump {a.dump} lacks K/V for layers {missing}")
    if a.pos0 not in meta["cls_t"] or a.pos0 + a.ntok - 1 not in meta["cls_t"]:
        sys.exit(f"dump has no classifier window covering positions {a.pos0} .. {a.pos0 + a.ntok - 1}")
    if a.pos0 + a.ntok + 1 > meta["T"] or a.nseq > meta["P"]:
        sys.exit("dump too short or too few passages")

    tmp = a.tmp or os.path.dirname(os.path.abspath(a.o))
    os.makedirs(tmp, exist_ok=True)
    tag = os.path.basename(a.o)
    py = sys.executable
    common = ["--model", a.model, "--dump", a.dump, "--tp", str(a.tp), "--rank", str(a.rank),
              "--nseq", str(a.nseq), "--ntok", str(a.ntok)]
    parts = [(f"L{l}", ["--layer", str(l), "--windows", str(a.pos0)]) for l in range(L)] + [("cls", ["--cls"])]

    def build(p):
        name, args = p
        out = f"{tmp}/{tag}.{name}.gos"
        r = subprocess.run([py, f"{HERE}/pack_gptoss.py", *common, *args, "-o", out],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"pack_gptoss.py {name} failed:\n{r.stderr[-2000:]}")
        return name, out

    with ThreadPoolExecutor(a.jobs) as ex:
        built = dict(ex.map(build, parts))

    # the classifier part's cls_x must be the pos0 window: pack_gptoss --cls takes the
    # first --ntok classifier positions, so repack cls_x when pos0 is a later window
    ci = meta["cls_t"].index(a.pos0)

    import torch
    from safetensors import safe_open
    idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]

    def tensor(name):
        with safe_open(f"{a.model}/{idx[name]}", "pt") as f:
            return f.get_tensor(name)

    emb = tensor("model.embed_tokens.weight")
    assert emb.dtype == torch.bfloat16 and tuple(emb.shape) == (V, H), (emb.dtype, emb.shape)
    emb_bytes = emb.contiguous().view(torch.int16).numpy().tobytes()
    norm = tensor("model.norm.weight").float().numpy().astype(np.float32)
    toks = np.load(f"{a.dump}/tokens.npy")[:a.nseq, a.pos0:a.pos0 + a.ntok + 1].astype(np.int32)
    hf = np.load(f"{a.dump}/cls_argmax.npy")[:a.nseq, ci:ci + a.ntok].astype(np.int32)

    with open(a.o, "wb") as f:
        f.write(b"\0" * HDR)
        off = HDR

        def put(data_or_path):
            nonlocal off
            o = off
            if isinstance(data_or_path, str):
                with open(data_or_path, "rb") as src:
                    while True:
                        b = src.read(1 << 26)
                        if not b: break
                        f.write(b); off += len(b)
            else:
                f.write(data_or_path); off += len(data_or_path)
            pad = align(off) - off
            f.write(b"\0" * pad); off += pad
            return o, off - o

        lo, lb = [0] * MAXL, [0] * MAXL
        for l in range(L):
            lo[l], lb[l] = put(built[f"L{l}"])
        cls_path = built["cls"]
        if ci:
            cls_path = repack_cls_x(cls_path, a.dump, a.nseq, a.ntok, ci, H)
        cls_o, cls_b = put(cls_path)
        emb_o, _ = put(emb_bytes)
        norm_o, _ = put(norm.tobytes())
        tok_o, _ = put(toks.tobytes())
        hf_o, _ = put(hf.tobytes())
        total = off
        hdr = HDR_FMT.pack(MAGIC, VERSION, L, a.tp, a.rank, H, V, a.nseq, a.ntok, a.pos0, cfg["num_attention_heads"],
                           cfg["num_key_value_heads"], *([0] * 6), *lo, *lb,
                           cls_o, cls_b, emb_o, norm_o, tok_o, hf_o, total)
        f.seek(0)
        f.write(hdr)
    for p in set(built.values()) | {cls_path}:
        os.remove(p)
        if os.path.exists(p + ".json"): os.remove(p + ".json")
    info = dict(out=a.o, bytes=total, layers=L, tp=a.tp, rank=a.rank, pos0=a.pos0, nseq=a.nseq, ntok=a.ntok,
                emb_bytes=len(emb_bytes), tokens=toks.tolist(), hf_argmax=hf.tolist())
    json.dump(info, open(a.o + ".json", "w"), indent=1)
    print(f"{a.o}: {total} bytes ({total / 2**30:.2f} GiB), {L} layers, tp {a.rank}/{a.tp}, pos0 {a.pos0}")


def repack_cls_x(path, dump, nseq, ntok, ci, H):
    """Rewrite the GT_CLS_X payload of a classifier image with the window starting at cls_t[ci]."""
    data = bytearray(open(path, "rb").read())
    hdr = struct.Struct("<II" + "i" * 12 + "4f" + "i" + "3i4i" + "6i" + "16i")
    n_tensors = hdr.unpack_from(data, 0)[18]
    ent = struct.Struct("<12Q")
    for i in range(n_tensors):
        e = ent.unpack_from(data, hdr.size + i * ent.size)
        if e[0] == 23:                                          # GT_CLS_X
            x = np.load(f"{dump}/cls_x.npy", mmap_mode="r")[:nseq, ci:ci + ntok]
            b = np.ascontiguousarray(x, np.float32).tobytes()
            assert len(b) == e[5], (len(b), e[5])
            data[e[4]:e[4] + e[5]] = b
    out = path + ".w.gos"
    open(out, "wb").write(data)
    return out


if __name__ == "__main__":
    main()
