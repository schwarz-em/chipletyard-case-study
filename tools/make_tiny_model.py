#!/usr/bin/env python3
"""Make the tiny random-weight model for RTL sim / FireSim metasim correctness
checks (plans/M2.md, W3).

Upstream llama2.c's own Transformer (model.py) with a fixed seed and its default
init, shaped like a TinyStories model but small enough that every llm-bm code
path (int8 matmuls with the Q8_0 epilogue, attention, RoPE, softmax, SiLU,
classifier, argmax) runs in a few million instructions per token:

    dim 64, hidden 192, 2 layers, 4 heads (head size 16), 4 kv heads,
    vocab 512, seq_len 64, separate (untied) classifier, Q8_0 group size 32

Writes, under --out (default models/):
    tiny.pt              the checkpoint (model_args + state_dict), for re-export
    q8/tiny_q80.bin      upstream v2 (Q8_0) export: what runq.c / the goldens use
    blob/tiny.lbm        llm-bm blob (tools/pack_blob.py)
    tiny_tokenizer.bin   512-entry tokenizer for runq.c -z and llm-bm's prompt table

The weights are random, so the generated text is gibberish: this model checks
that hardware matches upstream runq.c bit for bit, nothing else. Two input
tweaks keep unmodified runq.c working on it:
  - tokenizer: runq.c reads the first vocab_size entries, but its encoder always
    prepends the " " token (id 29871 in tokenizer.bin, outside the first 512).
    tiny_tokenizer.bin is entries 0..511 with 259 ("  ", score -1e9) replaced by
    " " (same score, as 29871 has). Prompts become byte tokens plus a few merges.
  - BOS: runq.c stops when it generates token 1. The random model predicts it at
    once, so the classifier is untied from the embedding and its BOS row zeroed
    (logit 0, below the max over the other 511). This also exercises the
    non-shared classifier path, which the TinyStories models never use.
Build llm-bm with PROMPT_VOCAB=512 and this tokenizer (automatic for MODEL=tiny).

Usage: .venv/bin/python tools/make_tiny_model.py [--out models] [--seed 0]
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UPSTREAM = os.path.join(ROOT, "third_party", "llama2.c")
sys.path.insert(0, UPSTREAM)

import torch  # noqa: E402
import export  # noqa: E402  (upstream export.py)
from model import ModelArgs, Transformer  # noqa: E402  (upstream model.py)

ARGS = dict(dim=64, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=512,
            multiple_of=32, max_seq_len=64, dropout=0.0)
GROUP_SIZE = 32
SPACE_SLOT = 259   # "  " in tokenizer.bin; becomes " " in tiny_tokenizer.bin


def write_tiny_tokenizer(src, dst, vocab):
    with open(src, "rb") as f:
        max_len = struct.unpack("<i", f.read(4))[0]
        toks = []
        for _ in range(vocab):
            score = struct.unpack("<f", f.read(4))[0]
            n = struct.unpack("<i", f.read(4))[0]
            toks.append((score, f.read(n)))
    assert toks[SPACE_SLOT][1] == b"  ", toks[SPACE_SLOT]
    assert all(t[1] != b" " for t in toks)
    toks[SPACE_SLOT] = (toks[SPACE_SLOT][0], b" ")
    with open(dst, "wb") as f:
        f.write(struct.pack("<i", max_len))
        for score, b in toks:
            f.write(struct.pack("<fi", score, len(b)))
            f.write(b)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    model = Transformer(ModelArgs(**ARGS))
    model.eval()
    # Untie the classifier and zero its BOS row (see module docstring).
    model.output.weight = torch.nn.Parameter(model.tok_embeddings.weight.detach().clone())
    with torch.no_grad():
        model.output.weight[1].zero_()
    hidden = model.layers[0].feed_forward.w1.weight.shape[0]
    for name, n in (("dim", ARGS["dim"]), ("hidden_dim", hidden)):
        if n % GROUP_SIZE:
            sys.exit(f"group size {GROUP_SIZE} does not divide {name}={n}")
    assert hidden == 192, hidden

    os.makedirs(os.path.join(a.out, "q8"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "blob"), exist_ok=True)
    pt = os.path.join(a.out, "tiny.pt")
    q8 = os.path.join(a.out, "q8", "tiny_q80.bin")
    blob = os.path.join(a.out, "blob", "tiny.lbm")
    tok = os.path.join(a.out, "tiny_tokenizer.bin")

    torch.save({"model_args": ARGS, "model": model.state_dict(), "seed": a.seed}, pt)
    export.version2_export(model, q8, group_size=GROUP_SIZE)
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools", "pack_blob.py"), q8, blob], check=True)

    write_tiny_tokenizer(os.path.join(UPSTREAM, "tokenizer.bin"), tok, ARGS["vocab_size"])

    for p in (pt, q8, blob, tok):
        print(f"{sha256(p)}  {os.path.relpath(p, ROOT)}  ({os.path.getsize(p)} bytes)")


if __name__ == "__main__":
    main()
