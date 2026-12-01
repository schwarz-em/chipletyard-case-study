#!/usr/bin/env python3
"""GPT-OSS activation dumps for M6 (plans/M6.md S4).

One teacher-forced forward pass of the Hugging Face model (fp32, CPU, eager
attention) over P real passages of T tokens each (wikitext-103 test articles).
Nothing is generated. For the chosen layers it records, per passage and token:
  x_in   [P, T, H]  f32   the layer's input hidden state (the timed inputs)
  k, v   [P, T, KV] f32   post-RoPE keys and the values (the KV cache)
  x_out  [P, T, H]  f32   the layer's output (gate 1 compares against it)
  rlog   [P, T, E]  f32   router logits
For every layer: top-k ids [L, P, T, k] int16 and gates [L, P, T, k] f32
(routing statistics for placement, D4, and the perf model). For the
classifier: the final-norm output and the argmax at the timed positions
(--cls-pos).

Output: <out>/meta.json, <out>/L<l>_{x_in,k,v,x_out,rlog}.npy,
<out>/route_{ids,gates}.npy, <out>/cls_{x,argmax}.npy, <out>/tokens.npy.

Usage: dump_gptoss.py --model models/gpt-oss-20b --out models/dumps/20b \
           --layers 12 13 [--passages 8 --tokens 2112]
120B: --per-layer loads one decoder layer at a time (plans/M6.md S4).
"""
import argparse, json, os, re, sys, time
import numpy as np


def passages(path, tok, P, T):
    import pyarrow.parquet as pq
    lines = pq.read_table(path).column("text").to_pylist()
    arts, cur = [], []
    for ln in lines:
        if re.match(r"^ = [^=].* = \n$", ln):
            if cur: arts.append("".join(cur))
            cur = [ln.strip(" =\n") + "\n"]
        elif cur:
            cur.append(ln)
    if cur: arts.append("".join(cur))
    out, names = [], []
    for a in arts:
        a = (a.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
              .replace(" ,", ",").replace(" .", ".").replace(" 's", "'s"))
        ids = tok(a, add_special_tokens=False)["input_ids"]
        if len(ids) >= T:
            out.append(ids[:T]); names.append(a.split("\n", 1)[0])
        if len(out) == P: break
    if len(out) < P: sys.exit(f"only {len(out)} articles have >= {T} tokens")
    return np.array(out, dtype=np.int64), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "text/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"))
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--passages", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2112)
    ap.add_argument("--cls-pos", type=int, nargs="+", default=[128, 2048], help="first timed position of each window")
    ap.add_argument("--cls-n", type=int, default=17, help="tokens per timed window (warm-up + 16)")
    ap.add_argument("--tokens-file", help="token ids .npy [P, T] instead of wikitext passages "
                    "(plans/M7.md: chat prompt + HF's greedy answer, tools/make_chat_tokens.py)")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--no-cls", action="store_true", help="stop after max(--layers): skip the classifier dump")
    ap.add_argument("--per-layer", action="store_true",
                    help="load one decoder layer at a time (120B: the fp32 model doesn't fit in RAM); "
                         "runs all layers for routing statistics, no classifier dump")
    a = ap.parse_args()
    if a.per_layer:
        return per_layer(a)

    import torch
    from transformers import AutoTokenizer, AutoConfig, GptOssForCausalLM, Mxfp4Config
    from transformers.models.gpt_oss import modeling_gpt_oss as mg
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    if a.tokens_file:                                     # explicit token ids [P, T] (M7 chat prompts)
        ids = np.load(a.tokens_file).astype(np.int64)
        names = [f"{os.path.basename(a.tokens_file)}[{i}]" for i in range(ids.shape[0])]
    else:
        ids, names = passages(a.text, tok, a.passages, a.tokens)
    P, T = ids.shape
    np.save(f"{a.out}/tokens.npy", ids)
    cfg = AutoConfig.from_pretrained(a.model)
    L = cfg.num_hidden_layers
    lmax = L - 1 if not a.no_cls else max(a.layers)

    t0 = time.time()
    model = GptOssForCausalLM.from_pretrained(
        a.model, quantization_config=Mxfp4Config(dequantize=True),
        dtype=torch.bfloat16, attn_implementation="eager")
    model.model.layers = model.model.layers[:lmax + 1]
    model = model.float().eval()
    print(f"loaded in {time.time() - t0:.0f} s; layers 0..{lmax}", flush=True)

    H, KV, E, K = cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, cfg.num_local_experts, cfg.num_experts_per_tok
    keep = set(a.layers)
    buf = {l: {n: np.zeros((P, T, w), np.float32) for n, w in
               (("x_in", H), ("k", KV), ("v", KV), ("x_out", H), ("rlog", E))} for l in keep}
    r_ids = np.zeros((lmax + 1, P, T, K), np.int16)
    r_gates = np.zeros((lmax + 1, P, T, K), np.float32)
    cls_t = [p + i for p in a.cls_pos for i in range(a.cls_n) if p + i < T]
    cls_x = np.zeros((P, len(cls_t), H), np.float32)
    cls_am = np.zeros((P, len(cls_t)), np.int64)
    cur = {"p": 0, "pos": None, "cs": None}

    hooks = []
    for l, layer in enumerate(model.model.layers):
        def pre(mod, args, kwargs, l=l):
            if l in keep:
                buf[l]["x_in"][cur["p"]] = args[0][0].numpy() if args else kwargs["hidden_states"][0].numpy()
            if l == 0: cur["cs"] = kwargs["position_embeddings"]
        def post(mod, args, kwargs, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            if l in keep: buf[l]["x_out"][cur["p"]] = o[0].numpy()
        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(layer.register_forward_hook(post, with_kwargs=True))
        def rhook(mod, args, out, l=l):
            logits, scores, idx = out
            r_ids[l, cur["p"]] = idx.numpy()
            r_gates[l, cur["p"]] = scores.numpy()
            if l in keep: buf[l]["rlog"][cur["p"]] = logits.numpy()
        hooks.append(layer.mlp.router.register_forward_hook(rhook))
        if l in keep:
            hd = cfg.head_dim
            def khook(mod, args, out, l=l):
                k = out.view(1, T, -1, hd).transpose(1, 2)     # (1, kvh, T, hd), HF's layout
                cos, sin = cur["cs"]
                k = mg._apply_rotary_emb(k, cos.unsqueeze(1), sin.unsqueeze(1))   # as apply_rotary_pos_emb
                buf[l]["k"][cur["p"]] = k.transpose(1, 2).reshape(T, -1).numpy()
            def vhook(mod, args, out, l=l):
                buf[l]["v"][cur["p"]] = out[0].numpy()
            hooks.append(layer.self_attn.k_proj.register_forward_hook(khook))
            hooks.append(layer.self_attn.v_proj.register_forward_hook(vhook))

    with torch.no_grad():
        for p in range(P):
            cur["p"] = p
            t1 = time.time()
            hs = model.model(input_ids=torch.from_numpy(ids[p:p + 1]), use_cache=False).last_hidden_state
            if not a.no_cls:
                xs = hs[0, cls_t]
                cls_x[p] = xs.numpy()
                cls_am[p] = model.lm_head(xs).argmax(-1).numpy()
            print(f"passage {p} ({names[p]!r}) {time.time() - t1:.0f} s", flush=True)

    for l in keep:
        for n, arr in buf[l].items(): np.save(f"{a.out}/L{l}_{n}.npy", arr)
    np.save(f"{a.out}/route_ids.npy", r_ids)
    np.save(f"{a.out}/route_gates.npy", r_gates)
    if not a.no_cls:
        np.save(f"{a.out}/cls_x.npy", cls_x)
        np.save(f"{a.out}/cls_argmax.npy", cls_am)
    meta = dict(model=a.model, text=a.text, passages=names, P=P, T=T, layers=sorted(keep),
                layers_run=lmax + 1, cls_t=cls_t, layer_types=cfg.layer_types,
                torch=torch.__version__, transformers=__import__("transformers").__version__,
                precision="fp32 compute; MXFP4 experts dequantized (exact in bf16), bf16 tensors upcast")
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print("done", flush=True)


def per_layer(a):
    """Same dumps as main() (minus the classifier), one fp32 decoder layer at a time.
    Each layer runs inside a one-layer GptOssModel shell (HF's own masks, rotary and
    layer code), fed the previous layer's outputs for every passage."""
    import torch, copy
    from safetensors import safe_open
    from transformers import AutoTokenizer, AutoConfig
    from transformers.models.gpt_oss import modeling_gpt_oss as mg
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.tokens_file:                                     # explicit token ids [P, T] (M7 chat prompts)
        ids = np.load(a.tokens_file).astype(np.int64)
        names = [f"{os.path.basename(a.tokens_file)}[{i}]" for i in range(ids.shape[0])]
    else:
        ids, names = passages(a.text, tok, a.passages, a.tokens)
    P, T = ids.shape
    np.save(f"{a.out}/tokens.npy", ids)
    cfg = AutoConfig.from_pretrained(a.model)
    cfg._attn_implementation = "eager"
    L, H = cfg.num_hidden_layers, cfg.hidden_size
    KV, E, K = cfg.num_key_value_heads * cfg.head_dim, cfg.num_local_experts, cfg.num_experts_per_tok
    idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    handles = {}
    def get(name):
        f = f"{a.model}/{idx[name]}"
        if f not in handles: handles[f] = safe_open(f, "pt")
        return handles[f].get_tensor(name)
    emb = get("model.embed_tokens.weight").float()
    hs = emb[torch.from_numpy(ids)]                       # [P, T, H] fp32
    del emb
    keep = set(a.layers)
    r_ids = np.zeros((L, P, T, K), np.int16)
    r_gates = np.zeros((L, P, T, K), np.float32)
    c1 = copy.deepcopy(cfg); c1.num_hidden_layers = 1
    for l in range(L):
        t0 = time.time()
        c1.layer_types = [cfg.layer_types[l]]
        with torch.device("meta"):
            shell = mg.GptOssModel(c1)
        shell.embed_tokens = None
        layer = mg.GptOssDecoderLayer(cfg, l).float()
        pre = f"model.layers.{l}."
        sd = {}
        for k in layer.state_dict():
            if k.startswith("mlp.experts.") and not k.endswith("_bias"):
                base = pre + k
                sd[k] = convert_moe_packed_tensors(get(base + "_blocks"), get(base + "_scales")).float()
            else:
                sd[k] = get(pre + k).float()
        layer.load_state_dict(sd)
        del sd
        shell.layers = torch.nn.ModuleList([layer])
        shell.norm = mg.GptOssRMSNorm(H, eps=cfg.rms_norm_eps)
        shell.rotary_emb = mg.GptOssRotaryEmbedding(config=c1)
        shell.eval()
        cur = {"p": 0, "cs": None}
        out = torch.empty_like(hs)
        buf = {n: np.zeros((P, T, w), np.float32) for n, w in
               (("k", KV), ("v", KV), ("rlog", E))} if l in keep else None
        hk = []
        def pre_h(mod, args, kwargs):
            cur["cs"] = kwargs["position_embeddings"]
        def post_h(mod, args, kwargs, o):
            out[cur["p"]] = (o[0] if isinstance(o, tuple) else o)[0]
        def rhook(mod, args, o):
            logits, scores, ix = o
            r_ids[l, cur["p"]] = ix.numpy(); r_gates[l, cur["p"]] = scores.numpy()
            if buf is not None: buf["rlog"][cur["p"]] = logits.numpy()
        hk += [layer.register_forward_pre_hook(pre_h, with_kwargs=True),
               layer.register_forward_hook(post_h, with_kwargs=True),
               layer.mlp.router.register_forward_hook(rhook)]
        if buf is not None:
            hd = cfg.head_dim
            def khook(mod, args, o):
                k = o.view(1, T, -1, hd).transpose(1, 2)
                cos, sin = cur["cs"]
                k = mg._apply_rotary_emb(k, cos.unsqueeze(1), sin.unsqueeze(1))
                buf["k"][cur["p"]] = k.transpose(1, 2).reshape(T, -1).numpy()
            def vhook(mod, args, o):
                buf["v"][cur["p"]] = o[0].numpy()
            hk += [layer.self_attn.k_proj.register_forward_hook(khook),
                   layer.self_attn.v_proj.register_forward_hook(vhook)]
        with torch.no_grad():
            for p in range(P):
                cur["p"] = p
                shell(inputs_embeds=hs[p:p + 1], use_cache=False)
        if buf is not None:
            np.save(f"{a.out}/L{l}_x_in.npy", hs.numpy())
            np.save(f"{a.out}/L{l}_x_out.npy", out.numpy())
            for n, arr in buf.items(): np.save(f"{a.out}/L{l}_{n}.npy", arr)
        for h_ in hk: h_.remove()
        hs = out
        del layer, shell
        print(f"layer {l} ({cfg.layer_types[l]}) {time.time() - t0:.0f} s", flush=True)
    np.save(f"{a.out}/route_ids.npy", r_ids)
    np.save(f"{a.out}/route_gates.npy", r_gates)
    meta = dict(model=a.model, text=a.text, passages=names, P=P, T=T, layers=sorted(keep), layers_run=L,
                cls_t=[], layer_types=cfg.layer_types, per_layer=True,
                torch=torch.__version__, transformers=__import__("transformers").__version__,
                precision="fp32 compute, one decoder layer at a time; MXFP4 experts dequantized (exact)")
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
