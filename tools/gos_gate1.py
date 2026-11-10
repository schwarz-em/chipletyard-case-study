#!/usr/bin/env python3
"""M6 gate 1 (plans/M6.md): the hosted C reference layer vs Hugging Face.

Runs `gptoss <image> -w w -b B -n ntok -O out.f32` for every window of the
image, then compares with the S4 dump:
  - layer output x_out: relative L2 error per token, ||ours - hf|| / ||hf||, and
    the same on the layer's update (x_out - x_in), which the residual can't hide;
  - routing: the ROUTE top-k set vs HF's top-k ids, per token.
Pass: max relative error on x_out <= 1e-2 and top-k sets equal at >= 99% of tokens.

  gos_gate1.py --bin llm-bm/build/host/gptoss --image models/gos/20b-L13.gos \
      --dump models/dumps/20b [--out results/m6/gate1/L13.json]
"""
import argparse, json, subprocess, tempfile, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out")
    ap.add_argument("--extra", default="", help="extra binary args, e.g. for TP emulation")
    a = ap.parse_args()
    info = json.load(open(a.image + ".json"))
    L, B, ntok, wins = info["layer"], info["nseq"], info["ntok"], info["wins"]
    x_in = np.load(f"{a.dump}/L{L}_x_in.npy", mmap_mode="r")
    x_out = np.load(f"{a.dump}/L{L}_x_out.npy", mmap_mode="r")
    rid = np.load(f"{a.dump}/route_ids.npy")[L]
    res = dict(layer=L, image=a.image, windows=[])
    worst, agree, tot = 0.0, 0, 0
    for w, p0 in enumerate(wins):
        with tempfile.TemporaryDirectory() as td:
            of = os.path.join(td, "o.f32")
            out = subprocess.run([a.bin, a.image, "-w", str(w), "-b", str(B), "-n", str(ntok), "-q", "-O", of]
                                 + a.extra.split(), capture_output=True, text=True, check=True).stdout
            ours = np.fromfile(of, np.float32).reshape(ntok, B, -1)
        routes = {}
        for ln in out.splitlines():
            if ln.startswith("ROUTE"):
                f = ln.split()
                routes[(int(f[1]), int(f[2]))] = set(map(int, f[3:3 + info.get("top_k", 4)]))
        rel, rel_d, agr = [], [], 0
        for i in range(ntok):
            for b in range(B):
                hf = np.asarray(x_out[b, p0 + i], np.float64)
                xi = np.asarray(x_in[b, p0 + i], np.float64)
                o = ours[i, b].astype(np.float64)
                rel.append(np.linalg.norm(o - hf) / np.linalg.norm(hf))
                rel_d.append(np.linalg.norm((o - xi) - (hf - xi)) / np.linalg.norm(hf - xi))
                agr += routes[(b, p0 + i)] == set(rid[b, p0 + i].tolist())
        n = ntok * B
        worst = max(worst, max(rel)); agree += agr; tot += n
        res["windows"].append(dict(pos0=p0, tokens=n, rel_max=max(rel), rel_mean=float(np.mean(rel)),
                                   upd_rel_max=max(rel_d), upd_rel_mean=float(np.mean(rel_d)), topk_agree=agr))
        print(f"L{L} pos0={p0}: x_out rel err max {max(rel):.2e} mean {np.mean(rel):.2e}; "
              f"update rel err max {max(rel_d):.2e} mean {np.mean(rel_d):.2e}; top-k agree {agr}/{n}")
    res.update(rel_max=worst, topk_agree=agree, tokens=tot,
               passed=bool(worst <= 1e-2 and agree >= 0.99 * tot))
    print(f"GATE1 L{L} {'PASS' if res['passed'] else 'FAIL'} rel_max {worst:.2e} top-k {agree}/{tot}")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
