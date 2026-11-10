#!/usr/bin/env python3
"""M6 gate 8 (hosted): rank 0's layer output of a TP emulation run (gptoss -O) vs HF
(the gate-1 measure) and vs the single-chip C run (same args).
  gos_tp_check.py <tp x.f32> <single-chip x.f32> --dump models/dumps/20b --layer 13 --pos0 2048 --B 4"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("tp"); ap.add_argument("single")
ap.add_argument("--dump", required=True); ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--pos0", type=int, required=True); ap.add_argument("--B", type=int, required=True)
a = ap.parse_args()
t = np.fromfile(a.tp, np.float32).reshape(-1, a.B, 2880)
s = np.fromfile(a.single, np.float32).reshape(-1, a.B, 2880)
hf = np.load(f"{a.dump}/L{a.layer}_x_out.npy", mmap_mode="r")
r_hf, r_1 = [], []
for i in range(t.shape[0]):
    for b in range(a.B):
        h = np.asarray(hf[b, a.pos0 + i], np.float64)
        r_hf.append(np.linalg.norm(t[i, b] - h) / np.linalg.norm(h))
        r_1.append(np.linalg.norm(t[i, b].astype(np.float64) - s[i, b]) / np.linalg.norm(s[i, b]))
print(json.dumps(dict(tokens=len(r_hf), vs_hf_max=max(r_hf), vs_hf_mean=float(np.mean(r_hf)),
                      vs_single_max=max(r_1), vs_single_mean=float(np.mean(r_1)))))
