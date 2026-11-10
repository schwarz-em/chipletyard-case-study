# M6 gate 8: GPT-OSS layer, tensor parallel on F2 (2026-11-10)

Setup:
- Image: m6fix agfi-060c71d03f44d5770 (1 GiB DRAM), q32 conf, f2.48xlarge.
- Plusargs: +d2d_latency=83 +fesvr-step-size=3072.
- Images loaded per node with +loadmem-bin (gate 0b path B).
- Workload: 20B layer 13 (full attention) shards from `tools/pack_gptoss.py --tp N --rank r`, pos 2048..2064, B=1, model routing, 17 steps at C = 0 and C = 16 MiB - 512 KiB (the TP RX area). ELFs and hashes: llm-bm/build-fpga/m6-gate8/MANIFEST.txt.

## N = 3 (M5 all-pairs wiring, direct-push all-reduce): PASS
- XH (hash of x after the layer) identical on all 3 chips at all 34 steps.
- Output vs the hosted TP emulation (reference kernels, llm-bm/test/run_m6_tp_host.sh): x[0] and sum|x| agree to ~1e-5 relative (VME vs scalar kernels).
- FWD 17.76M cycles per step at both capacities (min 17.69M, max 17.90M). The capacity makes no difference: compute-bound at q32.
- HBM bytes per step per chip: 48.6 MB at C = 0, 37.4 MB at 15.5 MiB.

Phases per step, chip 1 (24 q heads) / chip 3 (16 q heads):

| Phase | chip 1 | chip 3 |
|---|---|---|
| attention | 10.30M | 6.46M |
| gate_up | 2.87M | 2.86M |
| down | 1.78M | 1.74M |
| eltwise | 1.17M | 1.16M |
| qkv | 0.72M | 0.48M |
| wo | 0.69M | 0.47M |
| comm (all-reduce) | 0.07M | 4.45M (waiting for the 24-head chips) |

**Finding: attention at pos 2048 costs ~209 cycles per (head, timestep)** (10.30M / 24 heads / 2049 timesteps).
- That is 4x the model's assumption (52, scaled from M4's head_dim-48 measurement at short context).
- K/V are read from DRAM through the caches, about 512 B per head-timestep, so ~2.4 B/cycle. That's far below the 13.7 B/cycle staging path.
- At long context, attention dominates the B=1 step, not the weight stream.
- The uneven N=3 head split (24/24/16) makes chip 3 wait 4.4M cycles per step.

## N = 4 (ring, TP_RING)
- Try 2: hung after 11 steps; XH identical on all 4 chips up to then.
- Found and fixed a handshake race in the ring code, hosted-reproducible as a startup hang. It doesn't explain a hang after 11 steps.
- Rerun with a wait watchdog (TPHANG lines) and link heartbeats: pending.
