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

## N = 4 (ring, TP_RING): the hang and its workaround
Each run: rank r's port 1 is linked to rank r+1's port 0; no link to the opposite chip.

| Try | ELFs | Result |
|---|---|---|
| 2 | ring | hung after 11 steps (XH identical on all chips up to then) |
| 3 | + handshake fix, wait watchdog | hung after 11 steps. Rank 2 is stuck outside every watched wait; ranks 0, 1, 3 wait for its all-reduce data (TPHANG want 23 have 21). Link transport healthy (heartbeat: batches flowing, nothing pending). |
| 4 | + phase trace, staging watchdog | hung after 12 steps, now on rank 0, inside attention at pos 2060, after a ~16M-cycle stall in its 2059 attention. Ranks 1-3 wait for its data. |
| 5a | + receiver-ready handshake (TP_RING_READY) | 34 steps, XH identical on all 4 chips (md5 d32e4207) |
| 5b | N = 3 all-pairs wiring, ring all-reduce, no handshake | 34 steps, XH identical on all 3 chips |

- **The hung chip is always stuck in its own compute.** Attention touches only local DRAM and caches. The rank and step move when only debug prints change, so the hang is timing-dependent, not a data or position bug.
- **Its only outside activity at that time** is the left neighbour's all-reduce data arriving over D2D into its scratchpad.
- **Interpretation:** an inbound D2D write that arrives while the chip is busy can wedge the chip (hart 0 cached DRAM reads, hart 1 mempress reads through the L2 bypass). The evidence:
  - with the handshake (data is written only while the receiver is inside the all-reduce), N = 4 runs clean;
  - without it, N = 4 hung 3/3 times.
- **Not proven yet:**
  - N = 3 (direct and ring) also has inbound writes during compute (chip 3 finishes early) and never hung in 68 + 34 steps;
  - try 5a is one run.
  - It's an RTL lead for M7 (D2D inbound path vs memory system).
- **Workaround:** the handshake is now the default for ring builds (-DTP_RING_READY). It costs one flag round trip per all-reduce.
- **Hosted bug found on the way:** the ring handshake could lose a hello to a late-starting right neighbour (startup hang). Fixed; 12/12 hosted runs pass.

## N = 4 result (clean run, n4/): PASS
- Setup: ELFs without the trace, with the receiver-ready handshake (manifest n4-c*).
- XH identical on all 4 chips at all 34 steps (md5 d32e4207, the same as try 5a); no watchdog lines; all exit 0.
- FWD 12.43M cycles per step at both C = 0 and C = 15.5 MiB (compute-bound at q32).
- Model (tools/m6_predict.py, rates calibrated on the N = 3 run): 12.52M. The difference is 0.7%, an independent check of the calibration.
- Phases per step, chip 1:
  - attention 6.45M (16 heads; ~197 cycles per head-timestep);
  - gate_up 2.20M, down 1.37M;
  - eltwise 1.01M;
  - qkv 0.48M, wo 0.47M;
  - comm 0.32M: two ring all-reduces, ~267k push+add and 20-170k wait per step.
- Speed-up vs N = 3: 17.76M → 12.43M (1.43x). The N = 3 head split (24/24/16) is uneven; N = 4 is 16 heads per chip.
- Speed-up vs single chip: 3.76x vs the model's single-chip 46.8M; the single-chip F2 number comes in gate 4.

**Gate 8: PASS** (N = 3 direct push, N = 4 ring with the receiver-ready handshake).
