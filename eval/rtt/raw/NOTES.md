# UCIe-over-D2D-bridge round-trip latency sweep (F2, N=8 Iris)

Requested by the ucie-validation session (2026-11-11). Run 2026-11-12 00:50–01:20 UTC on one f2.48xlarge
(farm `irisucielat`, terminated at the end).

## Summary

- **Remote load round-trip time is exactly linear in `+d2d_latency`.** To peer TCM it is
  `RTT = 2·L + 35` cycles at 1 hop, with slope **2.0000** and **zero residual** at all 8 points
  (L = 16 … 3072). It is identical on both ring ports (chip 1→2, 1→8) and in the reverse direction
  (chip 2→1).
- **Router hops add exactly `2·L + 10` per extra hop**, so `RTT(h) = 2·L·h + 35 + 10·(h−1)`.
  This gives slopes 4.0000 and 8.0000 at 2 and 4 hops, with intercepts 45 and 65.
- **Peer DRAM** adds a constant 42 cycles over TCM at the minimum (`2·L + 77` at 1 hop). For L ≤ 83 the
  median picks up a +14-cycle second mode, which is plausibly a DRAM precharge (tRP = 14 in the
  FASED HBM2 config) that shows when samples arrive close together. It is gone for L ≥ 166.
- A **repeated peer line** (peer L2 hit) costs `2·L + 36`, and a **remote store + fence** also costs
  `2·L + 36`: stores are acknowledged and `fence` waits the full round trip.
- **Reference point:** at L = 83, FPGA gives 201 cycles to peer TCM and 243 (min) / 257 (med) to peer
  DRAM. The RTL sim gave about 184–190 for an isolated remote load. FPGA includes the 3-cycle rdcycle
  pair and runs the N=8 Iris SoC (Shuttle hart, 8-entry router, 3 D2D ports), not the 2-chip
  UCIeFireSim Rocket config. A ~10–15-cycle larger intercept is therefore plausible. The slope is the
  property being validated, and it is exact.
- **Nothing odd:** monotonic everywhere, slope at exactly 2, and TCM/line/store spread ≤ 1 cycle
  (min→p90). The only variance is DRAM-side (occasional +100–200-cycle outliers at the peer DRAM, e.g.
  refresh), never on the link path. 40/40 remote-store read-backs pass, and all 8 nodes exit 0 at every
  point.
- **Sim speed** is set by L, because L is also the bridge batch size. The bench-phase target rate rises
  from 0.17 MHz at L = 16 (FMR ≈ 210) to 4.7 MHz at L = 3072 (FMR ≈ 7.4). Per-batch host cost is
  roughly 100 µs plus ~0.18 µs per beat (see "Simulation speed").

## Setup

| item | value |
|---|---|
| image | `agfi-0f2093c132824f011`: the N=8 Iris fix build (m7n8 a9c51f6b + Saturn vps + Shuttle FP-writeback patches; WNS 0.061 / WHS 0.010), HWDB `f2_iris_study_16mb_m7n8p3_fix_q8` |
| topology | 8-node ring: `+d2d_peer_k_1=(k+1):0`, `k_0=(k−1):1`, `k_2=loopback` (as in the M7 d2d-n8 runs) |
| plusargs | `+d2d_fifodir=/tmp +d2d_latency=L +fesvr-step-size=3072 +d2d_heartbeat=0 +heartbeat-polling-interval=30000000 +max-cycles=4000000000` |
| sweep | L = 16, 32, 83, 166, 332, 664, 1328, 3072. Run order: 83 (v1 ELFs), 3072, 16, 32, 166, 332, 664, 1328, 83 (v2). `fesvr-step-size` is fixed at 3072 so it isn't confounded with L. |
| bench | `src/d2d_lat.c`, one ELF per chip (`-DCHIP_ID=k -DNCHIP=8 -DIRIS_MAP_N8`), `src/elfs/` (+ SHA256SUMS). Built with the llm-bm `BENCH_FLAGS` (`-O2 -march=rv64gcv`, htif.specs). |
| address map | peer `p` sees local address `a` at `a + 0x4_0000_0000·(p+1)` (8-entry chiplet router, one entry per peer, shortest ring direction). Remote accesses are not cached at the requester: every sample pays the full round trip, which confirms the uncached UCIe window. |

**Method.** All chips program their routers and do the startup handshake. Then chip 1 measures, and
afterwards chip 2 measures back to chip 1. Each sample is

```
fence; rdcycle t0; ld x,0(a); mv y,x   # mv stalls until x returns (in-order Shuttle)
rdcycle t1                              # RTT = t1 - t0 (includes the rdcycle pair: "timer" = 3)
```

There are 100 samples plus 1 cold sample per row, reported as min / p10 / median / p90 / max / mean / cold.
- **rem-dram:** a fresh 4 KiB page each sample, so the line misses in the peer's L2 and goes to the
  peer's DRAM.
- **rem-line:** the same line every sample, which hits in the peer's L2.
- **rem-tcm:** the peer's TCM, which bypasses L2 and DRAM and is the closest to a pure link round trip.
- **rem-st:** `sd` followed by `fence`.

Targets were chips 2 and 8 (1 hop, ports 1 and 0), chip 3 (2 hops) and chip 5 (4 hops).

## Results: RTT (cycles, min / median / max of 100)

| L | peer TCM 1 hop (c2) | peer DRAM 1 hop (c2) | peer L2 line 1 hop | store+fence 1 hop | peer TCM 1 hop (c8, port 0) | peer TCM 2 hops (c3) | peer DRAM 2 hops | peer TCM 4 hops (c5) | peer DRAM 4 hops | chip 2 → chip 1 TCM |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 67 / 67 / 68 | 109 / 123 / 283 | 68 / 68 / 78 | 68 / 68 / 124 | 67 / 67 / 68 | 109 / 109 / 110 | 151 / 165 / 360 | 193 / 193 / 194 | 235 / 249 / 375 | 67 / 67 / 68 |
| 32 | 99 / 99 / 100 | 141 / 155 / 311 | 100 / 100 / 100 | 100 / 100 / 156 | 99 / 99 / 100 | 173 / 173 / 174 | 215 / 229 / 374 | 321 / 321 / 322 | 363 / 363 / 537 | 99 / 99 / 100 |
| 83 | 201 / 201 / 202 | 243 / 257 / 397 | 202 / 202 / 203 | 202 / 202 / 367 | 201 / 201 / 202 | 377 / 377 / 377 | 419 / 419 / 642 | 729 / 729 / 730 | 771 / 771 / 980 | 201 / 201 / 202 |
| 166 | 367 / 367 / 368 | 409 / 409 / 583 | 368 / 368 / 369 | 368 / 368 / 425 | 367 / 367 / 368 | 709 / 709 / 710 | 751 / 751 / 893 | 1393 / 1393 / 1394 | 1435 / 1435 / 1571 | 367 / 367 / 367 |
| 332 | 699 / 699 / 700 | 741 / 741 / 894 | 700 / 700 / 700 | 700 / 700 / 742 | 699 / 699 / 700 | 1373 / 1373 / 1374 | 1415 / 1415 / 1624 | 2721 / 2721 / 2722 | 2763 / 2763 / 2853 | 699 / 699 / 700 |
| 664 | 1363 / 1363 / 1364 | 1405 / 1405 / 1615 | 1364 / 1364 / 1365 | 1364 / 1364 / 1406 | 1363 / 1363 / 1364 | 2701 / 2701 / 2702 | 2743 / 2743 / 2952 | 5377 / 5377 / 5378 | 5419 / 5419 / 5466 | 1363 / 1363 / 1364 |
| 1328 | 2691 / 2691 / 2692 | 2733 / 2733 / 2793 | 2692 / 2692 / 2692 | 2692 / 2692 / 2734 | 2691 / 2691 / 2691 | 5357 / 5357 / 5358 | 5399 / 5399 / 5526 | 10689 / 10689 / 10690 | 10731 / 10731 / 10750 | 2691 / 2691 / 2692 |
| 3072 | 6179 / 6179 / 6180 | 6221 / 6221 / 6374 | 6180 / 6180 / 6180 | 6180 / 6180 / 6250 | 6179 / 6179 / 6180 | 12333 / 12333 / 12334 | 12375 / 12375 / 12385 | 24641 / 24641 / 24642 | 24683 / 24683 / 24750 | 6179 / 6179 / 6180 |

L = 83 was run twice, with v1 ELFs (no phase markers) and v2. The medians are identical on every TCM, line
and store row, and on peer DRAM except the 1-hop median (248/250 vs 257: the same +14 bimodality).
The v1 run is in `raw/L83-v1/`.

**Local baselines** (chip 1, identical at every L): timer (empty rdcycle pair) **3**; local TCM **15**
(15–48); local DRAM through the caches, L1+L2 miss on fresh lines, med **94** (80–113); local DRAM via
the L2-bypass alias, med **68** (54–277). So a 1-hop remote TCM load at L = 16 (67) costs about the same
as a local uncached DRAM load.

## Linear fits (`RTT = slope·L + intercept`, 8 points each)

| series | slope | intercept | max \|residual\| |
|---|---|---|---|
| chip 1 → 2, peer TCM, 1 hop (median) | **2.0000** | **35.0** | 0.0 |
| chip 1 → 8, peer TCM, 1 hop (other port) | 2.0000 | 35.0 | 0.0 |
| chip 2 → 1, peer TCM, 1 hop (reverse) | 2.0000 | 35.0 | 0.0 |
| chip 1 → 2, peer L2 line, 1 hop | 2.0000 | 36.0 | 0.0 |
| chip 1 → 2, store + fence, 1 hop | 2.0000 | 36.0 | 0.0 |
| chip 1 → 2, peer DRAM, 1 hop, **min** | 2.0000 | 77.0 | 0.0 |
| chip 1 → 2, peer DRAM, 1 hop, median | 1.9964 | 84.8 | 7.2 (the +14 mode at L ≤ 83) |
| chip 1 → 3, peer TCM, 2 hops | 4.0000 | 45.0 | 0.0 |
| chip 1 → 5, peer TCM, 4 hops | 8.0000 | 65.0 | 0.0 |
| chip 1 → 5, peer DRAM, 4 hops, min | 8.0000 | 107.0 | 0.0 |

Decomposing the 35-cycle 1-hop TCM intercept: 3 is the rdcycle pair, and the remaining ~32 is SoC time
on both chips (requester core → sbus → router → D2D TX, and the peer's D2D RX → router → TCM and back).
Each intermediate router adds 10 cycles round trip, i.e. ~5 per direction.

## Simulation speed

From each node's uartlog *Emulation Performance Summary*: chip 1, then min–max over all 8 nodes.

| L | wallclock s | target cycles | effective target freq | FMR |
|---|---|---|---|---|
| 16 | 138.2 (126.3–138.2) | 21.04 M (20.86–21.04 M) | 152 kHz (152–165 kHz) | 229.8 (212.0–229.8) |
| 32 | 63.4 (52.8–63.4) | 21.04 M (20.86–21.04 M) | 332 kHz (332–395 kHz) | 105.5 (88.6–105.5) |
| 83 | 41.7 (31.0–41.7) | 20.98 M (20.86–21.01 M) | 504 kHz (504–673 kHz) | 69.5 (52.0–69.5) |
| 166 | 27.1 (16.8–27.1) | 20.95 M (20.86–21.01 M) | 772 kHz (0.77–1.25 MHz) | 45.3 (28.1–45.3) |
| 332 | 21.4 (10.7–21.4) | 20.92 M (20.86–21.01 M) | 978 kHz (0.98–1.95 MHz) | 35.8 (18.0–35.8) |
| 664 | 19.0 (8.4–19.0) | 22.55 M (22.55–22.67 M) | 1.19 MHz (1.19–2.68 MHz) | 29.5 (13.1–29.5) |
| 1328 | 18.6 (8.4–18.6) | 27.68 M (27.62–27.74 M) | 1.49 MHz (1.49–3.29 MHz) | 23.5 (10.6–23.5) |
| 3072 | 19.9 (9.5–19.9) | 42.95 M (42.82–42.95 M) | 2.16 MHz (2.16–4.51 MHz) | 16.2 (7.8–16.2) |

**Caveat on these summary numbers.** The manager starts the 8 nodes one after another, about 1.5 s
apart (10.5–11 s from first to last). Each node's wallclock starts at its own launch, but all nodes are
lock-stepped through the links and finish within ~0.05 s of each other. Chip 1 (started first)
therefore books ~10 s of waiting for its peers, and chip 8 the least. That waiting is the whole
min–max spread, and at L ≥ 166 it is most of chip 1's wallclock. The summary FMR understates real speed
at large L.

**Phase-resolved speed.** The v2 ELFs print rdcycle at `main`, after the handshake, and at the end.
A watcher on the run host timestamped those lines in the uartlogs (`raw/L*/ucielat-watch-L*.txt`).

| L | target cycles before `main` | last node start → handshake done: wall s / cycles | bench phase (chip 1): cycles / wall s / target MHz / FMR | chip 2 measure phase: MHz | total per point (infrasetup + run), min |
|---|---|---|---|---|---|
| 16 | 3202 | 11.73 / 1.04 M | 13.55 M / 81.3 / **0.167** / **210** | 0.165 | 4.6 |
| 32 | 3202 | 5.61 / 1.05 M | 13.55 M / 33.4 / **0.405** / **86** | 0.405 | 3.3 |
| 83 | 3202 | 3.35 / 1.05 M | 13.48 M / 19.7 / **0.683** / **51** | 0.687 | ~3 |
| 166 | 3202 | 2.22 / 1.05 M | 13.45 M / 10.4 / **1.29** / **27** | 1.50 | 2.65 |
| 332 | 3202 | 1.66 / 1.06 M | 13.41 M / 6.6 / **2.03** / **17** | 2.23 | 2.5 |
| 664 | 3202 | 1.09 / 1.09 M | 15.03 M / 5.5 / **2.72** / **13** | 2.97 | 2.45 |
| 1328 | 3202 | 1.09 / 1.13 M | 20.14 M / 5.5 / **3.68** / **9.5** | 2.90 | 2.45 |
| 3072 | 3202 | 1.08 / 1.24 M | 33.66 M / 7.1 / **4.71** / **7.4** | 5.76 | 2.5 |

FMR here = host clock (~35 MHz, from the uartlog FMR × frequency) ÷ bench-phase target MHz.

- **Scaling with L.** One bridge batch is L target cycles. The wall time per batch is
  L / rate ≈ 96 µs (L = 16), 121 µs (83), 163 µs (332), 244 µs (664), 361 µs (1328), 652 µs (3072).
  That is roughly **~100 µs fixed host/PCIe cost per batch (8 nodes) + ~0.18 µs per beat**. Small L is
  host-bound (rate ∝ L): L = 16 is ~28× slower than L = 3072. Large L approaches the FPGA-side limit of
  ~5 MHz. Doubling L from 16 to 32 more than doubles speed, and above ~664 the gains flatten.
- **Program loading costs no target cycles.** `main` starts at cycle ~3200 at every L: the ELF is in
  DRAM before the target leaves reset. Its wall cost falls before "Commencing simulation" and inside the
  ~10.5 s node-start stagger, which is fixed per run and independent of L.
- **What dominates wall time.** At L ≤ 83, the bench phase dominates the run (81 s / 33 s / 20 s). At
  L ≥ 332 the bench phase is only 5–7 s, and the fixed ~10.5 s start stagger, the ~1 s handshake, and
  above all the ~1.5–2 min infrasetup per point dominate. Each point took 2.5–4.6 min end to end.
- **HTIF/printf vs the measurement.** Measurement takes only ~0.3 M cycles at L = 16, versus a
  13.5 M-cycle bench phase. The ~13.4 M-cycle constant at small L is the ~25 result lines of HTIF
  `printf` (htif.specs newlib over tohost, serviced every `fesvr-step-size` = 3072 cycles). This is
  inferred from the cycle budget, not instrumented, but nothing else in the bench phase scales that way.
  So the printf traffic sets the bench phase's cycle count at small L. Only at L ≥ 664 does the remote-load work itself become visible (e.g. ~20 M of the
  33.7 M at L = 3072). The printfs sit outside every timed region, so they don't affect any RTT. The
  bench-phase rates are long enough (5–81 s, 13–34 M cycles) to be meaningful. The handshake phase at
  L ≥ 664 is ~1.1 s, too short to read as a rate.

## Files

- `analysis.md`: the full parser output (all rows, fits, per-hop check). Regenerate with
  `python3 raw/scripts/analyze.py raw > analysis.md`.
- `raw/L<L>/ucielat-L<L>-c<k>/uartlog`: all 8 uartlogs per point, plus `ucielat-watch-L<L>.txt`
  (wall-clock phase stamps). `raw/L83-v1/` holds the first L = 83 run (v1 ELFs). `raw/SOURCES.txt`
  maps each to its manager results dir
  (`~/chipyard-iris-m7n8fix/sims/firesim/deploy/results-workload/`).
- `raw/scripts/`: the chain scripts and logs, the watcher, the runtime config, and `analyze.py`.
  `ucielat-chain.try1.log` is a first attempt that failed in infrasetup (missing `workloads/<name>/`
  dirs). It was a staging bug: no simulation started.
- `src/d2d_lat.c`, `src/elfs/` (v2 ELFs + SHA256SUMS; `v1/` = the ELFs without phase markers).
  The source also lives in `llm-bm/bench/d2d_lat.c` (untracked).
- `SHA256SUMS`: everything in this directory.
