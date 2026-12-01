# 1-chip FireSim simulation speed vs D2D latency (F2)

Requested by chiplet-paper (2026-11-16) for the ISCA simulator-performance paragraph. L = 83 and 3072 were run
2026-11-16 23:06–23:14 UTC. The full sweep (L = 16, 32, 166, 332, 664, 1328, plus 83 and 3072 again) was run
2026-11-17 06:23–06:47 UTC. Both used firesim-aws on one f2.12xlarge (farm `irisspeed1`, terminated after each session).

## Latency sweep (all points)

| L | run | bench wall s (40,221,944 cycles) | **bench MHz** | bench FMR | **wall per L-cycle batch, µs** | summary MHz / FMR / wall s | 8-chip sweep, µs per batch |
|---|---|---|---|---|---|---|---|
| 16 | 11-17 | 226.37 | **0.178** | 197.0 | **90.0** | 0.178 / 196.43 / 262.9 | 96 |
| 32 | 11-17 | 82.82 | **0.486** | 72.1 | **65.9** | 0.485 / 72.15 / 96.6 | 79 |
| 83 | 11-16 | 48.52 | **0.829** | 42.2 | **100.1** | 0.824 / 42.45 / 56.8 | 121 |
| 83 | 11-17 | 47.93 | **0.839** | 41.7 | **98.9** | 0.834 / 41.95 / 56.1 | |
| 166 | 11-17 | 24.46 | **1.645** | 21.3 | **100.9** | 1.620 / 21.61 / 28.9 | 129 |
| 332 | 11-17 | 12.69 | **3.169** | 11.0 | **104.8** | 3.064 / 11.42 / 15.3 | 163 |
| 664 | 11-17 | 7.76 | **5.182** | 6.8 | **128.1** | 4.876 / 7.18 / 9.6 | 244 |
| 1328 | 11-17 | 6.35 | **6.332** | 5.5 | **209.7** | 5.887 / 5.95 / 8.0 | 361 |
| 3072 | 11-16 | 4.60 | **8.753** | 4.0 | **351.0** | 7.869 / 4.45 / 6.0 | 652 |
| 3072 | 11-17 | 4.62 | **8.698** | 4.0 | **353.2** | 7.863 / 4.45 / 6.0 | |

Bench MHz = (c_end − c_mid) / wall(CYC mid → CYC end). Bench FMR = host clock (35.0 MHz, = summary FMR × summary
MHz at every point) ÷ bench MHz. Wall per batch = L / bench MHz. The 8-chip column is L / bench MHz from
`../ucie-latency-sweep/README.md` (chip 1 bench phase). Target cycle counts are bit-identical at every L.

- **Repeatability:** the 83 and 3072 reruns agree with the first session within 1.2% and 0.6%.
- **Per-batch cost model (1 chip):** a least-squares fit over the 2026-11-17 points gives
  ≈ **80 µs + 0.090 µs per beat**. For 8 chips the same fit is ≈ 100 µs + 0.18 µs per beat. Above L ≈ 166 the
  8-chip ring costs 1.3–1.9× more per batch than one chip. At L ≤ 83 the difference is small (1.07–1.22×).
  Most of the 8-chip slowdown at large L is the per-beat cost: 8 nodes share one host's CPUs and PCIe.
- **Small-L anomaly:** L = 32 (66 µs per batch) is cheaper per batch than L = 16 (90 µs) and L = 83 (99 µs). There is
  one sample per point, so it isn't clear whether this is noise or a real host-side effect (e.g. FIFO/PCIe transfer
  granularity). The 8-chip sweep shows the same dip (96 → 79 µs). Treat ±15 µs as the uncertainty of the
  fixed-cost term.
- **fesvr sync does not dominate at small L.** With `+fesvr-step-size=3072`, the TSI bridge syncs once per 3072
  cycles. That is at most one sync per batch at L = 3072 and one per 192 batches at L = 16, so the per-batch cost at
  small L is the D2D link sync. The bench phase also has no HTIF traffic (no printf between mid and end).

**Comparability with the 8-chip sweep:**
- **Different bench programs.** The 8-chip bench phase is the d2d_lat ELF, about 13.5 M cycles at small L,
  dominated by ~25 HTIF printfs plus remote loads. This one is a 40 M-cycle printf-free compute spin. At small L
  the 8-chip phase is mostly printf-polling time, so its per-batch numbers are an upper bound on pure link sync.
- **Different host instance.** The 8-chip run is 8 FPGAs on one f2.48xlarge; this is 1 FPGA on an f2.12xlarge. Host
  sharing is part of what the chip-count comparison measures.
- **Uartlog summaries diverge at large L.** The FireSim summary includes the start → `CYC mid` time (TSI load,
  ~5.5 M warm-up cycles plus startup). At L ≥ 664 that makes it understate the bench rate by 6–10%, so quote the
  bench MHz.

**Chip count:** see `../sim-speed-nchip/README.md` (N = 1/2/4/8 on one f2.48xlarge, same ELF and method).

## First session (2026-11-16): L = 83 and 3072

| L (`+d2d_latency`) | bench phase: cycles / wall s | **bench-phase target MHz** | bench FMR | uartlog summary: MHz / FMR / wall s / cycles | wall per L-cycle batch |
|---|---|---|---|---|---|
| 83 | 40,221,944 / 48.52 | **0.829** | **42.2** | 0.824 / 42.45 / 56.8 / 46.85 M | 100 µs |
| 3072 | 40,221,944 / 4.60 | **8.75** | **4.00** | 7.869 / 4.45 / 6.0 / 46.85 M | 351 µs |

Bench FMR = host clock (35.0 MHz, = summary FMR × summary freq) ÷ bench-phase MHz.
Both runs simulate bit-identical target cycles (same CYC values and iteration counts): the target is deterministic.

**Comparison with the multi-chip numbers at L = 83:** 1 chip 0.83 MHz, 2 chips 0.76 MHz (chiplet-paper), 8 chips
0.68 MHz (ucie-latency-sweep bench phase). The per-batch host cost at L = 83 is ~100 µs for 1 chip versus ~121 µs
for 8 chips, so going from 1 to 8 chips costs ~18 %, while L = 83 versus L = 3072 costs ~10.6× on one chip.
Latency (= bridge batch size), not chip count, sets the speed.

## Setup

| item | value |
|---|---|
| image | `agfi-0f2093c132824f011`, HWDB `f2_iris_study_16mb_m7n8p3_fix_q8` (same as the ucie-latency-sweep) |
| topology | `no_net_config`, 1 node; `+d2d_peer_0_0=loopback +d2d_peer_0_1=loopback +d2d_peer_0_2=loopback` |
| plusargs | `+d2d_fifodir=/tmp +d2d_latency=L +fesvr-step-size=3072 +d2d_heartbeat=0 +heartbeat-polling-interval=30000000 +max-cycles=400000000` |
| ELF | `src/sim_speed.c` → `src/elfs/sim_speed.riscv` (GCC 16.1 `riscv64-unknown-elf`, llm-bm BENCH_FLAGS: `-O2 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs`). Spike-checked. |

**Workload.** Hart 0 runs a register-only xorshift loop (no memory traffic, no HTIF) and the other harts sit in WFI.
It prints three lines: `CYC hello` at main, `CYC mid` after a 5 M-cycle warm-up, and `CYC end` after a 40 M-cycle
measured spin. A run-host watcher (`raw/scripts/speed1-watch.sh`, 20 ms poll) stamps the wall time when each line
appears. Bench phase = `CYC mid` → `CYC end`. Each stamp follows exactly one printf, so the printf's cost is at both
ends and cancels. Watch-poll error is ≤ 0.02 s per stamp (≤ 1 % at L = 3072).

**Why not the old 12.2 MHz workload.** The 12.2 MHz (L = 3072) / 1.08 MHz (L = 83) single-chip pair in
`plans/M2.md` was `bypass_test` on the old 4/8 MiB AGFIs with the default `fesvr-step-size` (~2 M cycles). Its
3.87 G target cycles were almost all HTIF printf/exit polling, which needs a host round trip only every ~2 M
cycles instead of every 3072. That is a different image, workload and fesvr setting, so it isn't comparable.
With `fesvr-step-size=3072` the TSI bridge also syncs every 3072 cycles. At L = 3072 the link and fesvr
sync intervals coincide, and that is the same setting the sweep used.

## Files

- `raw/<date>-iris-speed1-L<L>/speed1-L<L>/uartlog` (+ heartbeat.csv, memory_stats0.csv, sim-run.sh, HW_CFG_SUMMARY)
  and `raw/<date>-iris-speed1-L<L>/speed1-watch-L<L>.txt` (wall stamps). The manager copies are in
  `~/chipyard-iris-m7n8fix/sims/firesim/deploy/results-workload/` under the same names.
- `raw/scripts/`: chain + watcher scripts, chain/run logs and runtime configs from the first session. `raw/scripts/sweep-2026-11-17/` has
  the sweep's chain log, per-L run logs and runtime configs. The same chain script was run with `16 32 166 332 664 1328 83 3072`.
- `src/`: source, ELF + SHA256SUMS.
- `SHA256SUMS`: everything in this directory.
