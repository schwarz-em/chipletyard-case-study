# FireSim simulation speed vs chip count (F2, same workload at every N)

Requested by chiplet-paper (2026-11-17) for the ISCA paper's chip-count table. Run 2026-11-17 07:09–07:35 UTC by
firesim-aws on **one f2.48xlarge for every point** (farm `irisspeedn`, terminated at the end). The 1-chip rows
here come from this session on the f2.48xlarge, **not** from the f2.12xlarge sweep in `../sim-speed-1chip/`.

## Result

| N chips | L | bench MHz, node 0 | bench MHz, all nodes | bench FMR | **µs per L-cycle batch** | summary MHz (min–max) / FMR node 0 |
|---|---|---|---|---|---|---|
| 1 | 83 | **0.787** | 0.787 | 44.5 | **105.5** | 0.782 / 44.76 |
| 2 | 83 | **0.651** | 0.650–0.651 | 53.8 | **127.6** | 0.635–0.648 / 55.12 |
| 4 | 83 | **0.638** | 0.638–0.638 | 54.8 | **130.0** | 0.599–0.636 / 58.44 |
| 8 | 83 | **0.626** | 0.625–0.626 | 56.0 | **132.7** | 0.548–0.624 / 63.86 |
| 1 | 3072 | **8.585** | 8.585 | 4.1 | **357.8** | 7.730 / 4.53 |
| 2 | 3072 | **3.693** | 3.693–3.694 | 9.5 | **831.8** | 3.153–3.523 / 11.10 |
| 4 | 3072 | **3.190** | 3.190–3.191 | 11.0 | **962.9** | 2.296–3.070 / 15.24 |
| 8 | 3072 | **3.383** | 3.363–3.385 | 10.3 | **908.2** | 1.863–3.234 / 18.79 |

The bench phase is `CYC mid` → `CYC end`: 40,221,944 target cycles, bit-identical on every node of every run.
A watcher on the run host stamps wall time (20 ms poll) on every slot. All nodes of a run hit each marker
within ≤ 0.07 s (the watcher polls the slots in sequence), so per-node bench rates agree within 0.6%: the ring
is lock-stepped. Bench FMR = 35.0 MHz host clock ÷ node-0 bench MHz. The uartlog summary includes the staggered
node start (~1.5 s per node), so it understates the rate, most on node 0 and most at large L; quote bench MHz.

**Reading it.**
- **L = 83:** going from 1 to 2 chips costs +22 µs per batch (−17% speed). Going from 2 to 8 adds only another
  +5 µs (−4%). The cost of chip count is almost entirely "has a real peer at all", not the number of peers.
- **L = 3072:** multi-chip is 2.3–2.7× slower than 1 chip. The per-beat cost rises from ~0.08 µs (1 chip) to
  ~0.24–0.28 µs (2–8 chips). From the driver (`d2d_link.cc` `tick()`): a loopback link hands the pulled batch
  straight back to the target. A peer link also scans every beat twice (`count_busy_beats`, `scan_valid`),
  writes the batch to the peer's named pipe, and then waits until the peer's batch has fully arrived before
  pushing. So every beat costs more, and each batch waits for the slowest process in the ring. This is a
  host-software cost of the peer path, not of chip count.
- **N = 4 vs N = 8 at L = 3072** is not monotonic (963 vs 908 µs). With one sample per point, treat about ±6%
  as run-to-run/host-placement noise at large L.
- **Same-host 1-chip vs the f2.12xlarge sweep:** 0.787 vs 0.839 MHz at L = 83 and 8.59 vs 8.70 MHz at L = 3072.
  The f2.48xlarge is ~6% slower per batch at small L, so compare within this table.

## Setup

| item | value |
|---|---|
| host | one f2.48xlarge (8 FPGAs) for all N; N nodes on slots 0..N−1 |
| image | `agfi-0f2093c132824f011`, HWDB `f2_iris_study_16mb_m7n8p3_fix_q8` |
| topology | `no_net_config`, N nodes. Bidirectional ring: `+d2d_peer_k_1=((k+1) mod N):0`, `+d2d_peer_k_0=((k−1) mod N):1`, `+d2d_peer_k_2=loopback`. N = 8 is byte-identical to `../ucie-latency-sweep`. N = 2 therefore has two links between the pair (ports 0 and 1). N = 1 has all three ports in loopback. Every chip has three active bridges in every case |
| plusargs | `+d2d_fifodir=/tmp +d2d_latency=L +fesvr-step-size=3072 +d2d_heartbeat=0 +heartbeat-polling-interval=30000000 +max-cycles=400000000` |
| ELF | `src/sim_speed.c` / `src/elfs/sim_speed.riscv`, the same file (sha256-checked) as `../sim-speed-1chip/`, on every node |

**Topology independence.** `sim_speed` only executes `rdcycle`, a register-only xorshift loop on hart 0 (other
harts in WFI), and HTIF printf to tohost. It has no D2D, router or TCM symbols and touches no remote or chiplet
address. The link carries only idle tokens, so these runs measure per-batch link synchronization alone.

## Files

- `raw/2026-11-17--07-*-iris-speedn-N<N>-L<L>/`: every node's uartlog (+ heartbeat.csv, memory_stats, sim-run.sh)
  and `speedn-watch-N<N>-L<L>.txt` (wall stamps for all slots). The manager copies are in
  `~/chipyard-iris-m7n8fix/sims/firesim/deploy/results-workload/` under the same names.
- `raw/scripts/`: `speedn-chain.sh` (run with `8:83 4:83 2:83 1:83 8:3072 4:3072 2:3072 1:3072`), `speedn-watch.sh`,
  the chain log, per-point run logs, runtime configs and workload JSONs.
- `src/`: ELF source, ELF + SHA256SUMS, chain and watcher scripts.
- `SHA256SUMS`: everything in this directory.
