# d2d_pull: remote bulk reads over UCIe (check 2 for the load-balanced attention case study)

**Setup:**
- Benchmark: `llm-bm/bench/d2d_pull.c`.
- F2 image `f2_iris_study_16mb_m7n8p3_fix_q8` (agfi-0f2093c132824f011): 8-chip ring, +d2d_latency=83.
- All copies run on hart 1's mempress copy engine. Rates are in bytes per cycle.

**Sources:**
- `dram`: the owner's cached DRAM, read through the owner's L2.
- `unc`: the owner's L2-bypass alias (straight to HBM).
- `spad`: the owner's 16 MiB scratchpad.

## run3-L83 (2026-11-12): local reference, pull by hops, fan-in

Results are in `run3-L83/summary.txt`. That run's BUSY test is not usable: its owner stream read a 256 KiB cached source that stayed in L2.

| 1 MiB pull, B/cycle | local | 1 hop | 2 hops | 4 hops |
|---|---|---|---|---|
| dram | 4.49 | 4.56 | 4.34 | 4.34 |
| unc | 4.22 | 4.20 | 4.20 | 4.20 |
| spad | 21.3 | 11.5 | 11.3 | 5.7 |

- **A remote HBM pull runs at the local HBM rate at any distance.** A single copy engine is latency-bound at about 4.2–4.5.
- **The link delivers about 11.5 at 1–2 hops.** That's measured from a scratchpad source, and it halves at 4 hops.
- **Small copies are latency-bound:** 4 KiB pulls run at 3–7.
- **Hart 0 vector loads from a peer** run at 1.1.

## owner-L83 (2026-11-12): what pulls cost the owner

Run with `-DOWNER_ONLY`; uartlogs are in `owner-L83/`.
- Chip 1 (the owner) streams its own HBM through the bypass alias, in 64 KiB chunks, for the whole test.
- In each window, k peers each pull 2 MiB from the owner's bypass alias.
- The pullers are ranks 1 and 7 (1 hop away), then ranks 2 and 6 (2 hops away).

| k pullers | owner stream | vs alone | each puller | total read from owner's HBM |
|---|---|---|---|---|
| 0 | 4.20 | — | — | 4.2 |
| 1 | 3.99 | -5% | 4.07 | 8.1 |
| 2 | 3.87 | -8% | 3.92 | 11.7 |
| 4 | 4.20 | 0% | 2.14 | 12.8 |
| 0 (repeat) | 4.20 | — | — | 4.2 |

- **Pulls barely slow the owner:** its stream drops by at most 8%.
  - A single copy engine is latency-bound at about 4.2.
  - The HBM channel has headroom: about 12.8 total was served here.
- **Remote serving saturates at about 8.5 total.** With 4 pullers each gets 2.14, and the owner's stream is untouched. So the limit appears to be the owner's inbound path for remote requests (UCIe client and translator), not its HBM. This is an inference; the benchmark doesn't separate the two.
- **Caveat:** the owner here has one copy engine with limited outstanding requests. An owner with deeper request queues (FASED q32 is about 13.7) would compete for the channel more, so the owner-side cost would be higher.

## hops-L{16,32,83}-q{8,32} (2026-11-12): pull rate vs distance, link latency and HBM queue depth
**Setup:**
- `-DPULL_ONLY` build, 6 F2 runs (plus L160-q32 and L160-q8, added later), all 48 chips PASS. Logs are in `hops-L*-q*/`.
- Ring of 8; chip 1 pulls from owners at 1–4 hops.
- L is `+d2d_latency`, the one-way latency of each link. q8/q32 is the FASED queue depth (`hbm2-FRFCFS-2000-OP-REFSB-1ch[-q32].conf`); both run on the same AGFI.

Each row lists the local rate, then the rate at 1, 2, 3 and 4 hops. All rates are min-cycle, in bytes per cycle.

| source, 1 MiB | q | L | local | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| HBM (bypass alias) | q8 | 16/32/83 | 4.24 | 4.22 | 4.23 | 4.21 | 4.21–4.24 |
| HBM (bypass alias) | q32 | 16 | 13.78 | 13.78 | 13.75 | 13.75 | 13.76 |
| HBM (bypass alias) | q32 | 32 | 13.79 | 13.75 | 13.75 | 12.57 | 10.88 |
| HBM (bypass alias) | q32 | 83 | 13.78 | 10.87 | 9.60 | 7.09 | 5.42 |
| HBM (bypass alias) | q8 | 160 | 4.24 | 4.21 | 4.22 | 3.95 | 2.99 |
| HBM (bypass alias) | q32 | 160 | 13.78 | 6.05 | 5.69 | 3.95 | 2.98 |
| scratchpad | either | 16 | 21.32 | 15.98 | 15.97 | 15.96 | 15.95 |
| scratchpad | either | 32 | 21.32 | 15.72 | 15.71 | 15.93 | 13.40 |
| scratchpad | either | 83 | 21.32 | 11.48 | 11.30 | 7.61 | 5.74 |
| scratchpad | either | 160 | 21.31 | 6.07 | 6.03 | 4.08 | 3.07 |
| cached DRAM (through L2) | either | 160 | 4.49 | 4.56 | 4.48 | 3.96 | 2.99 |
| cached DRAM (through L2) | either | 16–83 | 4.3–4.6 | 4.3–4.9 | 4.3–4.6 | 4.4–4.7 | 4.3–4.7 |

| source, 4 KiB | q | L | local | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| scratchpad | either | 16 | 18.20 | 12.23 | 10.86 | 9.78 | 8.89 |
| scratchpad | either | 83 | 18.20 | 7.11 | 4.98 | 3.94 | 3.37 |
| scratchpad | either | 160 | 18.20 | 3.93 | 2.76 | 2.26 | 1.91 |

**Reading:**
- **A bulk pull runs at the lowest of three limits:**
  - the owner's source rate;
  - the link, about 16 B/cycle (75% of a local scratchpad copy);
  - data in flight divided by round-trip time. The round trip grows by about 2L+35 cycles per hop.
- **Slow HBM (q8) feels distance only at L = 160.** At L ≤ 83 its source limit (4.2) stays below the other two. At L = 160 it is flat to 2 hops, then −7% at 3 and −29% at 4.
- **Fast HBM (q32) does.**
  - At L = 16 it is flat out to 4 hops.
  - At L = 32 it loses 9% at 3 hops and 21% at 4.
  - At L = 83 it loses 21% at 1 hop and 61% at 4.
  - At L = 160 it loses 56% at 1 hop, 59% at 2, 71% at 3 and 78% at 4.
  - HBM pulls fall off sooner than scratchpad pulls over the same link (10.9 against 13.4 at L32, 4 hops), because HBM's access latency adds to the round trip.
- **At L = 160 the link sets the rate for every source.** HBM (either q), scratchpad and cached DRAM all converge to about 6.0 / 5.7–6.0 / 4.0 / 3.0 at 1/2/3/4 hops.
- **1 and 2 hops cost about the same at L ≥ 83; 3 hops is a step down.** In this ring, 2 hops is the natural reach limit.
- **Reads through the L2 stay at about 4.4 for L ≤ 83.** That path is L2-bound, so q32 doesn't help it. At L = 160 it becomes link-bound at 3–4 hops (3.96, 2.99).
- **Small transfers always feel distance,** even at L = 16. A 4 KiB pull falls from 12.2 to 8.9 B/cycle between 1 and 4 hops, against 18.2 locally. At L = 160 each extra hop adds about 330–440 cycles (4 KiB min 1042/1479/1809/2139 cycles at 1–4 hops).
- **For the attention planner (case-study range L ∈ {32, 83, 160}, q32):**
  - A 2-hop pull loses 0% / 30% / 59%, and a 4-hop pull 21% / 61% / 78%.
  - So the right choice between pulling every step, migrating once and not balancing, and the right reach for stealing, shift with link latency.
  - At L = 160 distance matters even for a slow-memory owner (q8: −29% at 4 hops), so the effect does not depend on fast local memory.

## LBA Phase 1 (2026-11-12): chunk sizes and owner-side cost at q32
**Setup:** 6 F2 runs, 48/48 chips PASS. Logs are in `sizes-L{32,83,160}-q32/` (`-DPULL_ONLY -DSIZES_EXT`) and `owner-L{32,83,160}-q32/` (`-DOWNER_ONLY`).

### Pull rate by chunk size
Pulls from the owner's HBM through the bypass alias, min-cycle, B/cycle. Each row gives the rate at 1 / 2 / 3 / 4 hops. Local rates are 11.1 (4 KiB), 12.3-12.9 (16 KiB) and 13.8 (32 KiB and up).

| L | 4 KiB | 16 KiB | 32 KiB | 64 KiB | 256 KiB | 1 MiB |
|---|---|---|---|---|---|---|
| 32 | 8.65 / 7.48 / 6.59 / 5.89 | 12.71 / 12.02 / 10.38 / 9.10 | 13.13 / 12.92 / 11.93 / 9.56 | 13.49 / 12.96 / 12.15 / 10.36 | 13.65 / 13.63 / 12.39 / 10.72 | 13.75 / 13.74 / 12.57 / 10.87 |
| 83 | 6.12 / 4.51 / 3.77 / 3.15 | 8.74 / 7.52 / 5.83 / 4.58 | 9.66 / 8.57 / 6.32 / 5.01 | 10.40 / 8.99 / 6.73 / 5.15 | 10.74 / 9.50 / 7.01 / 5.38 | 10.86 / 9.60 / 7.09 / 5.41 |
| 160 | 3.62 / 2.74 / 2.22 / 1.85 | 5.03 / 4.48 / 3.31 / 2.58 | 5.50 / 5.09 / 3.62 / 2.77 | 5.72 / 5.36 / 3.78 / 2.89 | 5.97 / 5.63 / 3.92 / 2.97 | 6.05 / 5.69 / 3.95 / 2.98 |

- **32 KiB chunks reach 88-97% of the 1 MiB rate at every L and distance.** 64 KiB chunks reach 93-99%.
- **4 KiB chunks lose 38-53% at L83 and L160.** The fixed cost per transfer dominates.
- **Cached DRAM drops from 256 KiB to 1 MiB everywhere** (L2 is 512 KiB). The bypass path, which the study uses, doesn't.

### What pulls cost the owner at q32
Chip 1 streams its own HBM (bypass, 64 KiB chunks). k peers each pull 2 MiB from it: 1 at 1 hop; 2 at 1 hop; 4 at 1-2 hops. All values are in B/cycle.

| k | Owner's stream, L32 / L83 / L160 | Each puller, L32 / L83 / L160 | Total from owner's HBM, L32 / L83 / L160 |
|---|---|---|---|
| 0 | 13.3 / 13.3 / 13.3 | — | 13.3 / 13.3 / 13.3 |
| 1 | 6.0 / 6.2 / 6.2 | 6.2 / 6.4 / 5.5 | 12.3 / 12.6 / 11.7 |
| 2 | 4.2 / 4.7 / 4.9 | 4.2 / 4.6 / 4.8 | 12.7 / 13.9 / 14.5 |
| 4 | 4.8 / 4.9 / 4.9 | 2.4 / 2.5 / 2.4 | 14.5 / 14.8 / 14.6 |

- **At q32 the owner's HBM channel is the shared limit.** It delivers 12-14.8 B/cycle in total and splits roughly evenly among the owner and its pullers.
  - One puller halves the owner's stream; two or more cut it by 63-68%.
  - At q8 the owner lost at most 8% (owner-L83), because its copy engine couldn't use the channel's spare capacity.
- **This hardly depends on L.** With one puller at L160, the link holds the puller to 5.5, yet the owner still drops to 6.2.
- **For LBA:**
  - All helpers of one hot expert share about 14 B/cycle of its weights, so the speedup for one expert is capped at about 14 ÷ its data rate.
  - Helping slows the owner's own share.
  - Replicas made ahead of time avoid this contention.
  - A model that adds bandwidths overpredicts the benefit of helping by up to 2×.

## LBA Phase 1: request/grant round trip and relay (LBA1l, 2026-11-12)
`bench/d2d_pull.c -DLINK_ONLY`, 8-ring, q32, L ∈ {32, 83, 160}: 24/24 chips PASS, no timeouts. Logs in `link-L*-q32/`.

**Request/grant round trip** (rank 0 → peer → rank 0; remote flag store, local poll; cycles, min of 64):

| L | 1 hop | 2 hops | 3 hops | 4 hops | 1 hop while the peer pulls (mean) | 2 hops while the peer pulls (mean) |
|---|---|---|---|---|---|---|
| 32 | 205 | 275 | 351 | 427 | 261 | 294 |
| 83 | 311 | 483 | 661 | 835 | 504 | 510 |
| 160 | 461 | 791 | 1122 | 1452 | 651 | 822 |

- The round trip is about 2L + 140 at one hop, plus about 2L + 10 per extra hop.
- A grant costs 0.2k-1.5k cycles. That is small next to computing one 34 KiB chunk (about 5.5k cycles at k = 1, about 42k at k = 16), so stealing at chunk granularity is affordable if the request overlaps the current chunk.
- A pull in flight on the same link raises the 1-hop mean by 27-62%.
- **The RREAD result (4 cycles) is not a latency.** Hart 0's L1 caches loads from the D2D window, so after the first load it re-reads a local copy. Nothing may poll a remote address; protocols must store remotely and poll locally.

**Relay** (1 MiB from rank 0's HBM through the bypass alias; the relay node keeps a 3-slot ring in its scratchpad; B/cycle):

| L | Path | 32 KiB direct / relay | 64 KiB direct / relay | 256 KiB direct / relay |
|---|---|---|---|---|
| 32 | 2 hops (1+1) | 11.17 / 10.41 | 12.44 / 11.52 | 13.41 / 11.12 |
| 32 | 4 hops (2+2) | 8.56 / 9.76 | 9.86 / 11.09 | 10.61 / 11.02 |
| 83 | 2 hops (1+1) | 7.96 / 8.34 | 8.68 / 9.15 | 9.36 / 8.70 |
| 83 | 4 hops (2+2) | 4.71 / 7.06 | 5.05 / 7.88 | 5.32 / 7.68 |
| 160 | 2 hops (1+1) | 4.79 / 4.85 | 5.21 / 5.20 | 5.58 / 4.82 |
| 160 | 4 hops (2+2) | 2.71 / 4.15 | 2.84 / 4.73 | 2.95 / 4.52 |

- Relay runs at 0.76-0.91 of its slower leg's direct rate (`relay_eff` in `results/lba/models/`).
- At 2 hops it roughly ties the direct pull. At 4 hops it wins by 1.5-1.6× at L ≥ 83, and by 1.04-1.14× at L32.
- So relay matters exactly where distance hurts. P2 now uses it, but P1a has no way to know.
