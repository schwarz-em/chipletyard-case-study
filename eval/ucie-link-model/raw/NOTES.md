# UCIe Link Model — Results

Measurements of `UcieLinkModel` (no-PHY `UcieTL` + rate limiter + constant
latency) against the full controller + PHY RTL. The plan and the model's
design are in `UCIE_LINK_MODEL_PLAN.md`.

All runs: Chipyard VCS RTL sim (Chisel 7), controller mode, 16 GT/s, link,
cores and buses at 1 GHz unless noted, so every number is in 1 GHz cycles.
Logs are under `sims/vcs/output/lat/`.

| Config | What it is |
|---|---|
| `DualUcie1GHzConfig` | Reference: two Rocket chips, controller + PHY |
| `DualUcieNoPhyModel1GHzConfig` | Model: no PHY, `UcieLinkModel` (0.5 frames/cycle, 83 cycles) |
| `DualUcieNoPhy1GHzConfig` | No PHY, no model (zero-latency, unthrottled) |
| `DualUcieSaturn1GHzConfig` | Reference with a Saturn DMA vector unit on each core |
| `DualUcieNoPhyModelSaturn1GHzConfig` | Model with a Saturn DMA vector unit on each core |

| Tool | Use |
|---|---|
| `tests/ucie-latency.c` | Isolated remote loads and stores (calibration) |
| `tests/ucie-traffic.c` | Isolated loads, store and load bursts, both chips at once (Rocket only) |
| `tests/ucie-dma.c` | 4 KiB vector copies, store / load / both chips at once (Saturn) |
| `tests/ucie-latency-parse.py` | One-way latency of isolated beats |
| `tests/ucie-burst-parse.py` | Beats per cycle per burst (`ucie-lat` lines) |
| `tests/ucie-frame-parse.py` | Frames per die by kind (A, D, credit-only), per burst |
| `tests/ucie-oneway-parse.py` | One-way latency of every beat, per burst and by load |

Pass criteria from the plan: within ±5% on mean latency, completion time and
frames per cycle.

## Summary and known gap (2026-11-03)

**Status: accepted.** The link model matches the controller + PHY RTL at the
link boundary, and end-to-end within 2% except when both chips stream at once,
where it is about 3–6% fast. That gap is accepted for now.

What matches (sections 1–9):
- Unloaded one-way latency (83 cycles at 1 GHz, 16 GT/s) and how latency grows
  under bursts (with the 32-entry TX queue).
- Frames sent per die, including credit-only frames (with the TX queue).
- Channel priority and credits: no D frame is held for `txAQ` space or for a
  credit in the RTL, nor in the queued model.
- Arrival spacing (with the RX crossing timing).

**Known gap.** With both chips copying at once, the far chip's SoC takes about
19 cycles from a Put entering its system bus to its acknowledgement in the
RTL, against 10–11 in the model, the same SoC RTL in both. That is ~8 cycles
per round trip and the whole remaining end-to-end gap: -4.4% / -5.9% with the
TX queue, -2.9% / -2.7% with the TX queue and RX crossing (the latter partly
from double-counted crossing latency; see section 9). It does not come from
anything the link delivers that was measured. The unmeasured candidate is the
far chip's own DMA traffic to its local DRAM, which the link paces and which
shares the DRAM queues with the incoming Puts; finding out needs memory-side
monitors on the far chip (requests per source, DRAM latency) in both runs.

**Open idea, not verified.** If the model's delivery timing really lets the
far SoC serve incoming Puts and its own traffic with less interference, a
change to how the receiving controller issues incoming TL requests onto the
system bus might speed up bidirectional copies by up to ~5% in the RTL. Before
pursuing it: identify the cause with the memory-side monitors, check it is
implementable (the model's zero-jitter delivery may not be), and confirm on
real DRAM timing rather than DRAMSim.

**Model options (`UcieTLParams`, PHY-less only):**
- `noPhyTxQueueDepth = 32`: recommended. About 12 Kbit per die; makes the link
  match under bursts (section 7).
- `noPhyRxClockRatio = 0.8`: optional, a few registers and a 4-entry queue;
  realistic arrival spacing. If on, lower `linkLatency` to about 82 (section 9).

## 1. Calibration: unloaded one-way latency

From `UcieTLParams.latencyMonitor`, isolated requests, `tests/ucie-latency.c`.

| Config | A one-way | D one-way | Remote turnaround | `rdcycle` remote-load RTT |
|---|---|---|---|---|
| `DualUcieNoPhyConfig` (500 MHz) | 0 | 0 | 7 | 18.43 |
| `DualUcieNoPhy1GHzConfig` | 0 | 0 | 7 | 18.43 |
| `DualUcieConfig` (500 MHz) | 43.73 (43–44) | 43.55 (43–44) | 7 | 105.31 |
| `DualUcie1GHzConfig` | 82.88 (81–84) | 83.14 (81–84) | 7 | 183.93 |

`linkLatency` = **83 cycles at 1 GHz**, 44 at 500 MHz (500 MHz rows in
500 MHz cycles). Logs `{nophy500,nophy1g,phy500,phy1g}-mon.log`.

## 2. Core traffic (2026-11-02)

`tests/ucie-traffic.c` on `DualUcie1GHzConfig` (reference) and
`DualUcieNoPhyModel1GHzConfig` (no-PHY + `UcieLinkModel`, latency 83). Means
in cycles; logs `sims/vcs/output/lat/traffic-{phy1g,model1g,nophy1g}.log`.

| Script | Reference | Model | Mismatch | No model |
|---|---|---|---|---|
| Isolated remote load (16) | 190.25 | 190.12 | -0.07% | 24.00 |
| 64-store burst (4) | 11856.0 | 11900.5 | +0.38% | 1170.0 |
| 64-load burst (4) | 11670.75 | 11680.25 | +0.08% | 1112.25 |
| Concurrent store burst, chip 1 / 2 | 11905.5 / 11876.0 | 11977.0 / 11922.5 | +0.60% / +0.39% | 1183.0 / 1193.75 |
| Concurrent load burst, chip 1 / 2 | 11663.75 / 11673.0 | 11661.75 / 11676.5 | -0.02% / +0.03% | 1096.0 / 1109.0 |

TL beats sent: 3132 on both. Rocket keeps one uncached request in flight, so
this traffic never reaches the rate limit (~1 frame per 90 cycles against
0.5 per cycle): it checks latency only. The rate needs a source with many
requests in flight.

## 3. Saturn DMA bulk copies (2026-11-02)

`tests/ucie-dma.c` (4 KiB vector copies, 8-byte beats, 3 runs each) on
`DualUcieSaturn1GHzConfig` and `DualUcieNoPhyModelSaturn1GHzConfig`. Mean
cycles per copy; logs `sims/vcs/output/lat/dma-{phy1g,model1g}.log`, rates
from `tests/ucie-burst-parse.py`.

| Script | Reference | Model | Mismatch |
|---|---|---|---|
| Store copy (local -> remote) | 3376.33 | 3382.66 | +0.19% |
| Load copy (remote -> local) | 3716.00 | 3643.33 | -1.96% |
| Both chips storing, chip 1 / 2 | 3427.66 / 3409.66 | 3237.33 / 3222.33 | -5.55% / -5.49% |
| Steady one-way burst rate (beats/cycle) | 0.182 | 0.183 | +0.5% |
| Both chips storing, beats/cycle (A, both dies) | 0.300 | 0.317 | +5.7% |

- Saturn appears to keep about 32 requests in flight (inferred from the rate), so one-way bursts run at
  32 / RTT (~175 cycles) = 0.18 beats/cycle. With both chips copying, each
  direction carries ~0.16 A + ~0.16 D frames per cycle. Neither reaches the
  0.5 rate limit, so the rate limiter still never binds.
- With both chips copying, the RTL's round trip grows more than the model's
  (~213 against ~202 cycles, inferred from throughput). It puts the
  concurrent script just past the 5% criterion. First guess was the missing
  `txAQ` (32-deep) buffering changing how credits piggyback; section 4 rules
  that out.

## 4. Frames sent per die, Saturn DMA (2026-11-02)

Same runs as section 3, with every frame logged (`ucie-frm` lines, credit-only
frames included). Logs `dma2-{phy1g,model1g}.log`, counts from
`tests/ucie-frame-parse.py`.

| Script | Die | Reference beat / credit-only | Model beat / credit-only | Reference frames/cycle | Model frames/cycle |
|---|---|---|---|---|---|
| Store copies, chip 1 -> 2 (3 runs) | chip 1 (A) | 1536 / 27 | 1536 / 12 | 0.13–0.17 | 0.13–0.17 |
| Store copies, chip 1 -> 2 (3 runs) | chip 2 (D) | 1536 / 23 | 1536 / 13 | 0.14–0.18 | 0.14–0.18 |
| Both chips storing | chip 1 | 3073 / 33 | 3073 / 18 | 0.300 | 0.316 |
| Both chips storing | chip 2 | 3073 / 33 | 3073 / 22 | 0.299 | 0.314 |
| Whole run | both | 12752 / 154 | 12748 / 97 | | |

- Credit-only frames are 1.07% of the reference's frames and 0.58% of the
  model's: too few to explain the 5.5% gap in section 3.
- No direction gets near the 0.5 frames/cycle limit (0.32 at most).
- So the gap is extra latency under load in the RTL, not extra frames or
  throughput. Section 5 measures it per beat.

## 5. One-way latency of every beat under load, Saturn DMA (2026-11-03)

Same runs again, with received beats tagged by die too (`ucie-frx` lines).
Each die's n-th beat sent is paired with the other die's n-th beat received
(the channels matched on all 6376 pairs each way). Latency is from the
sender's `protocol.io.tx` fire to the receiver's `protocol.io.rx`. Logs
`dma3-{phy1g,model1g}.log`, from `tests/ucie-oneway-parse.py`.

| Direction | Reference min / mean / max | Model |
|---|---|---|
| chip 1 -> chip 2, whole run | 81 / 84.33 / 115 | 83 / 83.00 / 83 |
| chip 2 -> chip 1, whole run | 81 / 84.69 / 124 | 83 / 83.00 / 83 |
| chip 1 -> chip 2, both chips storing | 81 / 84.64 / 108 | 83 / 83.00 / 83 |
| chip 2 -> chip 1, both chips storing | 81 / 84.96 / 124 | 83 / 83.00 / 83 |

Reference mean latency (chip 1 -> chip 2) by how many frames the sender sent
in the 32 cycles before the beat:

| Frames in prior 32 cycles | 0 | 4 | 8 | 12 | 16 | 17 | 20 | 24 | 28 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean latency | 82.9 | 83.3 | 83.4 | 84.1 | 84.8 | 88.8 | 95.5 | 103.9 | 111.0 | 114.3 |

- **The RTL queues bursts in `txAQ`.** The sender may put out up to one frame
  per cycle. Up to 16 frames per 32 cycles (the 0.5 drain rate) latency stays
  at 83–85; above that it rises about 2 cycles per extra frame, which is
  exactly a queue draining at 0.5 frames/cycle.
- **The model never sends faster than 0.5** (at most 16 frames in any
  32 cycles), so the same wait happens before `tx` fires instead of after.
  To first order the two should give the same total delay.
- **Traffic in the other direction does not add latency.** Mean latency is
  slightly lower when the reverse direction is busy (the sender is then less
  bursty).
- **The link accounts for only part of the gap.** In the both-chips script the
  RTL's beats average +1.6 and +2.0 cycles over 83, about +3.6 per round trip.
  The gap from throughput is about +11 cycles per round trip
  (548 cycles over 48 round trips of 32 requests). The model also waits
  before sending, which widens the gap rather than closing it. So at least
  ~8 cycles per round trip come from outside the link transit, between TL
  request and `tx` fire, or at the remote end.

## 6. Each request's round trip, step by step, Saturn DMA (2026-11-03)

Same runs, with every request's steps logged by TL source (`ucie-req` lines).
Logs `dma4-{phy1g,model1g}.log`, from `tests/ucie-req-parse.py`. Steps:
wait (request at the protocol until its A frame is sent), linkA (A frame
over the link), rxA (partner's rx buffer), remote (partner's SoC takes the
request until it sends the D frame), linkD, rxD (requester's rx buffer).

Means in cycles. "Alone" is chip 1 storing to chip 2 by itself (the 4
steady 512-request bursts); "both" is both chips storing at once.

| Requests | Run | wait | linkA | rxA | remote | linkD | rxD | total |
|---|---|---|---|---|---|---|---|---|
| chip 1's, alone | Reference | 0.00 | 83.3–84.4 | 1.00 | 5.7–6.6 | 83.6–83.9 | 1.00 | 174.9–176.4 |
| chip 1's, alone | Model | 0.00–0.19 | 83 | 1.00 | 6.0–6.1 | 83 | 1.00 | 174.1–174.3 |
| chip 1's, both | Reference | 0.19 | 84.87 | 1.02 | **19.41** | 84.45 | 1.00 | **190.93** |
| chip 1's, both | Model | 1.18 | 83.00 | 1.05 | **9.62** | 83.00 | 1.00 | **178.86** |
| chip 2's, both | Reference | 0.24 | 85.48 | 1.08 | 13.73 | 84.40 | 1.00 | 185.94 |
| chip 2's, both | Model | 0.99 | 83.00 | 1.18 | 12.26 | 83.00 | 1.00 | 181.43 |

Spread with both chips storing (cycles):

| Step | Run | p10 | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|
| remote, chip 1's requests (served by chip 2) | Reference | 6 | 16 | 38 | 56 | 69 |
| remote, chip 1's requests (served by chip 2) | Model | 6 | 8 | 15 | 27 | 34 |
| remote, chip 2's requests (served by chip 1) | Reference | 6 | 10 | 24 | 83 | 125 |
| remote, chip 2's requests (served by chip 1) | Model | 6 | 10 | 22 | 58 | 73 |
| linkA, chip 1's | Reference | 82 | 84 | 88 | 103 | 108 |
| linkD, chip 1's | Reference | 82 | 84 | 87 | 102 | 121 |

- **Most of the gap is at the far chip, not on the link.** For chip 1's
  requests the RTL is 12.1 cycles slower per round trip: +9.8 in the remote
  step, +3.3 on the link (A and D together), and -1.0 in the wait (the model
  holds frames back at the protocol, the RTL doesn't).
- **The remote step is the far SoC's own RTL**, the same in both runs: the
  partner's buses and DRAM taking the Put and acknowledging it, plus any wait
  to send the D frame. It's slower in the RTL only when that chip is also
  copying.
- **Likely cause (not confirmed):** in the RTL, `txAQ` takes each chip's own
  outgoing frames at up to one per cycle, so that chip's Saturn runs ahead in
  bursts (up to 31 frames in 32 cycles, section 5) and its local reads of the
  copy source contend harder with the incoming Puts. In the model the token
  bucket paces Saturn at 0.5 frames per cycle from the start.

## 7. Model with a 32-frame TX queue, Saturn DMA (2026-11-03)

`DualUcieNoPhyModelQueueSaturn1GHzConfig`: the model plus a 32-entry
flow-through queue between the protocol and the token bucket
(`UcieTLParams.noPhyTxQueueDepth = 32`), standing in for the controller's
`txAQ`. Log `dma4-modelq1g.log`.

| Script | Reference | Model | Model + queue | Model + queue mismatch |
|---|---|---|---|---|
| Store copy | 3376.33 | 3382.66 | 3386.66 | +0.31% |
| Load copy | 3716.00 | 3643.33 | 3657.66 | -1.57% |
| Both chips storing, chip 1 | 3427.66 | 3237.33 | 3275.66 | -4.43% |
| Both chips storing, chip 2 | 3409.66 | 3222.33 | 3210.00 | -5.86% |

Both chips storing, per-request steps (means):

| Requests | Run | wait | linkA | remote | linkD | total |
|---|---|---|---|---|---|---|
| chip 1's | Reference | 0.19 | 84.87 | 19.41 | 84.45 | 190.93 |
| chip 1's | Model | 1.18 | 83.00 | 9.62 | 83.00 | 178.86 |
| chip 1's | Model + queue | 0.15 | 84.31 | 11.21 | 83.96 | 181.76 |
| chip 2's | Reference | 0.24 | 85.48 | 13.73 | 84.40 | 185.94 |
| chip 2's | Model | 0.99 | 83.00 | 12.26 | 83.00 | 181.43 |
| chip 2's | Model + queue | 0.15 | 83.90 | 12.34 | 83.91 | 182.39 |

Credit-only frames in the both-chips burst: 33 / 33 (reference), 18 / 22
(model), 33 / 33 (model + queue).

Remote step for chip 1's requests, by how many A frames chip 2 itself sent in
the 64 cycles before (a proxy for chip 2's own copy activity):

| Chip 2 A frames in prior 64 cycles | 0–3 | 4–7 | 8–11 | 12–15 | 16–19 | 20–23 | 24+ |
|---|---|---|---|---|---|---|---|
| Reference | 11.5 | 20.8 | 24.2 | 20.2 | 13.6 | 16.3 | 13.2 |
| Model | 9.3 | 9.7 | 10.2 | 9.4 | 8.9 | 10.3 | 8.7 |
| Model + queue | 12.9 | 11.3 | 11.6 | 10.3 | 10.7 | 11.8 | 8.7 |

- **The queue makes the link match the RTL**: queueing now shows up in linkA
  and linkD as it does in the RTL (84.3 / 84.0 against 84.9 / 84.5), the wait
  before sending goes to ~0.15 like the RTL's, and credit-only frames match
  exactly.
- **It does not close the gap.** The remote step for chip 1's requests stays
  at 11.2 against the RTL's 19.4, and the both-chips script stays 4.4–5.9%
  fast.
- **The burstiness explanation from section 6 is ruled out.** At the same
  level of chip 2 activity, the RTL's remote step is about twice the model's.
  The extra time is inside chip 2's handling of chip 1's requests, from its
  SoC taking the request to the D frame leaving, and doesn't track chip 2's
  own traffic.
- **Next:** split the remote step into the SoC's service time (client A fire
  to D valid) and the wait to send the D frame (D valid to D fire, which
  needs `txAQ` space in the RTL and D credits in both).

## 8. Far chip's handling split: SoC service vs waiting to send D (2026-11-03)

Same three configs, with the far chip's client D logged when it first becomes
valid (`dv`) and, for every D frame sent, the cycles it waited because the
link wasn't ready (`io.tx.ready` low) or there was no D credit (`dAvail`
low). Logs `dma5-{phy1g,model1g,modelq1g}.log`.

Both chips storing, means in cycles:

| Requests | Run | soc (A into SoC to D valid) | dwait (D valid to D sent) | total |
|---|---|---|---|---|
| chip 1's | Reference | **19.41** | 0.00 | 190.93 |
| chip 1's | Model | 9.36 | 0.26 | 178.86 |
| chip 1's | Model + queue | **11.21** | 0.00 | 181.76 |
| chip 2's | Reference | 13.73 | 0.00 | 185.94 |
| chip 2's | Model | 11.93 | 0.33 | 181.43 |
| chip 2's | Model + queue | 12.34 | 0.00 | 182.39 |

D frames held up, both chips storing (per die, 1537 each):

| Run | Stalled | Link not ready (mean cycles) | No D credit |
|---|---|---|---|
| Reference | 0 / 0 | 0.00 / 0.00 | 0.00 / 0.00 |
| Model | 505 / 400 | 0.33 / 0.26 | 0.00 / 0.00 |
| Model + queue | 0 / 0 | 0.00 / 0.00 | 0.00 / 0.00 |

- **Channel priority and credits are ruled out.** In the RTL a response is
  never held at the protocol: no D frame waited for `txAQ` or for a credit.
  The model without the queue holds some D frames for a fraction of a cycle
  (token bucket), the model with the queue none.
- **The whole remaining gap is the far SoC's service time**, from the Put
  entering chip 2's system bus to its acknowledgement: 19.4 cycles in the RTL
  against 11.2 in the queued model.
- **The two SoCs are the same RTL.** The module hierarchies of the two configs
  differ only in the UCIe register port on the control bus
  (`coupler_to_d2d0_port_control`) and a reset synchronizer for the `d2d`
  clock group; the system bus, memory bus and DRAM path are identical.
- So the difference is dynamic: the far chip's bus and DRAM (DRAMSim) serve
  the incoming Puts more slowly in the reference run, for the same RTL. That
  points at timing alignment (which requests meet in the bus and DRAM queues,
  DRAM row and refresh state) rather than at the link model.

## 9. Model with the RX crossing timing, Saturn DMA (2026-11-03)

The reference never delivers a frame on cycles ≡ 3 (mod 5): the controller's
RX crossing from the 800 MHz sideband clock into the 1 GHz link clock has an
edge on only 4 cycles in 5, so a frame due on the fifth slips one cycle and
lands next to the following frame (gap pattern `3 1 2 2 2` in a steady
stream). `DualUcieNoPhyModelQueueRxSaturn1GHzConfig` adds that to the queued
model: `UcieRxCrossing` (`NoPhy.scala`) delivers frames only on cycles of a
free-running 0.8 phase accumulator, through a 4-entry queue
(`UcieTLParams.noPhyRxClockRatio = 0.8`). `linkLatency` left at 83. Log
`dma5-modelqrx1g.log`.

| Script | Reference | Model + queue | Model + queue + RX crossing | Mismatch |
|---|---|---|---|---|
| Store copy | 3376.33 | 3386.66 | 3426.33 | +1.48% |
| Load copy | 3716.00 | 3657.66 | 3651.00 | -1.75% |
| Both chips storing, chip 1 | 3427.66 | 3275.66 | 3327.33 | -2.93% |
| Both chips storing, chip 2 | 3409.66 | 3210.00 | 3317.33 | -2.71% |

Gap between beats arriving at chip 2, both chips storing (last 3073 beats):

| Run | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|
| Reference | 0.20 | 0.28 | 0.24 | 0.11 | 0.05 | 0.13 |
| Model + queue | 0.00 | 0.67 | 0.11 | 0.10 | 0.04 | 0.09 |
| Model + queue + RX crossing | 0.13 | 0.37 | 0.23 | 0.10 | 0.11 | 0.07 |

Both chips storing, chip 1's requests (means):

| Run | linkA | soc | linkD | total |
|---|---|---|---|---|
| Reference | 84.87 | 19.41 | 84.45 | 190.93 |
| Model + queue | 84.31 | 11.21 | 83.96 | 181.76 |
| Model + queue + RX crossing | 85.44 | 10.15 | 85.06 | 182.81 |

- **The concurrent gap halves (to -2.9% / -2.7%), but not for the reason
  expected.** Chip 2's SoC service time did not rise (10.2 against the
  reference's 19.4) even though arrivals are now clumped much like the RTL's.
  The gain comes from the crossing adding ~1.1 cycles each way, which also
  pushes the one-way store copy to +1.5%.
- **That extra cycle is double counting.** The calibrated 83 already includes
  the RTL's crossing; with the crossing modeled, `linkLatency` should drop to
  about 82.
- **So arrival clumping does not explain the far SoC's slower service.** The
  ~8 cycles per round trip in chip 2's SoC remain unexplained by anything the
  link delivers that we've measured (mean latency, spacing, priority,
  credits).
