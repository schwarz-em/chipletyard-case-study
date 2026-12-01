# UCIe Link Timing Model — Plan

Goal: a cheap model for the UCIe FireSim bridge whose frame rate and latency
are close to the real `UcieTL` (controller + PHY), calibrated by measuring the
RTL with counters. Simulation performance comes first: the model should add
almost nothing to the FPGA design, and it's fine if it isn't perfectly
accurate.

This expands Phase 3b of `UCIE_BRIDGE_PLAN.md`; that file keeps status and
integration. Paths are relative to `chipyard-chiplet/`; `ucie/` means
`generators/ucie/scala/`, and `ud/` means `ucie/src/uciedigital/`.

---

## The model

Per direction, two pieces:

1. **Rate: a token bucket at the sender.** A fixed-point accumulator gains
   `f_limit / f_sbus` frames per cycle and is capped at one frame, so an idle
   link can't save up a burst. `tx.ready` is high when it holds a frame, and
   each fired frame subtracts one. This is a few flops. When
   `f_limit ≥ f_sbus` it is always ready.
2. **Latency: one constant, `linkLatency`, in `sbus` cycles.** It is added to
   `+d2d_latency` in FireSim, where it is applied on the host and costs no FPGA
   area or speed. In RTL sims it is a `ShiftRegister` in the harness's
   cross-connect.

`f_limit` is computed from the clocks; only `linkLatency` is measured.

| Mode | `f_limit` | At 16 GT/s |
|---|---|---|
| Controller (`controllerSel = ucie`) | `min(f_sideband, f_txDivClk)` = `min(800 MHz, laneRate / 32)` | 500 M frames/s |
| Mainband-TL (`mainbandMode = tl`) | `laneRate / 32` | 500 M frames/s |

In FireSim (`sbus` = 1 GHz) that is 0.5 frames per cycle.

**What it gets wrong, and why that's acceptable:**
- **Latency under load.** With `sbus` faster than the path (1 GHz against
  800/500 MHz), the real `txAQ` (32 deep) fills before backpressure reaches
  the protocol, which adds up to about 32 cycles of latency at saturation. The
  token bucket backpressures immediately instead. Throughput is the same.
- **Jitter.** The clock crossings add ±1–2 cycles depending on phase. The model
  uses the mean.
- **Credits.** These come out right for free: the protocol and its credit
  logic are the real RTL on both sides of the model. If the measured round
  trip is longer than the 63 credits cover, saturated throughput will be
  credit-limited in the model just as it is in the RTL.

### Why a constant latency is close

From the controller RTL (2026-11-01):
- Each frame is one 512-bit PHY word. There is no flit format, CRC or retry
  (`ud/d2dadapter/D2DAdapter.scala:55-56`).
- The controller adds 2 sideband-clock stages each way.
- The RX side never backpressures.
- The biggest term doesn't depend on load. In ACTIVE the logical PHY offers a
  word to `txUcieFifo` every sideband cycle, sending an idle word when it has
  no data (`ud/logphy/LogicalPhy.scala:517-533`). Since 800 MHz > 500 MHz,
  that 32-deep queue is always full, so every frame waits about 32 word times
  (~43 ns), whether the link is busy or idle.

Estimate by adding up the stages, not yet measured: 60–70 ns one way in
controller mode.

---

## Measuring `linkLatency` with counters

Measure the one-way time from the sender's protocol to the receiver's
protocol, at the protocol's frame interface, on an otherwise idle link:

- **Start:** the sender's `protocol.io.tx` fires with `tl_valid` set.
- **Stop:** the receiver's `protocol.io.rx.valid` with `tl_valid` set.
  Credit-only frames are ignored.
- **One frame in flight.** Requests are isolated (one Put or Get, then idle),
  so the next TL frame to arrive is the one that was sent, and no frame
  matching is needed.
- **The counter is in `UcieTLProtocol`** (`UcieTLParams.latencyMonitor`,
  off by default). It `printf`s every TL beat sent or received, with a cycle
  count since reset, on both dies (run with `+verbose`).
  `tests/ucie-latency-parse.py` pairs each tx with its rx. Cross-die
  subtraction relies on both dies leaving reset on the same cycle. The no-PHY
  run checks this: its link is a wire, and every beat reads 0 cycles.
- **Repeat about 10 times**, with idle gaps of different lengths so the clock
  phases differ, and use the mean (round to the nearest cycle).
- **Digital clock at 1 GHz**, FireSim's `sbus` frequency
  (`DualUcie1GHzConfig`), as well as the 500 MHz that the existing harnesses
  use. The crossings' sync stages count in digital-clock cycles, so the
  result depends on it.

Where to measure: **Chipyard RTL sim (`sims/vcs`), Chisel 7.** The controller
never goes on the FPGA, so the reference runs only need RTL sim. The model
runs in the same SoC with the same software, which is what the check below
needs (see [Running in Chipyard](#running-in-chipyard)).

A second, software-only measurement comes for free: time one uncached remote
load with `rdcycle` on `DualUcieConfig` and on `DualUcieNoPhyConfig` (whose
link has zero latency). Everything but the link is the same, so
`linkLatency ≈ (RTT_phy − RTT_nophy) / 2`, converted from core to `sbus`
cycles. It cross-checks the hardware counter.

Record each result here: mode, lane rate, digital clock, mean, min and max.

| Mode | Lane rate | Digital clock | `linkLatency` (cycles) | min / max |
|---|---|---|---|---|
| Controller | 16 GT/s (8 GHz bypass clock) | 500 MHz | **44** (A 43.73, D 43.55; 87 ns) | 43 / 44 |
| Controller | 16 GT/s (8 GHz bypass clock) | 1 GHz | **83** (A 82.88, D 83.14; 83 ns) | 81 / 84 |
| Mainband-TL | 16 GT/s | 1 GHz | — | — |

16 GT/s is the only lane rate that matters for now.

First measurement (2026-11-01, software method, `tests/ucie-latency.c`,
VCS, cores and all buses at 500 MHz, 16 isolated 8-byte remote loads each):

- `DualUcieConfig` (controller + PHY): RTT 104–106 cycles, mean 105.3.
  Link up 8262 cycles after `setup_ucie_digital` started.
- `DualUcieNoPhyConfig` (zero-latency link): RTT 18 cycles (first sample 25,
  then 18 for all 15 others).
- One-way link latency ≈ (105.3 − 18) / 2 ≈ **43.7 cycles ≈ 87 ns**, assuming
  A and D frames take the same time. That is above the 60–70 ns paper estimate.
  The hardware counter should confirm it and split it by direction.
- Remote-store timing is not usable: `fence` doesn't wait for the remote
  store's acknowledgement (3 cycles every time).
- Run logs: `sims/vcs/output/lat/{phy,nophy}.log`.

Hardware counter and 1 GHz (2026-11-02, same test, 49 isolated requests per
run: 16 stores, 16 timed loads, 16 check loads, and the done flag):

| Config | A one-way | D one-way | Remote turnaround | `rdcycle` remote-load RTT |
|---|---|---|---|---|
| `DualUcieNoPhyConfig` (500 MHz) | 0 | 0 | 7 | 18.43 |
| `DualUcieNoPhy1GHzConfig` | 0 | 0 | 7 | 18.43 |
| `DualUcieConfig` (500 MHz) | 43.73 (43–44) | 43.55 (43–44) | 7 | 105.31 |
| `DualUcie1GHzConfig` | 82.88 (81–84) | 83.14 (81–84) | 7 | 183.93 |

All values are in digital-clock cycles. The turnaround is the typical value;
the first request and the occasional one that misses in the remote cache take
longer.

- **The counter agrees with the software method.** At 1 GHz,
  (183.93 − 18.43) / 2 = 82.75, and the counter gives 82.88 / 83.14.
- **A and D are symmetric.** One `linkLatency` covers both directions.
- **The spread is ±1.5 cycles** (clock phases), so a constant latency is a
  good model when the link is unloaded.
- **The latency is close to constant in ns:** 87 ns at 500 MHz, 83 ns at
  1 GHz. Most of it is in the PHY and controller clocks. The few ns saved at
  1 GHz are the digital-side sync stages. So set `linkLatency` per digital
  clock: 83 cycles at 1 GHz (FireSim), 44 at 500 MHz.
- **The link works at 1 GHz with no RTL change.** It came up after 15494
  cycles (15.5 µs, against 16.5 µs at 500 MHz), and all transfers passed.
- Logs: `sims/vcs/output/lat/{nophy500,nophy1g,phy500,phy1g}-mon.log`.

---

## Steps

1. **Measure** (above). Controller mode first, since it's what the chip runs.
2. **`UcieLinkModel`** (`ucie/src/tilelink/`, Chisel 6-clean or covered by
   `tools/chisel6-compat`).
   - It contains the token bucket, and `UciePacketIO` gets a `txReady` that
     `UcieTLNoPhy` drives `protocol.io.tx.ready` from (today it's `true.B`).
   - Params: `UcieLinkModelParams(mode, laneRateGTs, fSbusMHz, linkLatency,
     bypass)`. `bypass = true` keeps today's unthrottled link.
   - It exposes `latencyCycles` so the RTL harness and the FireSim runtime
     config use the same number.
3. **Wire it in.**
   - `WithD2DLinkBridge`'s UCIe case and `WithMultiChipD2D` put the model on
     each die's port.
   - The FireSim runtime config sets `+d2d_latency` to `linkLatency` plus
     whatever wire/package latency is wanted.
4. **Check: no-PHY + model against the full controller + PHY RTL.** See
   [Checking the model](#checking-the-model) below.
5. **FireSim vs RTL sim.** Run `d2d-test` on `DualUcieNoPhyConfig` + model in
   RTL sim, and on `UCIeFireSimConfig` + model in metasim, with the same
   params. Cycle counts should be identical. This checks the bridge wiring,
   not the model's accuracy.
6. **Later, only if needed** (3c in `UCIE_BRIDGE_PLAN.md`): training delay as
   `trainCycles` with `txReady` low after reset, link-down windows, and the
   sideband-TL rate profile.

---

## Checking the model

Run the same TileLink traffic over two links and compare what the TL side
sees:

- **Reference:** two full `UcieTL` dies (controller + PHY), bumps
  cross-wired, controller mode, trained to ACTIVE before traffic starts.
- **Model:** two `UcieTLNoPhy` dies, each with `UcieLinkModel`, and a
  `linkLatency`-cycle `ShiftRegister` in each direction of the cross-connect.

### One harness, two links

The Chipyard multi-chip harness, with the two configs from
[Running in Chipyard](#running-in-chipyard). Traffic comes from software on
each chip rather than a `TLDriver`, but the shape is the same: the only
difference between the two runs is the link. (A bare `ucie/test` harness with
`TLDriver`s, described below, is the fallback if the SoC sims are too slow.)

- **Per die:** a `TLDriver` on the manager port running the traffic script,
  and a `TLRAM` behind `TLBackpressureTestWidget` on the client port. Both dies
  send, so A and D frames share each direction as they do in a real run.
- **Clock:** the digital clock at 1 GHz on both dies (FireSim's `sbus`). In the
  reference run the PHY and sideband clocks run at their real rates.
- **Start:** traffic starts when the link is up: after training on the
  reference, at reset on the model. Counters start then too, so training time
  doesn't enter the comparison.
- **Reference bring-up:** the sequence from the existing controller test,
  run through the register `TLDriver`. If that test already has a two-die PHY
  harness, extend it.

### Counters (same on both links, read by taps from the harness)

| Counter | What it measures |
|---|---|
| Per-request latency, at each driver | Cycles from A fire to D fire; min, mean, max |
| Script completion | Cycles from traffic start to the last response |
| TL frames sent per direction, and `protocol.io.tx` stall cycles | Throughput and backpressure (rate and credits) |
| One-way frame latency (isolated requests only) | Same counter used to calibrate `linkLatency` |

### Traffic

| Script | Exercises |
|---|---|
| Isolated Gets and Puts with idle gaps | Unloaded latency; credit return by timer |
| Saturating Puts (`maxInflight = 32`) from one die | Rate limit, credit-limited throughput |
| Saturating Gets from both dies at once | A and D sharing a direction |
| Bursts of N, then idle | Queue fill/drain; where the model's missing `txAQ` buffering shows most |
| Saturating with the far RAM stalled (`stallCycles`) | Credit exhaustion and recovery |

`linkLatency` is calibrated from the isolated requests only. Everything else is
validation data the model was not fitted to.

### Pass criteria (initial)

- Mean per-request latency within ±5% on every script.
- Script completion within ±5%.
- Frames per cycle on the saturating scripts within ±5%.

If only the burst and saturating scripts miss, and by roughly the `txAQ`
depth, that is the known gap. Decide then whether it's worth a small elastic
buffer in the model.

Results of every check so far are in `UCIE_LINK_MODEL_RESULTS.md`. Its
"Summary and known gap" section records the accepted ~5% gap when both chips
stream at once, and an unverified idea for a bidirectional copy speedup.

---

## Running in Chipyard

Two configs that differ only in the link, plus one C test:

- **Reference:** `DualUcieConfig` (two `UcieChipletConfig` chips, PHY bumps
  cross-wired by `WithMultiChipUcieD2D`), software selects controller mode.
- **Model:** `DualUcieNoPhyConfig` with `UcieLinkModel` on each port.
- **Test:** a port of Iris's `software/ucie-digital-loopback.c`
  (`setup_ucie_digital` on each chip, then remote traffic), extended with the
  traffic scripts and `rdcycle` timing. The no-PHY build skips the setup call.

Setup the reference needs (one-time, RTL sim only):

1. **Chisel 7 build:** `USE_CHISEL7=1 FIRTOOL_BIN=~/.cache/llvm-firtool/1.140.0/bin/firtool`,
   with the few IPs that don't compile under Chisel 7 (mempress, gemmini,
   compress-acc, caliptra-aes-acc, fixedpoint) temporarily commented out of
   `build.sbt`. Not committed.
2. **`generators/ucie` stays at `ucie-bridge`** (no bump to UCIe `main`).
3. **Attach the UCIe register port.** Nothing in Chipyard couples
   `UcieChipletLink.regNode` to a bus yet, so software can't reach the
   registers. Port Iris's `IrisTop` block (couple each link's `regNode` to the
   router's control bus) as a `DigitalTop` mixin.
4. **`sim = true`** in `UcieChipletConfig`'s `UcieTLParams` (training timeouts).
5. **`ucie.h`** for the test: copy Iris's (same UCIe commit; offsets are
   relative to the base). Base `0x8000`.
6. **Clocks:** `WithUcieChipletFrequency(f)` sets the link's `d2d` group,
   the cores and all buses to `f` (`DualUcie1GHzConfig`,
   `DualUcieNoPhy1GHzConfig`).
7. **Second-chip printfs and asserts:** `scripts/uniquify-module-names.py`
   now copies firtool's layer bind files for the second chip's uniquified
   modules. Before this fix, none of chip 2's printfs or assertions were
   compiled into multi-chip sims.

The latency counter is `UcieTLParams.latencyMonitor`, in `UcieTLProtocol`;
both chiplet configs turn it on.

## Things to keep in mind

- **32 GT/s is unsupported.** There `f_txDivClk` (1 GHz) > `f_sideband`
  (800 MHz), and the RTL asserts on `rxUcieFifo` overflow. The model should
  `require` a lane rate ≤ 25.6 GT/s in controller mode.
- **Behavioral PHY.** The PHY's share of the latency is whatever its behavioral
  models say. The model matches the RTL, not silicon.
- **Mainband-TL RX may drop frames.** `rxTlFifo.io.enq.valid := selMbTl`
  ignores `enq.ready`. If `txDivClk` is faster than the digital clock, the
  queue may fill with idle words and drop valid ones. At 16 GT/s `txDivClk`
  is 500 MHz, so 1 GHz digital is safe, but 500 MHz digital is right at the
  edge.

## Open questions

- Where does the existing controller test live, and does it run two dies with
  the PHY?
- Is ~32 cycles of missing latency under saturation acceptable, or is a
  small elastic buffer in the model worth its FPGA cost? (Only revisit if the
  saturating check shows it matters.)
