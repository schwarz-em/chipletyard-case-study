# Shuttle drops Saturn FP-scalar writebacks (vfmv.f.s, FP reductions to f-regs)

Patch: `shuttle-vector-fp-writeback.patch` (against generators/shuttle a536ed1, the Iris fork). The same code is on upstream ucb-bar/shuttle master 622f08b at `src/main/scala/exu/Core.scala:1336`.

Status 2026-11-10:
- The mechanism is verified by reading the source.
- The patch is not elaborated or simulated.
- Confirmed on F2 by bench/fs_micro tests 1, 9 and 10 (see "Observed").

## The bug
`src/main/scala/exu/Core.scala:1382-1389` (a536ed1):
```scala
io.vector.get.resp.ready := Mux(io.vector.get.resp.bits.fp,
  !fp_load_val && !(divSqrt_val && divSqrt_wdata.valid),   // accept
  ll_arb.io.in(3).ready)
when (!fp_load_val && (!divSqrt_val && divSqrt_wdata.valid)) {  // write
  ll_fp_wval := io.vector.get.resp.valid && io.vector.get.resp.bits.fp
  ...
```
The two conditions differ:
- **Accept** reads `!(divSqrt_val && divSqrt_wdata.valid)`.
- **Write** reads `(!divSqrt_val && divSqrt_wdata.valid)`.

They disagree whenever `divSqrt_wdata.valid` is 0. In that case Saturn's FP response handshakes (`resp.fire`) but nothing is written to `fregfile`, and the f-register's scoreboard entry is never released. The next instruction that reads or writes that register stalls forever.

The stalled instruction also blocks interrupts. Shuttle attaches an interrupt to the uop in rrd, and that uop has to get past the same hazard checks (Core.scala:261-268, 330-383, 675, 997). So the hart wedges, and a CLINT software interrupt is never taken.

## When `divSqrt_wdata.valid` is 0
- **From reset until the first `fdiv`/`fsqrt` completes.** `divSqrt_wdata` is a `Reg` with no reset (Core.scala:929). It is cleared when a divide starts (line 948), set when it finishes (line 952), and never cleared after that.
  - FPGA and FireSim metasim initialise registers to 0.
  - VCS with `RANDOMIZE_REG_INIT` initialises them randomly.
  - So the bug shows on FireSim and is often hidden in VCS.
- **While any `fdiv`/`fsqrt` is in flight.** The divide start clears `valid`, so the write term `!divSqrt_val` is false throughout.

## Observed
- **M4, 2026-11-07** (`results/m4/gate4-metasim/README.md`): `vfmv.f.s` hung hart 0 on the IrisStudy FireSim metasim, in `bench/fs_micro.c` tests 1 and 6, which contain no divide. It ran fine in VCS RTL simulation of the same config. Both match the reset case.
- **The workaround in llm-bm** reads element 0 with `vmv.x.s` + `fmv.w.x`, which goes through the integer writeback path (`ll_arb`, correct handshake). That path never hangs in isolation.

- **F2 confirmation, 2026-11-10** (D1 image agfi-03368b7c40f7f38c6, `results/m6/probe2-f2/fs_micro*-q32.uartlog`). All three cases match the prediction:

  | test | sequence | predicted | F2 |
  |---|---|---|---|
  | `fs_micro1` | `vfmv.f.s` from reset, no divide ever completed | hang | hung after "MICRO 1 begin" |
  | `fs_micro9` | one `fdiv.s` completed, then `vfmv.f.s` | pass | passed (result 0x40500000 = 3.25) |
  | `fs_micro10` | one `fdiv.s` completed, then `vfmv.f.s` while an independent `fdiv.s` is in flight | hang | hung after "fdiv done" |

  Cases 1 and 9 differ only in whether a divide has ever completed. Cases 9 and 10 differ only in whether a divide is in flight. Both are exactly the two conditions the analysis predicts.

## Fix
Make the write condition the same as the accept condition:
```scala
when (!fp_load_val && !(divSqrt_val && divSqrt_wdata.valid)) {
```
- When a divide result is waiting to be written, the elsewhen branch above writes it, and the vector response is held off by `ready`, as before.
- Otherwise every accepted FP response is written.

## Related issues (seen while reading, not verified end to end, not patched)
- **`divSqrt.io.inValid` (line 937) isn't gated by `xcpt`, `needs_replay` or a com kill.** A replayed or interrupted `fdiv` can start a divide whose result is later written to `rd` for an instruction that never retired. That would also widen the window for the bug above.
- **The integer divider's `div.io.req.valid` (line 961) isn't gated by `needs_replay`.**

## Not the cause of the M6 F2 wedge
The M6 GPT-OSS binaries contain no live `vfmv.f.s` (`tools/check_vfmv.py`), and they still wedge hart 0. That wedge is tracked separately: `results/m6/probe-f2/README.md`, `llm-bm/build-fpga/m6-probe2/MANIFEST.txt`.
