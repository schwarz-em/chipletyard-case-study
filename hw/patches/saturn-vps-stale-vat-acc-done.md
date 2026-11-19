# Saturn drops a reduction when a stale-VAT `acc_done` lands on its dispatch cycle

Patch: `saturn-vps-stale-vat-acc-done.patch`, against generators/saturn 536774b (Iris). The same code is on upstream ucb-bar/saturn-vectors master (`Backend.scala:481`, `SpecialSequencer.scala:186`).

Status 2026-11-11:
- **Reproduced in RTL simulation** (VCS `IrisStudyRTLConfig`), using `llm-bm/bench/fs_vatwrap.c`. Each trial runs a reduction R0, then N non-reduction ops, then X = `vfabs`, then the reduction R1, then `vse32` → `flw`.
  - It wedges at N = 31 (exactly the 32-VAT wrap) and at no other N in 28..34.
  - A UCLI probe of the wedge shows the wdbg2 state: the vps has `valid=0, acc=1`, the vxs-fp is waiting with R1's VAT, and the vss holds the `vse32`.
- **The fix removes it in RTL.** With the equivalent edit applied to the generated Verilog (private VCS build in `build/vcs-vpsfix/`), all 2688 trials pass, including the one that wedged.
- **Not yet done:** the Scala patch compiles with scalac but is not yet elaborated. The repro has not yet been run on F2: the ELFs are in `llm-bm/build-fpga/m6-vatwrap/`.
- **F2 image built (2026-11-11):** agfi-0f2093c132824f011, the N8P3 config (`cy-m7n8`) with this patch and `shuttle-vector-fp-writeback.patch`. Post-route WNS +0.061 ns, WHS +0.010 ns, TNS/THS 0. HWDB `f2_iris_study_16mb_m7n8p3_fix` (q32) and `_fix_q8`. Fixcheck B (the check ELFs in `llm-bm/build-fpga/m6-fixcheck/`) was launched 19:35 UTC; results go to `results/m6/fixcheck-f2/n8p3fix/`. The control is the unfixed N8P3 image agfi-05fc7570d267529a7 (fixcheck A: every repro wedged as predicted).
- **Details:** `results/m6/rtl-repro/README.md` (Round 3).
- **Side note:** in this wedge, Shuttle does not take a pending timer interrupt either, so a timer watchdog can't catch it.

## Observed stuck state (results/m6/wdbg2-f2, p2-base q32, cycle-identical to D1)
Live VATs: 17 (`vfredmax.vs v16,v16,v1`) and 18 (`vse32.v v16`); `vat_head=17`, `vat_tail=19`. The stuck state is identical on every cycle of the window.

| unit | state |
|---|---|
| vxs1 (fp) | busy, vat 17, element phase (rvs2 requested). Every hazard and port is clear, but `iss_valid=0` because `acc_valid=0` (`ExecuteSequencer.scala:278`) |
| vps | **busy = 0**, `inst.vat = 17`: it was dispatched the vfredmax and then dropped it |
| vss | vat 18 (the vse32), held by older_writes on v16, so `sdata` is never offered |
| VMU | siq holds the vse32 with its address side done and no data (`../results/m6/wdbg-f2`) |
| Shuttle | the `flw` from the same stack slot replays on scalar_check. The IPI handler's `amoswap.aq` waits on `vec_bsy` |

The three `debug_id` asserts (`StoreSegmenter.scala:42`, `Backend.scala:474`, `Mem.scala:383`) were synthesized and never fired, so this is not a beat mismatch.

## Mechanism
`SpecialSequencer.scala`:
```scala
io.dis.ready := !valid || (tail && io.iss.fire && !io.dis_stall && !acc)
when (io.dis.fire) { valid := ...true; inst := dis_inst; acc := reduction; ... }
...
when (io.acc_done && acc) { valid := false.B }   // line 186: written later, so it wins
```
`Backend.scala:578-588`:
```scala
when (vxs.io.vat === vps.io.vat && vxs.io.busy) {        // vps.io.vat = inst.vat, even when the vps is idle
  ...
  when (vxs.io.iss.fire && vxs.io.iss.bits.tail) { vps.io.acc_done := true.B }
}
```
After a reduction R0 (VAT V0) completes, the vps goes idle. It keeps `inst.vat = V0` and `acc = 1`.

VAT IDs are 5 bits (`vatSz = 5`), so they wrap after 32 vector instructions. Suppose a later instruction X gets VAT V0 again, and X fires its tail in any vxs on the same cycle that the idle vps accepts the next reduction R1. Then:
1. `acc_done` is asserted (the VAT matches, and X is busy and firing its tail);
2. `acc` is still R0's 1 that cycle;
3. so the `acc_done` statement overrides the dispatch's `valid := true`.

R1's inst is latched (so `vat = R1's`), but the vps is not valid. R1's vxs half waits forever for `acc_valid`.

This needs an exact cycle coincidence after a gap of a multiple of 32 VATs since the vps's last reduction. That explains the history:
- **Deterministic per binary:** FireSim is cycle-accurate, so a given binary hits or misses the coincidence the same way every run.
- **Moves with any timing change:** prints, kernels, a fence or a delay all shift the alignment (`../results/m6/hang-workaround.md`).
- **The site.** The run hangs at the first quant reduction after attention, where a long run of non-reduction vector ops follows attention's last reduction.
- **sabs is clean.** No reductions in quant means no vps dispatch at that point.
- **The standalone `fs_vstall` loops never hit it.** Their reductions come every 8-13 VATs, so the stale VAT is never reused before the next reduction.

## Fix
Only let a vxs signal `acc_done` (and drive the acc handshake) while the vps actually holds the reduction. Also guard the clear in the vps:
```scala
// Backend.scala
when (vxs.io.vat === vps.io.vat && vxs.io.busy && vps.io.busy) {
// SpecialSequencer.scala
when (io.acc_done && acc && valid) {
```
While the vps is busy with a reduction, its VAT is live and unique, so a match there is the genuine partner. Either change alone closes the race; both together are defensive.

## Workaround without RTL changes
Software can't reliably avoid the alignment. For the M6 runs, `-DQUANT_SCALAR_ABSMAX` removes quant's reductions, and gates 5-6 were completed with it. The race can still hit any other reduction that follows a gap of ≥ 32 VATs since the previous one: attention's max/sum, `vfredusum` in the norms.
