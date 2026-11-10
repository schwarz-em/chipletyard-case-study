# M6 F2 read corruption: root cause (2026-11-09)

Investigation brief: from study-workload (see `results/m6/concur-f2/README.md`).
Status: **confirmed and fixed.** Reproduced in a reordering metasim; the F2 rebuild with fix 1 (m6fix, agfi-060c71d03f44d5770) runs clean and cycle-deterministic. See the end of this file.

## Summary

The bug is in rocket-chip's `AXI4ToTL`, which FASED only instantiates when the target memory port is wider than the host DRAM port. That makes it the 32-B port knob (`WithEdgeDataBits(256)`). It is not mempress 128, not FASED 128, and not q32.

- F2 host DRAM is 8 B wide (`F2Config`: `HostMemChannelKey.beatBytes = 8`).
- With the 8-B target port, FASED connects straight to host DRAM.
- With the 32-B target port, FASED inserts a width converter (`FASEDMemoryTimingModel.scala:252-277`):
  `AXI4ToTL -> TLFIFOFixer -> TLWidthWidget(32) -> TLXbar -> TLToAXI4 -> AXI4UserYanker`.

`AXI4ToTL` (rocket-chip `src/main/scala/amba/axi4/ToTL.scala`, unmodified from upstream) declares and emits TL source IDs inconsistently whenever `maxFlight` is not a power of 2:

| | Value |
|---|---|
| Declared per AXI ID (node `dFn`) | `IdRange(id*maxFlight*2, (id+1)*maxFlight*2)` |
| Emitted on A (`r_id`/`w_id`) | `Cat(id, r_count(id)(logFlight-1,0), rw)` = `id << (logFlight+1) \| ...` |
| Decoded on D | `ok_r.bits.id := source >> addedBits` |

The A-side encoding and the D-side decoding agree with each other, so the R ID is recovered correctly. But every downstream node uses the declared ranges. Here `maxFlight` comes from the target edge's `idReuse`:
- 53 with mempress 128 (`IrisStudy4MBWideMemMP128`, variant I / m6 / m6c).
- 41 with mempress 32 (`IrisStudy4MBWideMem`, variant H / m6b).

Neither is a power of 2. FASED passes it through unchanged: `toHostDRAMNode maxFlight = max(maxReadsPerID, maxWritesPerID)`, at `FASEDMemoryTimingModel.scala:242`.

### Evidence from the generated RTL

Corigine metasim builds; the F2 builds use the same FASED and rocket-chip source.

| Variant | idReuse | AXI4ToTL emits sources | TLToAXI4_0 maps source to host AXI ID |
|---|---|---|---|
| I (wide + MP128) | 53 | `{id[3:0], count[5:0], rw}` = blocks of 128, up to 2047 | blocks of 106 (`0x6a -> 1`, `212 -> 2`, ...), table ends at 1695 |
| H (wide, MP32) | 41 | same, blocks of 128 | blocks of 82, table ends at 1311 |

The tables are in `rtl-evidence.txt`. To regenerate them, run `awk '/^module AXI4ToTL\(/,/^endmodule/'` and the same for `TLToAXI4_0` on `FireSim-generated.sv`.

## Mechanism (sequence of events)

1. The target issues reads A then B on the same target AXI ID j. The ID is the same after the target's `AXI4IdIndexer(4)`, so mempress tags and L2 sources share it.
2. FASED's `AXI4ToTL` gives them sources `128j + 2c` and `128j + 2(c+1)`.
   - `r_count` is a free-running per-ID counter (0..63). It advances on every read, not just when reads are in flight.
3. `TLToAXI4` maps each source to a host AXI ID by the declared ranges: `floor(src / 106)` for I, `floor(src / 82)` for H. Sources past the table fall into the mux default, host ID 0.
   - So a target ID's reads are spread over 2-3 host AXI IDs. Every target ID crosses a boundary somewhere in each 64-count cycle, plus at the 63->0 wrap.
   - Example: target ID 0 in variant I uses host ID 0 for c = 0..52 and host ID 1 for c = 53..63.
4. AXI only orders responses within one ID. The F2 shell's DDR path may return host ID k+1 before host ID k. FireSim's metasim `mm_magic_t` never does this: it is zero-latency, strictly in order, and `ar_ready` is always 1.
5. `AXI4ToTL` restores the target ID (`source >> 7 = j`) correctly. But FASED's `ReadEgress` ReorderBuffer links host responses per target ID in host arrival order, and the timing model releases responses per ID in target order.
   - So B's data is handed to the target as A's response, and A's data as B's.
   - The target gets the wrong data, in units of whole 32-B beats (mempress Gets are 1 beat, L2 refills 2 beats).
6. If the swapped pair has different lengths (a 1-beat mempress Get and a 2-beat L2 refill on the same target ID), the egress's `last` comes from the host data. The target then gets the wrong number of beats for the request it thinks is completing. The target's `AXI4UserYanker`, `TLToAXI4` and L2 can't recover from that, which fits the decode hangs. This step is inferred, not observed.

## How it fits the symptoms

| Observation | Explanation |
|---|---|
| Only the m6 images; `_cg` (8-B port) clean | The 8-B port has no `AXI4ToTL` in FASED (host and target widths match) |
| Metasim passes everything | `mm_magic_t` never reorders across IDs |
| m6 DRAM runs not cycle-identical (1,673,155,736 vs 1,671,735,372 cycles; 4 vs 1 bad chunks). m6 spad runs and `_cg` runs are cycle-identical | Target data depends on host DDR response order, so FireSim's determinism breaks |
| Partly repeatable (chunk 7772 twice) | Host DDR timing is nearly the same from run to run |
| Errors in whole 32-B beats | Whole responses are swapped |
| Spad source clean; arena clean; unstaged decode bit-exact | The swap needs two reads on one target ID in flight across a host-ID boundary, plus a host reorder. Only the 128-deep mempress bypass stream makes that common. L2-only traffic should hit it too, just much more rarely. |

## Predictions for the in-flight diagnostic builds

- m6b (wide + q32, MP 32, FASED 32): **bad**. idReuse 41 is still not a power of 2. FASED 32 and MP 32 don't remove the adapter. It may be rarer, because fewer reads per ID are in flight.
- m6c (wide + q32, MP 128, FASED 32): **bad**.
- In the brief's decision table, "m6b bad" reads as "port or q32". It is the port: specifically, the FASED host-side width converter that the 32-B port brings in. The target's own 32-B bus and the q32 HBM queue are not involved.

## Fix options (none applied; both need a new F2 build)

1. **FireSim, smallest change.** `sim/midas/src/main/scala/midas/models/dram/FASEDMemoryTimingModel.scala:242`:
   ```scala
   maxFlight = Some(1 << log2Ceil(math.max(cfg.maxReadsPerID, cfg.maxWritesPerID))),
   ```
   Then `AXI4ToTL` declares blocks of `2 * 64 = 128`, matching its encoding. The 8-B (no-converter) path is unaffected, because there `maxFlight` only marks deinterleaver IDs as used.
2. **rocket-chip, root cause.** In `AXI4ToTLNode.dFn`, round `maxFlight` up to a power of 2, i.e. `IdRange(id << (log2Ceil(maxFlight)+1), (id+1) << (log2Ceil(maxFlight)+1))`, so the declared ranges match the `Cat` encoding. Use the same rounding in the module. This also covers rocket-chip's other `AXI4ToTL` users, e.g. `Ports.scala:176` (`ExtIn` slave port). It looks like an upstream bug and is worth reporting upstream.

Either fix keeps each target AXI ID on exactly one host AXI ID, which restores per-ID ordering.

Not a workaround: the 8-B port configs (variants A/D/E) avoid the converter, but they bring back the 8 B/cycle cap that m6 was built to remove.

## Confirming it

1. **Metasim with a reordering host model (cheapest, no FPGA).**
   - Change `mm_magic_t` (midas `src/main/cc/emul/mm.cc`) to keep one queue per AXI ID and, at each burst boundary, pick a random ID that has a pending burst. Add random latency.
   - Run `m6_concur` (DRAM source) on variant H or I. Expected: CHUNKERR or a hang. Then run it with fix 1. Expected: clean.
   - This is only a C++ driver change, but it relinks the metasim binary. Build it in a copy of the generated dir so the metasims study-workload uses are not touched.
2. **Assertions.** `TLToAXI4`'s `assert(!inc || count =/= maxCount)` won't catch this. A cheap synthesized assertion that would: in FASED, check that every `AXI4ToTL` A source is below the declared `endSourceId`. In variant I it fires as soon as any target ID ≥ 13 is used. FASED ReadEgress could also check that each response's host-side length matches the target request's `len`. The other two checks are cheaper, though.
3. **F2 after the fix.** Rebuild m6 with fix 1, then run the concur reproducer twice. Expected: clean and cycle-identical across repeats, like the spad source runs.

## Metasim confirmation (2026-11-09)

Setup:
- Isolated copy at storev:/scratch/schwarzem/hbm-inv-metasim. Nothing in chipyard-study-iris was modified.
- Host model: `mm_magic_t` with opt-in cross-ID read reordering (`MM_REORDER=1`). Each read burst gets a random latency of 1-64 cycles, and the R channel picks a random ready ID head. Order within an ID is kept, as AXI requires.
- Builds:
  - `I`: unchanged variant I RTL.
  - `Ifix`: variant I with a 3-line patch in `TLToAXI4_0` making host AXI ID = `source[10:7]`. This has fix 1's effect but is not the Scala change itself.
  - `base`: the 8-B port.
- Runtime confs: D.conf for I and Ifix, A.conf for base.

`dma_paths-all41984`, with reordering on (cycles / B-per-kcycle as printed):

| Path | I | Ifix | base |
|---|---|---|---|
| dram->spad | **FAIL** | PASS 3157 | PASS 8225 |
| dram->tcm0 | **FAIL** 3129 | PASS 3164 | PASS 9785 |
| dram->dram | **FAIL** 7904 | PASS 7895 | PASS 12615 |
| spad->dram, spad->spad, spad<->tcm0 | PASS | PASS | PASS |
| **Overall** | **FAIL (3)** | PASS | PASS |
| Host bursts returned ahead of an older burst on another ID | 1932 of 14663 | 2123 of 14663 | 1676 of 14663 |

The last row shows that reordering was active in all three runs, so the passes are not for lack of it.

Reading:
- Reordering alone breaks mempress DRAM reads on the 32-B-port build.
- The fix restores correctness, and its cycle counts equal those of the original in-order metasim (3157 and 3164). Host response order no longer affects the target.
- The 8-B path is immune.

Follow-up checks (`dma_paths-all41984`, reordering on):
- Ifix with a different seed (7) and max host latency 256: PASS. Every PATH line, cycles included, is identical to the default-seed Ifix run and to the original in-order metasim. With the fix, target timing does not depend on host timing.
- 32-B port with the q8 conf (A.conf):
  - I (unfixed) and Ifix both PASS with identical cycles. The host reordered 1507 and 1693 of 14663 bursts.
  - So q8 did not expose the bug in this run. It is still present in principle, because the ID mapping is the same. q8 likely keeps too few reads per target ID in flight for two of them to straddle a host-ID boundary often.
  - With q8, the 32-B port runs at roughly 8-B-port speed: dram->spad 8222 cycles vs 3157 on q32 (base 8-B: 8225), and dram->dram 11254 vs 7895. The 32-B port only pays off with q32.

200-chunk `concur-dram`, with reordering on (final):

| Build | chunkfail | arenafail | cycles | host read bursts returned ahead of an older burst on another ID |
|---|---|---|---|---|
| I | **200 / 200** | 0 | 16,816,540 | 186,584 of 448,179 |
| Ifix | 0 | 0 | 16,665,331 | 202,401 of 448,131 |
| base (8-B) | 0 | 0 | 16,831,007 | 198,156 of 448,165 |

Every chunk is corrupt in the unfixed build under reordering, which is far worse than on F2: this host model reorders much more aggressively than the F2 DDR path does.

F2 diagnostic builds (firesim-aws): m6b agfi-0dcfa170fb203c44c (WNS +0.063, WHS +0.009), m6c agfi-00d0a92d14ed87b4c (WNS +0.040, WHS +0.010). Concur dram+spad x2 is queued on both; the prediction is bad for both.

F2: the fixed build is firesim study/hbm-f2pcim-m6-fix 1f46ac30 + chipyard study/iris-m6-fasedfix ef27ef27, 16 MiB. Elaboration matched the prediction: the TLToAXI4_0 table switches every 128 sources, and r_count is [6:0]. It is in buildbitstream.

## F2 confirmation (2026-11-09)

m6fix (`agfi-060c71d03f44d5770`; firesim study/hbm-f2pcim-m6-fix 1f46ac30, chipyard study/iris-m6-fasedfix ef27ef27), 20000-chunk concur, logs in `results/m6/concur-f2/16mb_m6fix/`:

| Run | chunkfail | arenafail | cycles |
|---|---|---|---|
| concur-dram | 0 | 0 | 1,671,291,636 |
| concur-dram (repeat) | 0 | 0 | 1,671,291,636 |
| concur-sp | 0 | 0 | 1,671,283,418 |
| concur-sp (repeat) | 0 | 0 | 1,671,283,418 |

Pre-fix m6: 4 and 1 bad chunks, with diverging cycle counts (1,673,155,736 vs 1,671,735,372). With the fix, the DRAM-source runs are clean and cycle-identical across repeats, like the spad-source runs. The stream re-test on m6fix is pending (firesim-aws).
