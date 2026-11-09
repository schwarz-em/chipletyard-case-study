# M6 E0 check: HBM stream vs copy-engine outstanding depth and HBM channels (2026-11-08)

Metasim, single node, FireSim VCS, chipyard-study-iris (uncommitted config additions:
`IrisStudy4MBMP128FireSimConfig` in firechip TargetConfigs.scala, `WithFuncModelLimits128`
in midas FASEDTargetConfigs.scala). Bench: `bench/dma_paths.c -DDRAM_ONLY -DN=262144`
(mempress, one 256 KiB copy each way, L2-bypass alias). `run.sh <A|B|C> <elf> <conf>`.

| Variant | mempress outstanding | FASED func limit | HBM channels | dram->spad | B/cycle |
|---|---|---|---|---|---|
| M3 baseline | 32 | 32 | 1 | 59191 | 4.42 |
| A | 128 | 128 | 1 | 59191 | 4.42 |
| B | 128 | 128 | 4 (quad model, 1 KiB interleave) | 33710 | 7.77 |
| C | 32 | 32 | 4 (quad model, 1 KiB interleave) | 33710 | 7.77 |
| D | 32 | 32 | 1, HBM queue/window 32 (built 8 elsewhere) | 33921 | 7.72 |
| E | 128 | 128 | 1, HBM queue/window 32 | 33190 | 7.89 |

A equals the baseline and C equals B, cycle for cycle: outstanding depth 32 -> 128 changes
nothing; the single-channel HBM model is the cap. B.conf = A.conf with chAddr at bit 10
(mask 3) and bank/pc/row offsets moved up by 2. D (`WithHBMQueue32`, uncommitted in
midas FASEDTargetConfigs.scala; D.conf sets the window and queue registers to 32) answers the
open question: one channel with a 32-entry scheduler window and transaction queue streams as
fast as four channels with 8. The 4.4 B/cycle cap of every FPGA run so far (M3-M5) is the
FASED HBM model's build-time queue depth of 8, not HBM and not mempress. At 7.7 B/cycle with 32
in flight the round trip is ~133 cycles, so the 32-outstanding limit might bind next.
E (queue 32 + 128 outstanding) says it barely does: +2%. The next cap near 8 B/cycle fits
HBM timing under this address map (hypothesis, not tested). The bank field starts at bit 10,
so a sequential stream issues 1 KiB of 32-B column reads to one bank group, and tCCDL = 4
cycles allows at most 32 B / 4 = 8 B/cycle. The map is runtime-programmable (mm_bankAddr_*),
so a finer bank-group interleave can be tested on the D or E binary without a rebuild.
