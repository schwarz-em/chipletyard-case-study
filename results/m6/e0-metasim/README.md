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

A equals the baseline and C equals B, cycle for cycle: outstanding depth 32 -> 128 changes
nothing; the single-channel HBM model is the cap. B.conf = A.conf with chAddr at bit 10
(mask 3) and bank/pc/row offsets moved up by 2. Open: the HBM model's per-channel
transactionQueueDepth / schedulerWindowSize are built at 8; whether the 1-channel cap is a
property of HBM or of that queue depth is untested.
