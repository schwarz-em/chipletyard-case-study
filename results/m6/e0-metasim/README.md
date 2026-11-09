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
| F | 32 | 32 | 4, queue/window 32 | 33450 | 7.83 |
| G | 128 | 128 | 4, queue/window 32 | 32903 | 7.96 |
| H | 32 | 32 | 1, queue/window 32, 32-B memory port | 24490 (write 19531) | 10.70 (write 13.42) |
| I | 128 | 128 | 1, queue/window 32, 32-B memory port | 19142 (write 19057) | 13.69 (write 13.75) |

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

F and G (4 channels + queue 32, FG.conf) do not go past 8 B/cycle either, so the bank-group
hypothesis above is not the cap. The cap is the target's memory port: the chiplet's
AXI4 memory port is 64 bits (FireSim-generated.sv: `mem_axi4_0_w_bits_data [63:0]`;
rocket-chip WithDefaultMemPort uses MemoryBusKey.beatBytes = 8), i.e. at most 8 B/cycle at
1 GHz. Every variant past the 8-deep FASED queue sits at 7.7-8.0 B/cycle = 96-99% of it.
Summary of the stream's limits: FASED HBM queue depth 8 -> 4.4 B/cycle; memory port width
8 B -> 8 B/cycle; mempress outstanding depth and HBM channel count matter only through those.

H and I (`IrisStudy4MBWideMem[MP128]FireSimConfig` = WithEdgeDataBits(256): mbus and AXI4
memory port 32 B, confirmed `mem_axi4_0_w_bits_data [255:0]`; D.conf) widen the port.
With 32 outstanding, reads reach 10.7 B/cycle (32 x 32 B / 10.7 = ~96-cycle round trip:
the outstanding limit binds now) and writes 13.4. With 128 outstanding, reads and writes
both reach ~13.7 B/cycle. The next cap (~13.7) is not identified; candidates are the
32-entry HBM queue, HBM timing under the address map, and the bypass path. Not tested: the
32-B port with the 8-deep FASED queue of the F2 images.

Functional check of the wide-port config (variant I metasim; tiny, B=1, 4 steps, KERNELS=vme,
STAGE=mempress, built for a 4 MiB scratchpad): C=0 (all 156,672 B of weights streamed from HBM
each step) and Cmax (all resident) both pass K1. RECB is identical across C and identical to
the M5 gate-4 metasim (md5 b07eba99). Step DMA busy at C=0 is about 14.6k cycles for 156,672 B
(about 10.7 B/cycle while decoding). This configuration is what the f2_iris_study_{16,8}mb_m6
builds use (chipyard-iris-cg study/iris-m6-widemem 96a3730b, firesim study/hbm-f2pcim-m6
beee22d1, on firesim-aws's manager).

F2 images built from this configuration by firesim-aws (2026-11-09). Both meet timing; AWS
registration was pending at the time of writing.

| Image | AGFI | Clock | WNS | WHS | URAM | LUT |
|---|---|---|---|---|---|---|
| f2_iris_study_16mb_m6 | agfi-029f42fd1d83d4985 | 35 MHz | +0.032 | +0.010 | 512 (53%) | 52.8% |
| f2_iris_study_8mb_m6 | agfi-0ab77748328b27ec7 | 40 MHz | +0.038 | +0.009 | 256 | 52.8% |

- Source: chipyard-iris-cg study/iris-m6-widemem 96a3730b with firesim study/hbm-f2pcim-m6
  beee22d1, both local on the manager. That is the _cg base plus the D2D ring-fix driver.
- Platform config: WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseF2PCIMConfig.
- Runtime conf: hbm2-FRFCFS-2000-OP-REFSB-1ch-q32.conf, the 1ch conf with window and
  queue set to 32.
- The _cg images (M3-M5) are unchanged and remain the reference for the 4.4 B/cycle
  configuration.
