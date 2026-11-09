# M6 first F2 tests on the "m6" images

Status: proposed 2026-11-09, not yet run. No binaries are built yet.

This doc explains the first two FPGA tests for the new "m6" F2 images. A new agent (or firesim-aws)
should be able to build, run and judge them from this doc plus the files it points to.

## Background: why there are new images

Every F2 run so far (M3–M5) used the `_cg` images. On those images the copy engine streams weights
from HBM at about **4.4 B/cycle**. A metasim study on 2026-11-08/09 found where that limit comes
from. See `results/m6/e0-metasim/README.md`, which has all nine variants and their logs.

- **The limit is FASED's HBM queue depth of 8.** FASED's HBM model is built with an 8-entry scheduler
  window and transaction queue. That caps the stream at 4.4 B/cycle.
  - It is not the HBM timing.
  - It is not the copy engine's 32 outstanding requests: raising those to 128 changed nothing.
  - It is not the channel count: 4 channels only helped because they bring four times the queue space.
- **The next limit is the chiplet's AXI4 memory port.** It is 64 bits wide (`MemoryBusKey.beatBytes`
  = 8), which allows at most 8 B/cycle.
- **With all three changes the stream reaches 13.7 B/cycle** in metasim:
  - a 32-B memory port (`WithEdgeDataBits(256)`);
  - a 32-entry HBM queue (`WithHBMQueue32`);
  - 128 copy-engine outstanding requests (`WithMemPressOutstanding(128)`, with the FASED limit
    raised to 128).

  With 32 outstanding instead, reads reach 10.7 B/cycle.

The "m6" images contain exactly that configuration. firesim-aws built them on 2026-11-09:

| Image (HWDB name) | AGFI | Scratchpad | Clock | WNS / WHS |
|---|---|---|---|---|
| f2_iris_study_16mb_m6 | agfi-029f42fd1d83d4985 | 16 MiB | 35 MHz | +0.032 / +0.010 |
| f2_iris_study_8mb_m6 | agfi-0ab77748328b27ec7 | 8 MiB | 40 MHz | +0.038 / +0.009 |

- **Source:** chipyard-iris-cg `study/iris-m6-widemem` 96a3730b and firesim `study/hbm-f2pcim-m6`
  beee22d1. Both are local branches on firesim-aws's manager.
- **Platform config:** `WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseF2PCIMConfig`.
- **HBM channels:** 1.
- **Runtime conf:** `hbm2-FRFCFS-2000-OP-REFSB-1ch-q32.conf`. This is the old 1-channel conf with
  `+mm_schedulerWindowSize_0=32` and `+mm_transactionQueueDepth_0=32`.
- **Already checked:** a metasim of the same configuration passed tiny decode at C=0 and Cmax, with K1
  and RECB both matching the earlier runs.
- **The old `_cg` images are kept as the reference.** They are the 4.4 B/cycle configuration, so do
  not mix the two in one comparison without labelling which is which.

Known constraint for every FireSim binary: `vfmv.f.s` hangs hart 0. `tools/check_vfmv.py` must
report "0 live" for every ELF before it is handed off.

## Test 1: HBM stream on F2 (does the hardware match metasim?)

**Question.** On the m6 images, does the copy engine really stream DRAM → scratchpad at about
13.7 B/cycle (metasim variant I)? And on the old `_cg` image, does it really stream at about
4.4 B/cycle (metasim baseline)? Neither number has been measured on F2 yet; only metasim has
measured them.

**Binary.** Use `llm-bm/bench/dma_paths.c` (the copy engine is mempress on hart 1, through the
L2-bypass alias). Build it with `-DDRAM_ONLY -DN=262144`: one 256 KiB copy DRAM→spad and one
spad→DRAM, each checked. The metasim used this same binary, so the numbers compare directly:

```
riscv64-unknown-elf-gcc -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany \
  -specs=htif.specs -DDMA_HART=1 -DHAVE_MEMPRESS -DDRAM_ONLY -DN=262144 \
  llm-bm/bench/dma_paths.c -o dma_paths-dram256k.riscv
```

(Source `/scratch/schwarzem/chipyard-study-iris/env.sh` first.) A copy is in
`llm-bm/build/m6/e0/dma_paths-dram256k.riscv`. A 1 MiB variant (`-DN=1048576`) shows the
sustained rate better if 256 KiB is too short. Run it alongside 256 KiB if you want both.

**Runs.** Single node, so the D2D links are in loopback. Use the M4 single-chip settings:
`+d2d_latency=3072 +fesvr-step-size=3072`.
1. f2_iris_study_16mb_m6, with the q32 runtime conf.
2. f2_iris_study_8mb_m6, the same. This should match run 1, because the scratchpad size doesn't matter
   for this test.
3. The old 16 MiB `_cg` image (agfi-0a4deb5e608cce3ac) with its normal conf. This gives the F2
   baseline.

**Output.** The binary prints `PATH <name> <bytes> <cycles> <B/cycle x100> PASS|FAIL` per direction,
then `dma_paths: PASS (0 failures)`.

**Expected values (metasim, cycles for 256 KiB):**

| Image | dram->spad | spad->dram |
|---|---|---|
| m6 | 19142 (13.69 B/cycle) | 19057 (13.75 B/cycle) |
| old `_cg` | 59191 (4.42 B/cycle) | 60963 (4.30 B/cycle) |

**Pass.**
- Both directions print PASS.
- The m6 runs are within a few percent of metasim.
- If F2 differs from metasim by more than about 5%, treat that as a finding and do not proceed on the
  metasim numbers. Earlier work showed F2 and metasim agree to within a few cycles (M5 gate 0), so a
  large gap would mean the image is not what we think it is.

**Results go to** `results/m6/stream-f2/<image>/dma_paths-dram256k.uartlog`.

## Test 2: single-chip stories15M capacity sweep (does SRAM still matter?)

**Question.** This is the study's main question (PLAN.md): how much does on-chip SRAM capacity help
decode when HBM is about 3× faster than on the M4 images? M4 measured, on the `_cg` images at
4.4 B/cycle:
- B=1, all weights spilled to HBM (C=0): 4.27M cycles per token.
- B=1, the 16 MiB scratchpad full (Cmax): 2.33M cycles per token.

That is a 1.8× gain from SRAM. With HBM at about 13.7 B/cycle the spilled case should speed up a
lot, and the gain should shrink. This test measures by how much.

**Binaries.** Reuse `llm-bm/build-fpga/make_m4_fpga_bins.sh` unchanged. The m6 images change only the
hardware, not the software interface, so the same build works. It produces:
- `s4-15M-B{1,4}-n32-C0`: all spilled.
- `s{4,8,16}-15M-B{1,4}-n32-Cmax`: the scratchpad full, built for 4, 8 or 16 MiB.
- `s16-15M-B1-n32-C{2,4,8,12}M`: the B=1 capacity sweep.
- `ref-15M-B{1,4}-n32`: the unstaged reference.

All binaries are stories15M, 32 steps, `--check` against the golden (K1, teacher-forced),
KERNELS=vme, blob v2, STAGE=mempress. A binary built for S MiB runs on any image with at least S MiB.
The script ends by running `check_vfmv.py`. Write the output to a new directory (for example, copy
the script and set `O=.../build-fpga/m6-sweep`) so the M4 binaries stay as they are.

**Runs.** Single node, `+d2d_latency=3072 +fesvr-step-size=3072`, q32 runtime conf.
- f2_iris_study_16mb_m6: every binary.
- f2_iris_study_8mb_m6: the s4/s8 binaries and the refs, as in M4.

**Output.** Per step: `PLACE`, `FWD`, `DMA`. Then `WAIT`/`PHASE` per phase, `TOTAL`, `CHK` and `RECB`.
- Parse with `tools/m4_parse.py --freq-hz 1e9 --label <image> <uartlogs>` and use `measured_cycles`
  (mean FWD over steps 1..31).
- Ignore `step_cycles` and `total_cycles`: they include printf cost on F2.
- Run K1 with `tools/golden/check.py <uartlog>`.

**Pass (correctness).**
- Every run passes K1.
- Every run with the same B has identical `RECB` lines: across capacities, across the two m6 images,
  and against the M4 runs on the `_cg` images (`results/m4/gate5-fpga/`). The new hardware must not
  change any result bit.

**What to report (performance).**
- `measured_cycles` per capacity, next to M4's numbers on the `_cg` images
  (`results/m4/gate5-fpga/points-16mb.csv`).
- The gain from SRAM, C0 / Cmax, at B=1 and B=4.
- The per-step DMA busy fraction at C=0 (`dma_util`), which shows whether decode is still
  bandwidth-bound.
- Also run the model at the new bandwidth: `tools/m4_predict.py --hbm-bytes 13.7`. This is the study's
  model-vs-RTL comparison.

**Results go to** `results/m6/sweep-f2/<image>/` (uartlogs plus `points.csv`).

## Not covered here

- Multi-chip runs on the m6 images (M5's tensor parallelism). The m6 images carry the same D2D
  ring-fix driver, so `make_m5_fpga_bins.sh` binaries should run unchanged. They are not part of
  these two tests.
- Finding the next limit at about 13.7 B/cycle. Candidates are the HBM queue, the address map and the
  L2-bypass path.
- Choosing a target HBM bandwidth for the M6 plan.
