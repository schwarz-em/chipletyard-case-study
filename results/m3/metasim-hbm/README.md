# HBM metasim (FireSim VCS, single node), 2026-11-07

Config: `IrisStudy4MBFireSimConfig` (chipyard study/iris-m2 2aed82f5) with
`HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig` (host platform irrelevant to the
HBM timing model; the F2 platform submodule isn't checked out on storev).
Runtime: `hbm2-FRFCFS-2000-OP-REFSB-1ch-study.conf` = the 1ch conf plus the newer FASED
registers (refsb*, bankXorHash) at their defaults (0); without them the driver aborts.
Launch: `run.sh <elf> [max-cycles]` (D2D links in loopback).

Workspace fixes needed on storev (chipyard-study-iris, not committed):
- `sims/firesim/env.sh`: hand-written (as in chipyard-chiplet).
- FireSim `sim/{cde,berkeley-hardfloat,rocket-chip,diplomacy}` submodules initialized.
- firechip `TargetConfigs.scala`: NVDLA / CVA6 / Radiance configs commented out (their
  Chipyard glue isn't in this branch, so firechip didn't compile).
- VCS codegen needs gcc <= 13: `make ... "VCS=PATH=<dir with gcc -> /usr/bin/gcc>:$$PATH vcs -full64"`
  (/nscratch/schwarzem/TOOLS.md).
Build: `cd sims/firesim && source env.sh && cd sim && make TARGET_PROJECT=firesim
TARGET_PROJECT_MAKEFRAG=<cy>/generators/firechip/chip/src/main/makefrag/firesim DESIGN=FireSim
TARGET_CONFIG=IrisStudy4MBFireSimConfig PLATFORM_CONFIG=HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig
PLATFORM=corigine_mimicturbo_gt "VCS=..." vcs`

Results (mempress, L2-bypass alias): see *.metasim.log. 16 KiB copies 7.7 B/cycle;
sustained (64 KiB dram->tcm0, 256 KiB dram->spad) 4.4 B/cycle.
