#!/usr/bin/env bash
# M6 E0 metasim: single node, IrisStudy4MBMP128FireSimConfig (mempress 128 outstanding)
# with a FASED limit of 128 (variant A: 1 HBM channel; B: quad-channel model).
#   run.sh <A|B> <elf> <conf> [max-cycles]  -> <A|B>-<elf>.metasim.log here
set -e
CY=/scratch/schwarzem/chipyard-study-iris
G=$CY/sims/firesim/sim/generated-src/corigine_mimicturbo_gt
case $1 in
  A) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBMP128FireSimConfig-WithFuncModelLimits128_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  C) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBFireSimConfig-WithHBMQuadChannel_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  D) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBFireSimConfig-WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  E) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBMP128FireSimConfig-WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  F) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBFireSimConfig-WithHBMQueue32_WithHBMQuadChannel_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  G) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBMP128FireSimConfig-WithFuncModelLimits128_WithHBMQueue32_WithHBMQuadChannel_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  H) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBWideMemFireSimConfig-WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  I) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBWideMemMP128FireSimConfig-WithFuncModelLimits128_WithHBMQueue32_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
  B) GEN=$G/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBMP128FireSimConfig-WithFuncModelLimits128_WithHBMQuadChannel_HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig;;
esac
ELF=$(readlink -f "$2"); CONF=$(readlink -f "$3"); MAXC=${4:-200000000}
OUT=$(dirname "$(readlink -f "$0")"); NAME=$1-$(basename "$ELF" .riscv)
RUN=$OUT/run-$NAME; mkdir -p "$RUN"; cd "$RUN"
source $CY/sims/firesim/env.sh >/dev/null 2>&1
"$GEN/FireSim" +permissive \
  +macaddr0=00:12:6D:00:00:02 +blkdev0=none +niclog0=niclog0 +blkdev-log0=blkdev-log0 \
  +trace-select=0 +autocounter-readrate=0 +print-start=0 +print-end=-1 \
  +linklatency0=6405 +netbw0=200 +shmemportname0=default \
  +fesvr-step-size=128 +max-cycles=$MAXC \
  +d2d_fifodir=$RUN +d2d_peer_0_0=loopback +d2d_peer_0_1=loopback +d2d_latency=83 \
  $(grep -v '^\s*$' "$CONF" | tr '\n' ' ') \
  +permissive-off +prog0="$ELF" < /dev/null > "$OUT/$NAME.metasim.log" \
  2> >(grep -v "^C[0-9]:" > "$RUN/metasim_stderr.out")
