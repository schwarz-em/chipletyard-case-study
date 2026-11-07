#!/usr/bin/env bash
# Single-node VCS metasim of IrisStudy4MBFireSimConfig + FASED HBM (HBM2FRFCFS16GBDualPC,
# 1 channel, hbm2-FRFCFS-2000-OP-REFSB-1ch.conf). D2D links in loopback (unused).
#   run.sh <elf> [max-cycles]   -> <elf basename>.metasim.log in this dir
set -e
CY=/scratch/schwarzem/chipyard-study-iris
GEN=$CY/sims/firesim/sim/generated-src/corigine_mimicturbo_gt/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBFireSimConfig-HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig
CONF=$(dirname "$(readlink -f "$0")")/hbm2-FRFCFS-2000-OP-REFSB-1ch-study.conf   # 1ch conf + newer FASED registers at their defaults (0)
ELF=$(readlink -f "$1"); MAXC=${2:-200000000}
OUT=$(dirname "$(readlink -f "$0")"); NAME=$(basename "$ELF" .riscv)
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
  2> >(grep -v "^C[0-9]:" > "$RUN/metasim_stderr.out")   # drop the per-instruction commit trace
