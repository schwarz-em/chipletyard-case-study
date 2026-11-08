#!/usr/bin/env bash
# N-node VCS metasim of IrisStudy4MBFireSimConfig + FASED HBM, D2D links joined
# through named FIFOs (plans/M5.md T5). One ELF per node (chip id = node + 1).
#   run2.sh <name> <max-cycles> <elf-node0> <elf-node1> [<elf-node2>]
#   -> <name>-c<id>.metasim.log in this dir
set -e
CY=/scratch/schwarzem/chipyard-study-iris
GEN=$CY/sims/firesim/sim/generated-src/corigine_mimicturbo_gt/corigine_mimicturbo_gt-firesim-FireSim-IrisStudy4MBFireSimConfig-HBM2FRFCFS16GBDualPC_BaseCorigineMimicTurboGTConfig
CONF=/scratch/schwarzem/sram-vs-bw-study/llm-bm/build/metasim/hbm2-FRFCFS-2000-OP-REFSB-1ch-study.conf
NAME=$1; MAXC=$2; shift 2; N=$#
OUT=$(dirname "$(readlink -f "$0")"); RUN=$OUT/run-$NAME
rm -rf "$RUN"; mkdir -p "$RUN"
case $N in
  2) PEERS=("+d2d_peer_0_0=1:0 +d2d_peer_0_1=loopback" "+d2d_peer_1_0=0:0 +d2d_peer_1_1=loopback");;
  3) PEERS=("+d2d_peer_0_0=2:1 +d2d_peer_0_1=1:0" "+d2d_peer_1_0=0:1 +d2d_peer_1_1=2:0" "+d2d_peer_2_0=1:1 +d2d_peer_2_1=0:0");;
  *) echo "N must be 2 or 3"; exit 1;;
esac
source $CY/sims/firesim/env.sh >/dev/null 2>&1
pids=()
for ((i = 0; i < N; i++)); do
  ELF=$(readlink -f "$1"); shift
  mkdir -p "$RUN/n$i"
  ( cd "$RUN/n$i"
    "$GEN/FireSim" +permissive \
      +macaddr0=00:12:6D:00:00:0$((i + 2)) +blkdev0=none +niclog0=niclog0 +blkdev-log0=blkdev-log0 \
      +trace-select=0 +autocounter-readrate=0 +print-start=0 +print-end=-1 \
      +linklatency0=6405 +netbw0=200 +shmemportname0=m5$$n$i \
      +fesvr-step-size=83 +max-cycles=$MAXC \
      +d2d_fifodir=$RUN ${PEERS[$i]} +d2d_latency=83 \
      $(grep -v '^\s*$' "$CONF" | tr '\n' ' ') \
      +permissive-off +prog0="$ELF" < /dev/null > "$OUT/$NAME-c$((i + 1)).metasim.log" \
      2> >(grep -v "^C[0-9]:" > "$RUN/n$i/metasim_stderr.out") ) &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
exit $rc
