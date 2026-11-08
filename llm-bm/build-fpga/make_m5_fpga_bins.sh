#!/usr/bin/env bash
# M5 FPGA binaries for the firesim-aws runs (plans/M5.md gates 0 and 5). One ELF per
# chip: <name>-c<k>.riscv runs on FireSim node k-1 (chip id k). Output:
# build-fpga/m5/*.riscv plus MANIFEST.txt (commit, args). Fails on a live vfmv.f.s.
#
# Gate 0 (D2D transport):
#   d2d-n2-c{1,2}, d2d-n3-c{1,2,3}   bench/d2d_bench.c, REPS=200 ROUNDS=10000
# Smoke (tiny, N=2, 4 steps): tiny-tp2-n4-C{0,max}-c{1,2}
# Gate 5 (stories15M, N=3, 32 steps, --check vs golden, teacher-forced; KERNELS=vme,
# blob v2 shards, STAGE=mempress, built for an 8 MiB scratchpad so they run on the 8
# and 16 MiB AGFIs):
#   s8-15M-tp3-B1-n32-C{0,3M,max}-c{1,2,3}
#   s8-15M-tp3-B4-n32-C{0,max}-c{1,2,3}
# Gate 7 (stories42M, N=2, 32 steps, B=1, 16 MiB scratchpad; run last):
#   s16-42M-tp2-B1-n32-C{0,max}-c{1,2}      built only with:  make_m5_fpga_bins.sh gate7
# Runtime: +d2d_latency=83 (the real link), N=3 wiring (PLAN.md 4.3b).
# Expected per chip: PLACE, tp: rank, then (deferred, at the end) FWD/STEP/XH/COLL/DMA
# per step, PHASE/WAIT/TOTAL; chip 1 also CHK lines and RECB. Parse with
# tools/m5_parse.py c1.log,c2.log,c3.log; check.py on chip 1's log.
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"; O="$H/build-fpga/m5"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1 || true
set -u
PY="$R/.venv/bin/python -I"; NAMES=(bos short short2 long)
if [ "${1:-}" = gate7 ]; then O="$H/build-fpga/m5-gate7"; fi
mkdir -p "$O/tmp"
echo "llm-bm M5 FPGA binaries, $(date -Iseconds), study commit $(git -C "$R" rev-parse --short HEAD)$(git -C "$R" diff --quiet -- llm-bm || echo '+dirty')" > "$O/MANIFEST.txt"

if [ "${1:-}" = gate7 ]; then
  GATE7=1
else
  GATE7=
fi

# ---- gate 0
[ -z "$GATE7" ] && for n in 2 3; do
  for ((c = 1; c <= n; c++)); do
    make -s -C "$H" BUILD="$O/tmp/d2d" D2D_EXTRA="-DREPS=200 -DROUNDS=10000" "$O/tmp/d2d/bench/d2d_bench-n$n-c$c.riscv" 2>&1 | grep -v RWX || true
    cp "$O/tmp/d2d/bench/d2d_bench-n$n-c$c.riscv" "$O/d2d-n$n-c$c.riscv"
    echo "d2d-n$n-c$c.riscv  bench/d2d_bench.c NCHIP=$n CHIP_ID=$c REPS=200 ROUNDS=10000" >> "$O/MANIFEST.txt"
  done
done

one() {  # <out name> <model> <tag> <N> <steps> <prompt ids> <extra ARGS> <make args...>
  local name=$1 model=$2 tag=$3 n=$4 steps=$5 ids=$6 cargs=$7; shift 7
  local gd=()
  for i in ${ids//,/ }; do gd+=("$R/golden/${tag}-${NAMES[$i]}"); done
  $PY "$R/tools/golden/pack_check.py" --steps "$steps" "$O/tmp/$name.lbmc" "${gd[@]}" >/dev/null
  make -s -C "$H" tpblobs MODEL="$model" TP="$n" BLOBV=2 >/dev/null
  for ((c = 1; c <= n; c++)); do
    local b="$O/tmp/$name-c$c"
    make -s -C "$H" BUILD="$b" bare MODEL="$model" KERNELS=vme BLOBV=2 STAGE=mempress TP="$n" CHIP="$c" "$@" \
      ARGS="\"-n\",\"$steps\",\"-p\",\"$ids\"$cargs" CHECK="$O/tmp/$name.lbmc" 2>&1 | grep -v "RWX\|unused variable\|DBG(\|^ *|\|^ *[0-9]* |" || true
    cp "$b"/bare/llm-*.riscv "$O/$name-c$c.riscv"
  done
  echo "$name-c{1..$n}.riscv  $model TP=$n -n $steps -p $ids${cargs:+ ${cargs//\"/}} $*" >> "$O/MANIFEST.txt"
}

if [ -n "$GATE7" ]; then
  one s16-42M-tp2-B1-n32-C0 stories42M stories42M_q80 2 32 1 ',"-C","0"' SPAD_MIB=16
  one s16-42M-tp2-B1-n32-Cmax stories42M stories42M_q80 2 32 1 '' SPAD_MIB=16
else
# ---- smoke: tiny N=2
one tiny-tp2-n4-C0 tiny tiny_q80 2 4 1 ',"-C","0"' SPAD_MIB=4
one tiny-tp2-n4-Cmax tiny tiny_q80 2 4 1 '' SPAD_MIB=4

# ---- gate 5: stories15M N=3
for B in 1 4; do
  ids=1; [ $B = 4 ] && ids=0,1,2,3
  one s8-15M-tp3-B$B-n32-C0 stories15M stories15M_q80 3 32 $ids ',"-C","0"' SPAD_MIB=8
  [ $B = 1 ] && one s8-15M-tp3-B$B-n32-C3M stories15M stories15M_q80 3 32 $ids ',"-C","3145728"' SPAD_MIB=8
  one s8-15M-tp3-B$B-n32-Cmax stories15M stories15M_q80 3 32 $ids '' SPAD_MIB=8
done
fi
rm -rf "$O/tmp"
bad=0
$PY "$R/tools/check_vfmv.py" "$O"/*.riscv | tee -a "$O/MANIFEST.txt" || bad=1
for f in "$O"/*.riscv; do echo "$(basename "$f") $(sha256sum "$f" | cut -c1-12)"; done >> "$O/MANIFEST.txt"
ls "$O"
exit $bad
