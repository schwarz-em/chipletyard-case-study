#!/usr/bin/env bash
# M4 gate 5 binaries for the firesim-aws runs (F2 Iris AGFIs: 4, 8, 16 MiB scratchpad).
# Output: build-fpga/m4/*.riscv plus build-fpga/m4/MANIFEST.txt (commit, args),
# and kernel_rates.riscv. Fails if any binary has a live vfmv.f.s.
#
# All staged binaries: KERNELS=vme, blob v2, STAGE=mempress (hart 1 = Rocket copy
# engine), stories15M, --check vs golden (K1, teacher-forced), RECB lines on.
#   ref-15M-B1-n32.riscv            unstaged M3 path (v1 blob): the bit-identity reference
#   ref-15M-B4-n32.riscv            same, B=4
#   s<S>-15M-B1-n32-C<c>.riscv      built for an S MiB scratchpad (SPAD_MIB=S), -C c
#   s<S>-15M-B4-n32-C<c>.riscv      B=4
# where c = 0 (all spilled; built once, s4), max (default -C: the whole
# scratchpad), and on the 16 MiB build a B=1 sweep at 2/4/8/12 MiB. A binary built for S MiB runs on any
# bitstream with >= S MiB (it never touches more), so s4-* run everywhere.
# Expected per run: PLACE line, FWD/DMA per step, WAIT per phase, TOTAL; all runs
# of one B must have identical RECB lines (tools: m4_parse.py, golden/check.py).
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"; O="${OUT:-$H/build-fpga/m4}"   # OUT=<dir> to build elsewhere (M6 reuses this script)
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1 || true
set -u
PY="$R/.venv/bin/python -I"; NAMES=(bos short short2 long); STEPS=32
mkdir -p "$O/tmp"
one() {  # <out name> <prompt ids> <extra ARGS> <make args...>
  local name=$1 ids=$2 cargs=$3; shift 3
  local gd=() b="$O/tmp/$name"
  for i in ${ids//,/ }; do gd+=("$R/golden/stories15M_q80-${NAMES[$i]}"); done
  $PY "$R/tools/golden/pack_check.py" --steps $STEPS "$O/tmp/$name.lbmc" "${gd[@]}" >/dev/null
  make -s -C "$H" BUILD="$b" bare MODEL=stories15M KERNELS=vme "$@" \
    ARGS="\"-n\",\"$STEPS\",\"-p\",\"$ids\"$cargs" CHECK="$O/tmp/$name.lbmc" 2>&1 | grep -v "RWX" || true
  cp "$b"/bare/llm-*.riscv "$O/$name.riscv"
  echo "$name.riscv  stories15M -n $STEPS -p $ids${cargs:+ ${cargs//\"/}} $*" >> "$O/MANIFEST.txt"
}
echo "llm-bm M4 FPGA binaries, $(date -Iseconds), study commit $(git -C "$R" rev-parse --short HEAD)$(git -C "$R" diff --quiet -- llm-bm || echo '+dirty')" > "$O/MANIFEST.txt"
MiB=1048576
for B in 1 4; do
  ids=1; [ $B = 4 ] && ids=0,1,2,3
  one ref-15M-B$B-n32 $ids ""
  one s4-15M-B$B-n32-C0 $ids ',"-C","0"' BLOBV=2 STAGE=mempress SPAD_MIB=4
  for S in 4 8 16; do
    one s$S-15M-B$B-n32-Cmax $ids '' BLOBV=2 STAGE=mempress SPAD_MIB=$S
  done
done
for c in 2 4 8 12; do
  one s16-15M-B1-n32-C${c}M 1 ",\"-C\",\"$((c * MiB))\"" BLOBV=2 STAGE=mempress SPAD_MIB=16
done
# kernel_rates (study config), rebuilt with the vfmv.f.s workaround (study-2's request)
make -s -C "$H" BUILD="$O/tmp/bench" "$O/tmp/bench/bench/kernel_rates.riscv" 2>&1 | grep -v "RWX" || true
cp "$O/tmp/bench/bench/kernel_rates.riscv" "$O/kernel_rates.riscv"
echo "kernel_rates.riscv  bench/kernel_rates.c (study config: 1 Shuttle, Rocket = hart 1)" >> "$O/MANIFEST.txt"
rm -rf "$O/tmp"
# vfmv.f.s hangs hart 0 on the IrisStudy FireSim build (results/m4/gate4-metasim):
# no live use allowed (tools/check_vfmv.py).
bad=0
$PY "$R/tools/check_vfmv.py" "$O"/*.riscv | tee -a "$O/MANIFEST.txt" || bad=1
ls "$O"
exit $bad
