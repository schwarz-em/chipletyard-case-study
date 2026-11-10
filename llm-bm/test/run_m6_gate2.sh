#!/usr/bin/env bash
# M6 gate 2 (plans/M6.md): the target code paths (KERNELS=vme, split staging, the
# dynamic expert queue) on Spike with VME, real 20B layer images.
# For every (layer, routing, B, window, only) group, staged runs (STAGE=memcpy,
# hart 1 copies; Spike -p2) at several capacities must print the same ROUTE and
# RECX lines as the unstaged VME build. Agreement with the host reference within
# tolerance is gate 1; Spike vs FireSim bit-exactness is gates 3-4.
# Results: build/m6/gate2/<name>.txt and summary.txt.
#   LAYERS="13 12" STEPS=3 CAPS="0 700000 16777216" JOBS=6
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SV=${SPIKE:-/scratch/schwarzem/spike-vme/install/bin/spike}
ISA=rv64gcv_zfh_zvfh_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
MEM=0x70000000:0x20000,0x80000000:0x180000000,0x580000000:0x1000000
O="$H/build/m6/gate2"; mkdir -p "$O"
LAYERS=${LAYERS:-"13 12"}; STEPS=${STEPS:-3}; CAPS=${CAPS:-"0 700000 16777216"}; JOBS=${JOBS:-6}

run() {  # <name> <layer> <stage|-> <cap|-> <route> <B> <win> <only>
  local name=$1 L=$2 st=$3 cap=$4 r=$5 B=$6 w=$7 o=$8
  local args="\"-w\",\"$w\",\"-b\",\"$B\",\"-n\",\"$STEPS\",\"-r\",\"$r\",\"-o\",\"$o\",\"-q\""
  [ "$cap" != - ] && args="$args,\"-C\",\"$cap\""
  local elf="$O/$name.riscv" p=1 sa=()
  [ "$st" != - ] && { sa=(STAGE=$st SPAD_MIB=16); p=2; }
  make -s -C "$H" gptoss-bare KERNELS=vme "${sa[@]}" BUILD="$O/b-$name" GOS_IMG="$R/models/gos/20b-L$L.img" \
    GOS_OUT="$elf" ARGS="$args" > "$O/$name.build.log" 2>&1 || { echo "$name: build failed"; return 1; }
  timeout 7200 "$SV" -p$p -m$MEM --isa=$ISA "$elf" > "$O/$name.txt" 2>&1
  rm -rf "$elf" "$O/b-$name"
}
export -f run; export O H R SV ISA MEM STEPS

jobs_list=()
for L in $LAYERS; do
  for r in 0 1 2; do for B in 1 4; do for w in 0 1; do
    [ "$L" = 12 ] && [ "$w" = 0 ] && continue          # sliding layer: one window
    g="L$L-r$r-B$B-w$w-o0"
    jobs_list+=("$g-ref $L - - $r $B $w 0")
    for c in $CAPS; do jobs_list+=("$g-C$c $L memcpy $c $r $B $w 0"); done
  done; done; done
  for o in 1 2; do
    g="L$L-r0-B1-w1-o$o"
    jobs_list+=("$g-ref $L - - 0 1 1 $o" "$g-C700000 $L memcpy 700000 0 1 1 $o")
  done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P "$JOBS" -L1 bash -c 'run $0 "$@"'

: > "$O/summary.txt"
fail=0
for ref in "$O"/*-ref.txt; do
  g=$(basename "$ref" -ref.txt)
  want=$(grep -E "^(ROUTE|RECX)" "$ref")
  n=$(grep -c "^RECX" "$ref")
  [ "$n" -gt 0 ] || { echo "$g ref: no RECX" | tee -a "$O/summary.txt"; fail=1; continue; }
  for f in "$O/$g"-C*.txt; do
    c=${f##*-C}; c=${c%.txt}
    got=$(grep -E "^(ROUTE|RECX)" "$f")
    dma=$(grep "^DMA" "$f" | tail -1)
    if [ "$got" == "$want" ]; then s=IDENTICAL; else s=DIFF; fail=1; fi
    echo "$g C=$c $s recx=$n ${dma}" | tee -a "$O/summary.txt"
  done
done
echo "GATE2 $([ $fail = 0 ] && echo PASS || echo FAIL)" | tee -a "$O/summary.txt"
