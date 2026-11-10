#!/usr/bin/env bash
# M6 gate 2 (plans/M6.md): the target code paths (KERNELS=vme, split staging, the
# dynamic expert queue, sweep-mode restarts) on Spike with VME, real 20B layer images.
# Per layer, one unstaged VME run and one staged run (STAGE=memcpy, hart 1 copies;
# Spike -p2) sweep routing {model, fixed, uniform} x B {1, 4} x windows; the staged
# run also sweeps capacities CAPS. Every staged point must print the same ROUTE and
# RECX lines as the unstaged point with the same (window, B, route). Also the
# -o 1 (attention only) and -o 2 (router + one expert) paths, staged vs unstaged.
# Agreement with the host reference within tolerance is gate 1; Spike vs FireSim
# bit-exactness is gates 3-4. Results: build/m6/gate2/{<name>.txt,summary.txt}.
#   LAYERS="13 12" STEPS=3 CAPS="0,700000,16777216"
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SV=${SPIKE:-/scratch/schwarzem/spike-vme/install/bin/spike}
ISA=rv64gcv_zfh_zvfh_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
MEM=0x70000000:0x20000,0x80000000:0x180000000,0x580000000:0x1000000
O="$H/build/m6/gate2"; rm -rf "$O"; mkdir -p "$O"
LAYERS=${LAYERS:-"13 12"}; STEPS=${STEPS:-3}; CAPS=${CAPS:-"0,700000,16777216"}

run() {  # <name> <layer> <stage|-> <args>
  local name=$1 L=$2 st=$3 args=$4
  local elf="$O/$name.riscv" p=1 sa=()
  [ "$st" != - ] && { sa=(STAGE=$st SPAD_MIB=16); p=2; }
  make -s -C "$H" gptoss-bare KERNELS=vme "${sa[@]}" BUILD="$O/b-$name" GOS_IMG="$R/models/gos/20b-L$L.img" \
    GOS_OUT="$elf" ARGS="$args" > "$O/$name.build.log" 2>&1 || { echo "$name: build failed"; return 1; }
  timeout 14400 "$SV" -p$p -m$MEM --isa=$ISA "$elf" > "$O/$name.txt" 2>&1
  rm -rf "$elf" "$O/b-$name"
}
export -f run; export O H R SV ISA MEM

q() { local IFS=,; local out=""; for x in "$@"; do out+="\"$x\","; done; echo "${out%,}"; }
list=()
for L in $LAYERS; do
  w="0,1"; [ "$L" = 12 ] && w="1"
  base="$(q -w $w -b 1,4 -r 0,1,2 -n $STEPS -q)"
  list+=("L$L-ref|$L|-|$base" "L$L-stg|$L|memcpy|$base,$(q -C $CAPS)")
  for o in 1 2; do
    b1="$(q -w 1 -b 1 -r 0 -o $o -n $STEPS -q)"
    list+=("L$L-o$o-ref|$L|-|$b1" "L$L-o$o-stg|$L|memcpy|$b1,$(q -C 700000)")
  done
done
printf '%s\n' "${list[@]}" | xargs -P 8 -d '\n' -I{} bash -c 'IFS="|" read -r n l s a <<< "{}"; run "$n" "$l" "$s" "$a"'

# compare: key each ROUTE/RECX line by its point's (win, B, route)
keyed() { awk '/^POINT/ { split($4,w,"="); split($6,b,"="); split($7,r,"="); k=w[2]" "b[2]" "r[2]; c=$3 }
               /^(ROUTE|RECX)/ { print c, k, $0 }' "$1"; }
: > "$O/summary.txt"; fail=0
for ref in "$O"/*-ref.txt; do
  g=$(basename "$ref" -ref.txt); stg="$O/$g-stg.txt"
  keyed "$ref" | cut -d' ' -f2- | sort > "$O/$g.ref.k"
  [ -s "$O/$g.ref.k" ] || { echo "$g: no reference output" | tee -a "$O/summary.txt"; fail=1; continue; }
  for c in $(grep -o "^POINT [0-9]* C=[0-9]*" "$stg" | awk '{print $3}' | sort -u); do
    keyed "$stg" | awk -v c="$c" '$1 == c' | cut -d' ' -f2- | sort > "$O/$g.$c.k"
    pts=$(grep -c "^POINT.* $c " "$stg")
    if cmp -s "$O/$g.ref.k" "$O/$g.$c.k"; then s=IDENTICAL; else s=DIFF; fail=1; fi
    echo "$g $c points=$pts lines=$(wc -l < "$O/$g.$c.k") $s" | tee -a "$O/summary.txt"
  done
done
echo "GATE2 $([ $fail = 0 ] && echo PASS || echo FAIL)" | tee -a "$O/summary.txt"
