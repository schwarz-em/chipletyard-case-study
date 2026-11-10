#!/usr/bin/env bash
# Build the gate-5 ELFs from jobs.txt (STAGE=mempress, SPAD_MIB=16, data separate) and
# the Spike goldens (unstaged VME, image linked in) for every distinct (image, win, B,
# route, steps): ROUTE/RECX/RECB depend on neither capacity nor placement (gate 2).
# -DGOS_BC (2026-11-10): breadcrumbs + hart-1 watchdog (H1WD), silent unless hart 0 stalls 300M cycles.
set -eo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; H="$(cd "$D/../.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SV=/scratch/schwarzem/spike-vme/install/bin/spike
ISA=rv64gcv_zfh_zvfh_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
MEM=0x70000000:0x20000,0x80000000:0x180000000,0x580000000:0x1000000
q() { local out=""; for x in "$@"; do out+="\"$x\","; done; echo "${out%,}"; }
: > "$D/MANIFEST.txt"
grep -v '^#' "$D/jobs.txt" | while read -r job conf img w B r P caps n; do
  A=$(q -w $w -b $B -r $r -P $P -C $caps -n $n -q)
  make -s -C "$H" gptoss-bare KERNELS=vme STAGE=mempress SPAD_MIB=16 EXTRA=-DGOS_BC BUILD="$H/build/g5-$job" \
    GOS_OUT="$D/$job.riscv" ARGS="$A" 2>&1 | grep -v RWX || true
  rm -rf "$H/build/g5-$job"
  "$R/.venv/bin/python" "$R/tools/check_vfmv.py" "$D/$job.riscv" | tail -1
  echo "$job conf=$conf image=$img.img args: $A sha256=$(sha256sum "$D/$job.riscv" | cut -c1-16)" >> "$D/MANIFEST.txt"
done
for img in 20b-L13 20b-L12 20b-cls; do echo "$img.img sha256=$(sha256sum "$R/models/gos/$img.img" | cut -c1-16)" >> "$D/MANIFEST.txt"; done
# goldens
mkdir -p "$D/golden"
grep -v '^#' "$D/jobs.txt" | while read -r job conf img w B r P caps n; do
  for ww in ${w//,/ }; do for bb in ${B//,/ }; do for rr in ${r//,/ }; do echo "$img $ww $bb $rr $n"; done; done; done
done | sort -u > "$D/golden/list.txt"
gold() {
  read -r img w B r n <<< "$1"; local name="$img-w$w-B$B-r$r-n$n"
  [ -s "$D/golden/$name.txt" ] && return 0
  make -s -C "$H" gptoss-bare KERNELS=vme BUILD="$H/build/gg-$name" GOS_IMG="$R/models/gos/$img.img" \
    GOS_OUT="$H/build/gg-$name/g.riscv" ARGS="$(q -w $w -b $B -r $r -n $n -q)" > /dev/null 2>&1
  "$SV" -m$MEM --isa=$ISA "$H/build/gg-$name/g.riscv" > "$D/golden/$name.txt" 2>&1
  rm -rf "$H/build/gg-$name"
}
export -f gold q; export D H R SV ISA MEM
xargs -P 6 -d '\n' -n1 bash -c 'gold "$0"' < "$D/golden/list.txt"
echo "built $(ls "$D"/*.riscv | wc -l) ELFs, $(ls "$D"/golden/*.txt | grep -vc list) goldens"
