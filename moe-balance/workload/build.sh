#!/usr/bin/env bash
# Rebuild the moe_bal ELFs that ran in the three F2 sweeps and check them against SHA256SUMS.
#   L83  : B 2/4/8 (B_MASK=7), plans/v4/plans-L83.h   -> moe_bal-L83-c<k>.riscv   (FireSim workload lba4-L83)
#   L160 : B 2/4   (B_MASK=3), plans/v4/plans-L160.h  -> moe_bal-L160m-c<k>.riscv (FireSim workload lba4-L160)
#   L300 : B 2/4   (B_MASK=3), plans/v5/plans-L300.h  -> moe_bal-L300m-c<k>.riscv (FireSim workload lba5-L300)
# All: 4 decode steps, all 9 plans (PLAN_MASK=0x1FF), 8 chips, MAP=n8. Needs riscv64-unknown-elf-gcc 16
# (env/TOOLCHAIN.md) on PATH. Usage: workload/build.sh [outdir]   (default: workload/out)
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SW="$H/../sw/llm-bm"
O="${1:-$H/workload/out}"; mkdir -p "$O"; O="$(cd "$O" && pwd)"
build() {  # tag plandir header bmask
  for c in 1 2 3 4 5 6 7 8; do
    make -s -C "$SW" MAP=n8 BUILD="$O/tmp-$1" MBAL_TAG=-$1 MBAL_N=8 MBAL_PLANS="$3" MBAL_PLANDIR="$H/plans/$2" \
      MBAL_EXTRA="-DSTEPS=4 -DB_MASK=$4 -DPLAN_MASK=0x1FF" "$O/tmp-$1/bench/moe_bal-$1-c$c.riscv" 2>&1 | grep -v 'RWX' || true
    cp "$O/tmp-$1/bench/moe_bal-$1-c$c.riscv" "$O/"
  done
  rm -rf "$O/tmp-$1"
}
build L83   v4 plans-L83.h  7
build L160m v4 plans-L160.h 3
build L300m v5 plans-L300.h 3
cd "$O" && sha256sum -c "$H/workload/SHA256SUMS"
