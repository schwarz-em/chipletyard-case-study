#!/usr/bin/env bash
# Regenerates the FPGA smoke/gate binaries for the firesim-aws runs (F2 Iris AGFIs).
# Output: build-fpga/{bare,bench}/*.riscv plus MANIFEST.txt (commit, args).
#   bare/llm-tiny-vme-B3-n4.riscv     tiny, KERNELS=vme, prompts 0,1,2, 4 steps, --check
#   bare/llm-15M-ref-short-n16.riscv  stories15M, KERNELS=ref, prompt 1 (short), 16 steps, --check
#   bare/llm-15M-vme-B4-n32.riscv     stories15M, KERNELS=vme, prompts 0-3, 32 steps, --check
#   bench/bypass_test.riscv, bench/kernel_rates.riscv  (study config: 1 Shuttle, Rocket = hart 1)
# Judge the llm runs with tools/golden/check.py on the uartlog.
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"; O="$H/build-fpga"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1 || true
set -u
PY="$R/.venv/bin/python -I"; NAMES=(bos short short2 long)
mkdir -p "$O/bare" "$O/bench" "$O/tmp"
one() {  # <out name> <model> <golden tag> <kernels> <steps> <prompt ids>
  local gd=() b="$O/tmp/$1"
  for i in ${6//,/ }; do gd+=("$R/golden/$3-${NAMES[$i]}"); done
  $PY "$R/tools/golden/pack_check.py" --steps "$5" "$O/tmp/$1.lbmc" "${gd[@]}" >/dev/null
  make -s -C "$H" BUILD="$b" bare MODEL="$2" KERNELS="$4" \
    ARGS="\"-n\",\"$5\",\"-p\",\"$6\",\"-q\"" CHECK="$O/tmp/$1.lbmc" 2>&1 | grep -v "RWX" || true
  cp "$b"/bare/llm-*.riscv "$O/bare/$1.riscv"
  echo "bare/$1.riscv  MODEL=$2 KERNELS=$4 -n $5 -p $6 -q, --check vs golden/$3-*" >> "$O/MANIFEST.txt"
}
echo "llm-bm FPGA binaries, $(date -Iseconds), study commit $(git -C "$R" rev-parse --short HEAD)$(git -C "$R" diff --quiet -- llm-bm || echo '+dirty')" > "$O/MANIFEST.txt"
one llm-tiny-vme-B3-n4    tiny       tiny_q80       vme 4  0,1,2
one llm-15M-ref-short-n16 stories15M stories15M_q80 ref 16 1
one llm-15M-vme-B4-n32    stories15M stories15M_q80 vme 32 0,1,2,3
make -s -C "$H" BUILD="$O/tmp/bench" build/bench/bypass_test.riscv 2>&1 | grep -v RWX || true
make -s -C "$H" BUILD="$O/tmp/bench" "$O/tmp/bench/bench/kernel_rates.riscv" 2>&1 | grep -v RWX || true
cp "$O/tmp/bench/bench/kernel_rates.riscv" "$O/bench/"; cp "$H/build/bench/bypass_test.riscv" "$O/bench/"
echo "bench/bypass_test.riscv, bench/kernel_rates.riscv (study config)" >> "$O/MANIFEST.txt"
rm -rf "$O/tmp"
