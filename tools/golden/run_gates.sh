#!/usr/bin/env bash
# M0 gates on Spike + pk: llm-bm vs upstream goldens, bit-exact.
#   G1: B=1, each prompt, each model
#   G2: B=4 (prompts 0..3 in one batch), each model
# Usage: tools/golden/run_gates.sh [models...]   (default: stories15M stories42M)
# Results: build/gates/<gate>-<model>-<prompt>.{txt,cmp}; summary on stdout.
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source /scratch/schwarzem/chipyard-study-1/env.sh >/dev/null 2>&1
set -u
make -s -C "$ROOT/llm-bm" pk
BIN=$ROOT/llm-bm/build/pk/llm.riscv
OUT=$ROOT/build/gates
mkdir -p "$OUT"
PROMPTS=(bos short short2 long)   # ids 0..3, order of tools/prompts.tsv

gate() {  # <name> <model> <prompt ids, comma-separated>
  local name=$1 model=$2 ids=$3
  local txt=$OUT/$name.txt
  spike pk "$BIN" "$ROOT/models/blob/$model.lbm" -n 256 -p "$ids" > "$txt" 2>&1 || { echo "$name: RUN FAILED"; return 1; }
  local gds=()
  for i in ${ids//,/ }; do gds+=("$ROOT/golden/${model}_q80-${PROMPTS[$i]}"); done
  python3 -I "$ROOT/tools/golden/compare.py" "$txt" "${gds[@]}" > "$OUT/$name.cmp" 2>&1 \
    && echo "$name: PASS" || echo "$name: FAIL (see $OUT/$name.cmp)"
}

pids=()
for model in ${@:-stories15M stories42M}; do
  for i in 0 1 2 3; do gate "G1-$model-${PROMPTS[$i]}" "$model" "$i" & pids+=($!); done
  gate "G2-$model-B4" "$model" "0,1,2,3" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cat "$OUT"/*.cmp
