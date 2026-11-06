#!/usr/bin/env bash
# Build recording copies of upstream llama2.c (runq.c int8, run.c fp32) for
# RISC-V and record golden outputs on Spike + pk.
#
# Usage: tools/golden/run_golden.sh [steps]      (default steps=256)
# Output: golden/<model>-<prompt>/{stdout.txt,golden_logits.bin,rec.txt,cmd.txt}
#
# Notes:
# - Build flags must match llm-bm's target build: rv64gc, -O2, -ffp-contract=off.
# - pk passes open() flags to the host unchanged, but newlib's O_CREAT (0x200)
#   is not Linux's (0x40), so pk can't create files. Each run pre-creates an
#   empty golden_logits.bin; newlib's O_TRUNC (0x400) lands on Linux O_APPEND,
#   which is harmless on an empty file.
set -eo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STEPS=${1:-256}
# conda activation references unset variables, so enable -u only after it.
source /scratch/schwarzem/chipyard-study-1/env.sh >/dev/null 2>&1
set -u

UP=$ROOT/third_party/llama2.c
B=$ROOT/build/golden
mkdir -p "$B"
CFLAGS="-O2 -march=rv64gc -mabi=lp64d -ffp-contract=off -DGOLDEN_REC -include $ROOT/tools/golden/newlib_shim.h"
for v in runq run; do
  python3 -I "$ROOT/tools/golden/make_rec.py" "$UP/$v.c" "$B/${v}_rec.c"
  riscv64-unknown-elf-gcc $CFLAGS "$B/${v}_rec.c" -lm -o "$B/${v}_rec.riscv"
done

TOK=$UP/tokenizer.bin
declare -A PROMPTS=(
  # "bos" alone already yields "Once upon a time..." under greedy decoding, so the
  # short prompts deliberately start elsewhere (a forced "Once upon a time"
  # prompt reproduces the bos run exactly).
  [bos]=""
  [short]="Tom had a big red ball"
  [short2]="The old cat sat by the window and"
  [long]="Once upon a time, in a small village at the edge of a big forest, there lived a little girl named Lily. Lily loved to explore. Every morning she put on her red boots, packed a snack in her bag, and walked to the old oak tree by the river. One day, she found a tiny door at the bottom of the tree. She knocked on the door, and"
)

run_one() {  # <binary> <model file> <tag> <prompt key> [tokenizer]
  local bin=$1 model=$2 tag=$3 pk=$4 tok=${5:-$TOK}
  local out=$ROOT/golden/$tag-$pk
  mkdir -p "$out"
  : > "$out/golden_logits.bin"
  local cmd=(spike pk "$bin" "$model" -z "$tok" -t 0 -n "$STEPS" -i "${PROMPTS[$pk]}")
  printf '%q ' "${cmd[@]}" > "$out/cmd.txt"; echo >> "$out/cmd.txt"
  ( cd "$out" && "${cmd[@]}" > stdout.txt 2> stderr.txt )
  grep '^REC ' "$out/stdout.txt" > "$out/rec.txt"
  echo "$tag-$pk: $(wc -l < "$out/rec.txt") steps, $(tail -1 "$out/stderr.txt")"
}

# stories42M uses group size 32: upstream's default 64 does not divide its
# hidden_dim (1376), which makes runq.c silently wrong (see tools/export_q8.py).
pids=()
for pk in ${GOLDEN_PROMPTS:-bos short short2 long}; do
  for m in ${GOLDEN_MODELS:-q15 q42 f15}; do
    case $m in
      q15) run_one "$B/runq_rec.riscv" "$ROOT/models/q8/stories15M_q80.bin"      stories15M_q80  "$pk" & pids+=($!) ;;
      q42) run_one "$B/runq_rec.riscv" "$ROOT/models/q8/stories42M_q80_gs32.bin" stories42M_q80  "$pk" & pids+=($!) ;;
      f15) run_one "$B/run_rec.riscv"  "$ROOT/models/stories15M.bin"             stories15M_fp32 "$pk" & pids+=($!) ;;
      # tools/make_tiny_model.py (random weights, vocab 512, its own tokenizer,
      # seq_len 64: runq.c caps steps at 64; skip "long", which is longer than the context):
      #   GOLDEN_MODELS=qtiny GOLDEN_PROMPTS="bos short short2" tools/golden/run_golden.sh
      qtiny) run_one "$B/runq_rec.riscv" "$ROOT/models/q8/tiny_q80.bin"          tiny_q80        "$pk" "$ROOT/models/tiny_tokenizer.bin" & pids+=($!) ;;
    esac
  done
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
