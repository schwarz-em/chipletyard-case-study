#!/usr/bin/env bash
# M5 gate 1 (plans/M5.md T5.2): tensor-parallel emulation on the host. N processes
# (KERNELS=ref, native), one per rank, each with its own shard blob (v1), joined by
# a shared file (-T N -R r -M file). Teacher-forced K1 check (check.py, default
# tolerance) on rank 0, and XH identical across ranks at every step.
#   tiny:       N=1,2; prompts 0,1,2 B=1 and B=3; 64 steps
#   stories15M: N=1,3; prompt 1 B=1 and prompts 0-3 B=4; STEPS (default 64)
#   stories42M: N=1,2; prompt 1 B=1; STEPS
# Results: build/m5host/<name>.r<k>.txt, <name>.chk; one summary line per run.
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
PY="$R/.venv/bin/python -I"; G="$R/golden"; O="$H/build/m5host"; mkdir -p "$O"
STEPS=${STEPS:-64}
NAMES=(bos short short2 long)

make -s -C "$H" host >/dev/null || exit 1
make -s -C "$H" host MODEL=tiny >/dev/null || exit 1
for spec in "tiny 2" "stories15M 3" "stories42M 2"; do
  set -- $spec
  make -s -C "$H" tpblobs MODEL=$1 TP=$2 >/dev/null || { echo "tpblobs $1 failed"; exit 1; }
done

run() {  # <name> <model> <tag> <steps> <ids> <N>
  local name=$1 model=$2 tag=$3 steps=$4 ids=$5 n=$6 gd=() exe="$H/build/host/llm"
  [ "$model" = tiny ] && exe="$H/build/host-v512/llm"
  for i in ${ids//,/ }; do gd+=("$G/${tag}-${NAMES[$i]}"); done
  $PY "$R/tools/golden/pack_check.py" --steps "$steps" "$O/$name.lbmc" "${gd[@]}" >/dev/null || { echo "$name: pack failed"; return; }
  local shm="$O/$name.shm" pids=()
  : > "$shm"
  for ((r = 0; r < n; r++)); do
    local blob="$R/models/blob/$model.lbm"
    [ "$n" -gt 1 ] && blob="$R/models/blob/$model-tp$n-r$r.lbm"
    timeout 3600 "$exe" "$blob" -n "$steps" -p "$ids" -q -c "$O/$name.lbmc" -T "$n" -R "$r" -M "$shm" \
      > "$O/$name.r$r.txt" 2>&1 &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  $PY "$R/tools/golden/check.py" "$O/$name.r0.txt" > "$O/$name.chk"
  local xh=PASS
  if [ "$n" -gt 1 ]; then
    grep '^XH' "$O/$name.r0.txt" > "$O/$name.xh0"
    [ -s "$O/$name.xh0" ] || xh=NONE
    for ((r = 1; r < n; r++)); do cmp -s "$O/$name.xh0" <(grep '^XH' "$O/$name.r$r.txt") || xh=FAIL; done
  fi
  local worst; worst=$(grep -h 'worst rel err' "$O/$name.chk" | awk '{print $8}' | sort -g | tail -1)
  printf '%-16s rc=%d %-4s XH %-4s worst rel err %s\n' "$name" "$rc" "$(tail -1 "$O/$name.chk")" "$xh" "${worst:-n/a}"
  rm -f "$shm" "$O/$name.lbmc" "$O/$name.xh0"
}

LIST=()
for n in 1 2; do
  for i in 0 1 2; do LIST+=("tiny-N$n-${NAMES[$i]} tiny tiny_q80 64 $i $n"); done
  LIST+=("tiny-N$n-B3 tiny tiny_q80 64 0,1,2 $n")
done
for n in 1 3; do
  LIST+=("15M-N$n-short stories15M stories15M_q80 $STEPS 1 $n")
  LIST+=("15M-N$n-B4 stories15M stories15M_q80 $STEPS 0,1,2,3 $n")
done
for n in 1 2; do LIST+=("42M-N$n-short stories42M stories42M_q80 $STEPS 1 $n"); done

for spec in "${LIST[@]}"; do
  name=${spec%% *}
  if [ -n "$ONLY" ] && ! [[ " $ONLY " == *" $name "* ]]; then continue; fi
  run $spec &
done
wait
