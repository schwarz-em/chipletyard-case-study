#!/usr/bin/env bash
# M7 W1/W3 hosted whole-model check: N processes emulate N chips over a shared file
# (tp.c hosted backend), each on its container models/gos/<prefix>-r<r>.gosm
# (tools/pack_gptoss_model.py). Pass: XH identical on every rank at every step; TOK
# lines (our argmax vs HF's) and MATCH from rank 0; rank 0's final-normed hidden
# states vs HF's cls_x (tools/gos_model_check.py).
#   run_m7_model_host.sh <N> <prefix> <outdir> [gptoss_model args...]
# e.g. run_m7_model_host.sh 8 20b-tp8 build-n8/m7/tf-b1 -b 1 -n 4 -f 1
set -eo pipefail
N=$1; PFX=$2; O=$3; shift 3
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
BIN="${BIN:-$H/build-n8/host/gptoss_model-ring}"
mkdir -p "$O"; : > "$O/shm"
for r in $(seq 0 $((N-1))); do
  stdbuf -oL "$BIN" "$R/models/gos/$PFX-r$r.gosm" -T $N -R $r -M "$O/shm" "$@" \
    $([ $r = 0 ] && echo "-O $O/xn.f32") > "$O/rank$r.txt" 2>&1 &
done
wait
for r in $(seq 0 $((N-1))); do grep "^XH" "$O/rank$r.txt" > "$O/xh$r" || true; done
ok=1; for r in $(seq 1 $((N-1))); do cmp -s "$O/xh0" "$O/xh$r" || ok=0; done
echo "model N=$N $PFX: XH $( [ $ok = 1 ] && echo identical || echo DIFFER ) on $N ranks, $(wc -l < "$O/xh0") steps; $(grep '^MATCH' "$O/rank0.txt")"
grep "^TOK" "$O/rank0.txt" || true
