#!/usr/bin/env bash
# M6 gate 8, hosted part (plans/M6.md D6): N processes emulate N chips over a shared
# file (tp.c hosted backend), each with its pack_gptoss.py --tp shard of 20B layer 13.
# N=3: direct-push all-reduce (M5); N=4: ring (gptoss-ring, -DTP_RING).
# Pass: XH (hash of x) identical on every rank at every step; rank 0's x vs HF within
# the gate-1 tolerance (tools/gos_tp_check.py).
#   run_m6_tp_host.sh <N> [win] [B] [route]
set -eo pipefail
N=$1; W=${2:-1}; B=${3:-4}; RT=${4:-0}
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
BIN="$H/build/host/gptoss"; [ "$N" = 4 ] && BIN="${RINGBIN:-$H/build/host/gptoss-ring}"
O="$H/build/m6/tp/n$N-w$W-B$B-r$RT"; mkdir -p "$O"; : > "$O/shm"
for r in $(seq 0 $((N-1))); do
  stdbuf -oL "$BIN" "$R/models/gos/20b-L13-tp$N-r$r.gos" -T $N -R $r -M "$O/shm" -w $W -b $B -r $RT -q \
    $([ $r = 0 ] && echo "-O $O/x.f32") > "$O/rank$r.txt" 2>&1 &
done
wait
for r in $(seq 0 $((N-1))); do grep "^XH" "$O/rank$r.txt" > "$O/xh$r"; done
ok=1; for r in $(seq 1 $((N-1))); do cmp -s "$O/xh0" "$O/xh$r" || ok=0; done
echo "TP N=$N win=$W B=$B route=$RT: XH $( [ $ok = 1 ] && echo identical || echo DIFFER ) on $N ranks, $(wc -l < "$O/xh0") steps"
