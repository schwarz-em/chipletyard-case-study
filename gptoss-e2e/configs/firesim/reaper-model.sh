#!/bin/bash
# reaper-model.sh <sim dir> <nslots> : whole-model N=8 run (no H1WD in this build; TPHANG active); no rank-0 hold.
# Coupled multi-chip run. On the first H1WD/TPHANG/STGHANG/MARKHANG on any
# slot, or 30 min of silence on any running slot, save every slot's uartlog and kill ALL slots.
D=$1; N=$2; T=$(basename $D); K=/tmp/${T}-kill; mkdir -p $K
# Ignore stale uartlogs from an earlier run in the same sim dir: wait until every slot uartlog is newer than this reaper.
START=$(date +%s)
for s in $(seq 0 $((N-1))); do until [ -f $D/sim_slot_$s/uartlog ] && [ $(stat -c %Y $D/sim_slot_$s/uartlog) -gt $START ]; do sleep 10; done; done
echo "all $N uartlogs fresh $(date -u +%T)"
while true; do
  now=$(date +%s); running=0; trig=""
  for s in $(seq 0 $((N-1))); do
    f=$D/sim_slot_$s/uartlog
    [ -d $D/sim_slot_$s ] || continue
    [ -f $f ] || { running=1; continue; }
    grep -q "Script done" $f && continue
    running=1
    grep -qE "H1WD|TPHANG|STGHANG|MARKHANG" $f && trig="$trig slot$s:watchdog"
    [ $(( now - $(stat -c %Y $f) )) -ge 2700 ] && trig="$trig slot$s:silent45"
  done
  if [ -n "$trig" ]; then
    sleep 60   # let other ranks print their TPHANG lines
    for s in $(seq 0 $((N-1))); do cp $D/sim_slot_$s/uartlog $K/slot$s-at-kill.uartlog 2>/dev/null; done
    for p in $(pgrep -f FireSim-f2); do case "$(sudo readlink /proc/$p/cwd)" in $D/sim_slot_*) sudo kill -TERM $p;; esac; done
    echo "KILLED_ALL ($trig) $(date -u +%T)"; break
  fi
  [ $running = 0 ] && { echo "ALL_FINISHED $(date -u +%T)"; break; }
  sleep 30
done
