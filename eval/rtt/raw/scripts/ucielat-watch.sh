#!/bin/bash
# ucielat-watch.sh <sim dir> <out>: wall-clock timestamps of uartlog phase markers, every slot.
# Ignores stale uartlogs (must be newer than this watcher). Exits when every slot has "Script done".
D=$1; O=$2; START=$(date +%s); declare -A seen
echo "watch_start $START" > $O
while true; do
  all=1
  for s in 0 1 2 3 4 5 6 7; do
    f=$D/sim_slot_$s/uartlog
    if [ -f $f ] && [ $(stat -c %Y $f) -ge $START ]; then
      [ -z "${seen[$s.open]}" ] && { seen[$s.open]=1; echo "slot$s uartlog $(date +%s.%N)" >> $O; }
      for m in "Commencing simulation" "LAT chip" "CYC hello" "CYC end" "LAT done" "Script done"; do
        k="$s.$m"; [ -z "${seen[$k]}" ] && grep -aq "$m" $f && { seen[$k]=1; echo "slot$s $m $(date +%s.%N)" >> $O; }
      done
    fi
    [ -z "${seen[$s.Script done]}" ] && all=0
  done
  [ $all = 1 ] && { echo "watch_end $(date +%s)" >> $O; break; }
  sleep 0.5
done
