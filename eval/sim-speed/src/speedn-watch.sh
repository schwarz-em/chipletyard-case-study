#!/bin/bash
# speedn-watch.sh <sim dir> <nslots> <out>: wall-clock stamps (20 ms poll) of uartlog markers on every slot.
D=$1; N=$2; O=$3; START=$(date +%s); declare -A seen
echo "watch_start $START" > $O
while true; do
  done_all=1
  for s in $(seq 0 $((N-1))); do f=$D/sim_slot_$s/uartlog
    if [ -f $f ] && [ $(stat -c %Y $f) -ge $START ]; then
      [ -z "${seen[$s.open]}" ] && { seen[$s.open]=1; echo "slot$s uartlog $(date +%s.%N)" >> $O; }
      for m in "Commencing simulation" "CYC hello" "CYC mid" "CYC end" "Script done"; do
        [ -z "${seen[$s.$m]}" ] && grep -aq "$m" $f && { seen[$s.$m]=1; echo "slot$s $m $(date +%s.%N)" >> $O; }
      done
    fi
    [ -z "${seen[$s.Script done]}" ] && done_all=0
  done
  [ $done_all = 1 ] && { echo "watch_end $(date +%s)" >> $O; break; }
  [ $(( $(date +%s) - START )) -gt 7200 ] && { echo "watch_timeout" >> $O; break; }
  sleep 0.02
done
