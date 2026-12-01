#!/bin/bash
# speed1-watch.sh <sim dir> <out>: wall-clock stamps (0.02 s poll) of uartlog markers for slot 0.
D=$1; O=$2; START=$(date +%s); declare -A seen; f=$D/sim_slot_0/uartlog
echo "watch_start $START" > $O
while true; do
  if [ -f $f ] && [ $(stat -c %Y $f) -ge $START ]; then
    [ -z "${seen[open]}" ] && { seen[open]=1; echo "slot0 uartlog $(date +%s.%N)" >> $O; }
    for m in "Commencing simulation" "CYC hello" "CYC mid" "CYC end" "Script done"; do
      [ -z "${seen[$m]}" ] && grep -aq "$m" $f && { seen[$m]=1; echo "slot0 $m $(date +%s.%N)" >> $O; }
    done
  fi
  [ -n "${seen[Script done]}" ] && { echo "watch_end $(date +%s)" >> $O; break; }
  [ $(( $(date +%s) - START )) -gt 7200 ] && { echo "watch_timeout" >> $O; break; }
  sleep 0.02
done
