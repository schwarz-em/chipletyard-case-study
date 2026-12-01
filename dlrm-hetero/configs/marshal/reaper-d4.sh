#!/bin/bash
# reaper-d4.sh <sim dir> <kill dir> <silence secs> [resume]: DLRM D4 reaper (2 slots: 0 = BOOM, 1 = Iris).
# Kill both slots (saving uartlogs + heartbeat.csv) on:
#   - <silence> s with no new non-HB line on the BOOM uartlog (slot 0); Iris prints nothing until EXIT
#   - "Simulator deadlock", kernel panic/Oops, "VALID token", or a real [D2D ... fail line (not "peer closed")
# Stamps: "STAMP <epoch> <utc> slot<n> <line>" for each new matching line; "LINK <epoch> <utc> slot<n> tx_valid .. rx_valid .."
# from the latest link-0 HB line, logged when it changes (at most every 5 min).
D=$1; K=$2; SIL=$3; MODE=${4:-fresh}; mkdir -p $K; START=$(date +%s)
PAT='latency switch at|SUMMARY|DLRM|^FW|FW |DONE|EXIT|^CYC|CYC |PING|BATCH|CMDLINE|IOMEM|\[loadmem\]|tsi-loadmem|Linux version|first valid|ERROR|rc [0-9]'
if [ "$MODE" = resume ]; then
  echo "RESUMED $(date +%s) $(date -u +%T) (d4: silence = $SIL s without a non-HB BOOM line)"
  for s in 0 1; do n=$(tr -d '\000' < $D/sim_slot_$s/uartlog | grep -aEc "$PAT"); eval "seen$s=$n"; done
else
  for s in 0 1; do until [ -f $D/sim_slot_$s/uartlog ] && [ $(stat -c %Y $D/sim_slot_$s/uartlog) -gt $START ]; do sleep 1; done; done
  echo "SIMSTART $(date +%s) $(date -u +%T) (d4: silence = $SIL s without a non-HB BOOM line)"
  seen0=0; seen1=0
fi
for s in 0 1; do echo "driver slot$s loadmem-arg: $(grep -ao 'loadmem-bin=[^ ]*' $D/sim_slot_$s/sim-run.sh 2>/dev/null | head -1)"; done
nh0=$(grep -avc '\] HB ' $D/sim_slot_0/uartlog); lastprog=$(date +%s); lastlink=0; link0=""; link1=""
kill_all() { for s in 0 1; do cp $D/sim_slot_$s/uartlog $K/slot$s-at-kill.uartlog; cp $D/sim_slot_$s/heartbeat.csv $K/slot$s-heartbeat.csv 2>/dev/null; done
  for p in $(pgrep -f FireSim-f2); do case "$(sudo readlink /proc/$p/cwd)" in $D/sim_slot_*) sudo kill -TERM $p;; esac; done
  echo "KILLED_ALL ($1) $(date +%s) $(date -u +%T)"; }
while true; do
  fin=0
  for s in 0 1; do f=$D/sim_slot_$s/uartlog
    grep -aq "Script done" $f && fin=$((fin+1))
    lines=$(tr -d '\000' < $f | grep -aE "$PAT")
    n=$(printf '%s\n' "$lines" | grep -c .)
    eval "prev=\$seen$s"
    if [ "$n" -gt "$prev" ]; then
      now=$(date +%s); utc=$(date -u +%T)
      printf '%s\n' "$lines" | sed -n "$((prev+1)),${n}p" | cut -c1-220 | while IFS= read -r l; do echo "STAMP $now $utc slot$s $l"; done
      eval "seen$s=$n"
    fi
  done
  c=$(grep -avc '\] HB ' $D/sim_slot_0/uartlog); [ "$c" -gt "$nh0" ] && { lastprog=$(date +%s); nh0=$c; }
  if [ $(( $(date +%s) - lastlink )) -ge 300 ]; then
    for s in 0 1; do l=$(tr -d '\000' < $D/sim_slot_$s/uartlog | grep -a "link 0\] HB" | tail -1 | grep -o "tx_batches [0-9]*\|tx_valid [0-9]*\|rx_valid [0-9]*" | tr '\n' ' ')
      eval "old=\$link$s"; [ "$l" != "$old" ] && echo "LINK $(date +%s) $(date -u +%T) slot$s $l"; eval "link$s=\"\$l\""; done
    lastlink=$(date +%s)
  fi
  [ $fin = 2 ] && { echo "ALL_FINISHED $(date +%s) $(date -u +%T)"; break; }
  U="$D/sim_slot_0/uartlog $D/sim_slot_1/uartlog"
  if grep -aq "Simulator deadlock" $U; then kill_all deadlock; break; fi
  if grep -aq "Kernel panic\|Oops" $U; then sleep 20; kill_all panic; break; fi
  if grep -aq "VALID token" $U; then sleep 5; kill_all validdrop; break; fi
  if grep -ah "\[D2D" $U | grep -av "peer closed" | grep -aqi "fail"; then sleep 5; kill_all d2dfail; break; fi
  if [ $(( $(date +%s) - lastprog )) -ge $SIL ]; then kill_all boomsilent$SIL; break; fi
  sleep 10
done
