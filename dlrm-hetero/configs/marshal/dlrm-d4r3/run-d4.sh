#!/bin/sh
# DLRM D4 run (BOOM node 0). /dlrm/gate = latency switch s + 1e6; the agent busy-spins on rdcycle to it.
[ -e /proc/sys/kernel/perf_user_access ] && echo 2 > /proc/sys/kernel/perf_user_access
/rdcycle boot-done
echo "CMDLINE $(cat /proc/cmdline)"
grep -i "system ram" /proc/iomem | sed 's/^/IOMEM /'
G=$(cat /dlrm/gate 2>/dev/null)
if [ -z "$G" ] || [ "$G" -le 0 ] 2>/dev/null; then echo "DLRM ERROR: /dlrm/gate not set"; exit 1; fi
echo "DLRM gate $G"
/rdcycle dlrm-start
# Straight to the console (line-buffered tty) so progress shows live in the uartlog.
/dlrm/run-dlrm.sh > /dev/console 2>&1
echo "DLRM script rc $?"
/rdcycle dlrm-end
