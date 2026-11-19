#!/bin/sh
# DLRM case study run (dlrm/PLAN.md D4). /dlrm/gate holds the gate cycle (switch + margin).
# 1) BOOM + Iris: checksum the preloaded image, busy-spin to the gate, 8 pings, 32 batches.
# 2) BOOM alone (context row): same gather/quantize + MLPs on BOOM, 4 batches, no link.
G=$(cat /dlrm/gate 2>/dev/null || echo 0)
/dlrm/dlrm_agent-rv64 -c -g "$G" -p 8
echo "DLRM rc $?"
/dlrm/dlrm_agent-rv64 -L /dlrm -n 4
echo "DLRM local rc $?"
