#!/bin/sh
# DLRM BOOM-alone baseline (no Iris, no link): checksum the preloaded image, then gather +
# quantize + MLPs on BOOM (row-major reference kernels) for N batches. /dlrm/nlocal holds N.
N=$(cat /dlrm/nlocal 2>/dev/null || echo 4)
/dlrm/dlrm_agent-rv64 -c -L /dlrm -n "$N"
echo "DLRM local rc $?"
