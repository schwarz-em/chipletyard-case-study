#!/bin/bash -l
# D4 FireMarshal build: applies hetero-boom/kernel-scounteren.patch for the build only, then reverts.
cd ~/chipyard && source env.sh && cd software/firemarshal
L=boards/default/linux; P=$PWD/example-workloads/hetero-boom/kernel-scounteren.patch
echo "start $(date -u +%T)"
(cd example-workloads/dlrm-local && sha256sum -c SHA256SUMS) || { echo STAGE_FAILED; exit 1; }
git -C $L apply --check $P 2>/dev/null && git -C $L apply $P && echo "kernel patch applied"
git -C $L diff --stat
./marshal -v build example-workloads/dlrm-local.json
rc=$?
git -C $L apply -R $P && echo "kernel patch reverted"; git -C $L status --short | head -3
echo "MARSHAL_EXIT=$rc $(date -u +%T)"
