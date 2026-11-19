#!/bin/bash
# UCIe latency sweep on agfi-0f2093c132824f011 (fix_q8), farm irisucielat; stop farm at the end.
D=~/chipyard-iris-m7n8fix/sims/firesim/deploy; R=iris-configs/config_runtime_ucielat.yaml
for L in ${@:-83 3072 16 32 166 332 664 1328}; do
  sed -i "s/+d2d_latency=[0-9]*/+d2d_latency=$L/" $D/$R
  echo "=== L=$L $(date -u +%T)"
  ~/iris-run-keep-m7n8fix.sh $R ucielat-L$L > ~/ucielat-L$L.log 2>&1
  grep -E "RUN_RESULT|STEP_FAILED|STOP=" ~/ucielat-L$L.log
  Rd=$(ls -td $D/results-workload/*-iris-ucielat-L$L | head -1)
  grep -a -h "^LAT\|^RB" $Rd/ucielat-L$L-c1/uartlog $Rd/ucielat-L$L-c2/uartlog 2>/dev/null | grep -E "rem-dram|rem-tcm|done|RB" | head -14
  [ -e ~/ucielat-abort ] && { echo ABORTED; break; }
done
[ -e ~/ucielat-keep ] || ~/iris-farm-stop-m7n8fix.sh $R
echo UCIELAT_CHAIN_DONE
