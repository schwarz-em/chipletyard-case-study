#!/bin/bash
# UCIe latency sweep, v2 ELFs (CYC markers) + run-host wall-clock watcher. Farm irisucielat; stop at end.
D=~/chipyard-iris-m7n8fix/sims/firesim/deploy; R=iris-configs/config_runtime_ucielat.yaml
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/firesim.pem"
for L in "$@"; do
  sed -i "s/+d2d_latency=[0-9]*/+d2d_latency=$L/" $D/$R
  echo "=== L=$L $(date -u +%T)"
  ( until grep -q "^=== runworkload" ~/ucielat-L$L.log 2>/dev/null; do sleep 2; done
    IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=irisucielat --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
    scp -q $SSHO ~/ucielat-watch.sh $IP:/tmp/ && ssh $SSHO $IP "nohup bash /tmp/ucielat-watch.sh <manager-home>/firesim-runs-ucielat /tmp/ucielat-watch-L$L.txt > /dev/null 2>&1 < /dev/null &"
    echo "watcher on $IP" ) &
  ~/iris-run-keep-m7n8fix.sh $R ucielat-L$L > ~/ucielat-L$L.log 2>&1
  wait
  grep -E "RUN_RESULT|STEP_FAILED|STOP=" ~/ucielat-L$L.log
  Rd=$(ls -td $D/results-workload/*-iris-ucielat-L$L | head -1)
  IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=irisucielat --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
  sleep 5; scp -q $SSHO $IP:/tmp/ucielat-watch-L$L.txt $Rd/ 2>/dev/null && echo "watch saved"
  grep -a -h "^LAT\|^RB\|^CYC" $Rd/ucielat-L$L-c1/uartlog | grep -E "rem-dram|rem-tcm|done|RB|CYC" | head -14
  grep -a -h "FMR" $Rd/*/uartlog | tr '\n' ' '; echo
  [ -e ~/ucielat-abort ] && { echo ABORTED; break; }
done
[ -e ~/ucielat-keep ] || ~/iris-farm-stop-m7n8fix.sh $R
echo UCIELAT_CHAIN_DONE
