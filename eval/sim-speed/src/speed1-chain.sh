#!/bin/bash
# 1-chip sim speed (chiplet-paper): agfi-0f2093c132824f011 / f2_iris_study_16mb_m7n8p3_fix_q8, 1 node, all 3 D2D ports loopback.
# Same ELF at each L (default 83 then 3072). Farm irisspeed1 (f2.12xlarge), stopped at the end.
set -u
CY=~/chipyard-iris-m7n8fix; D=$CY/sims/firesim/deploy; TAG=irisspeed1; E=~/speed1-files
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/firesim.pem"
(cd $E && sha256sum -c SHA256SUMS > /dev/null) || { echo STAGE_FAILED; exit 1; }
for L in ${@:-83 3072}; do
  W=iris-speed1-L$L; WD=$D/workloads/$W; mkdir -p $WD; ln -f $E/sim_speed.riscv $WD/sim_speed.riscv
  cat > $D/workloads/$W.json <<J
{"benchmark_name":"$W","common_simulation_outputs":["uartlog","memory_stats*.csv","heartbeat.csv"],
 "workloads":[{"name":"speed1-L$L","bootbinary":"sim_speed.riscv","rootfs":null}]}
J
  PA="+d2d_fifodir=/tmp +d2d_latency=$L +fesvr-step-size=3072 +d2d_heartbeat=0 +heartbeat-polling-interval=30000000 +max-cycles=400000000 +d2d_peer_0_0=loopback +d2d_peer_0_1=loopback +d2d_peer_0_2=loopback"
  R=iris-configs/config_runtime_$W.yaml; SIMD=<manager-home>/firesim-runs-speed1
  sed -e "s/run_farm_tag: .*/run_farm_tag: $TAG/" -e "s#default_simulation_dir: .*#default_simulation_dir: $SIMD#" \
      -e "s/- f2.48xlarge: 1/- f2.12xlarge: 1/" -e "s/topology: .*/topology: no_net_config/" -e "s/no_net_num_nodes: .*/no_net_num_nodes: 1/" \
      -e "s/default_hw_config: .*/default_hw_config: f2_iris_study_16mb_m7n8p3_fix_q8/" -e "s|plusarg_passthrough: .*|plusarg_passthrough: \"$PA\"|" \
      -e "s/workload_name: .*/workload_name: $W.json/" $D/iris-configs/config_runtime_d2downer.yaml > $D/$R
  echo "=== $W $(date -u +%T)"; grep -E "run_farm_tag|f2\.|topology|no_net_num_nodes|default_hw_config|plusarg_passthrough|workload_name" $D/$R | tr -s ' '
  LOG=~/speed1-L$L.log; rm -f $LOG
  ( until grep -q "^=== runworkload" $LOG 2>/dev/null; do sleep 1; done
    IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
    scp -q $SSHO ~/speed1-watch.sh $IP:/tmp/ && ssh $SSHO $IP "nohup bash /tmp/speed1-watch.sh $SIMD /tmp/speed1-watch-L$L.txt > /dev/null 2>&1 < /dev/null &"
    echo "watcher on $IP $(date -u +%T)" ) &
  ~/iris-run-keep-m7n8fix.sh $R speed1-L$L > $LOG 2>&1; wait
  grep -E "RUN_RESULT|STEP_FAILED|STOP=" $LOG
  Rd=$(ls -td $D/results-workload/*-$W | head -1); echo "results $Rd"
  IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
  sleep 5; scp -q $SSHO $IP:/tmp/speed1-watch-L$L.txt $Rd/ 2>/dev/null && echo "watch saved"; cat $Rd/speed1-watch-L$L.txt
  grep -a -h "^CYC\|FMR\|Wallclock\|Target Cycles\|Effective" $Rd/*/uartlog
  [ -e ~/speed1-abort ] && { echo ABORTED; break; }
done
~/iris-farm-stop-m7n8fix.sh $D/$R
sleep 30; aws ec2 describe-instances --filters Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].[InstanceId,State.Name]" --output text
echo SPEED1_CHAIN_DONE $(date -u +%T)
