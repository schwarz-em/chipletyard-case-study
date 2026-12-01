#!/bin/bash
# N-chip sim speed (chiplet-paper): agfi-0f2093c132824f011 / f2_iris_study_16mb_m7n8p3_fix_q8, no_net_config N nodes,
# bidirectional ring (port 1 -> next:0, port 0 -> prev:1, port 2 loopback; N=1: all loopback), same sim_speed.riscv on every node.
# Args: N:L pairs. Farm irisspeedn (one f2.48xlarge for every point), stopped at the end.
set -u
CY=~/chipyard-iris-m7n8fix; D=$CY/sims/firesim/deploy; TAG=irisspeedn; E=~/speed1-files
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/firesim.pem"
(cd $E && sha256sum -c SHA256SUMS > /dev/null) || { echo STAGE_FAILED; exit 1; }
for p in "$@"; do N=${p%%:*}; L=${p##*:}
  W=iris-speedn-N$N-L$L; WD=$D/workloads/$W; mkdir -p $WD; ln -f $E/sim_speed.riscv $WD/sim_speed.riscv
  J=""; for k in $(seq 1 $N); do J="$J${J:+,}{\"name\":\"speedn-N$N-L$L-c$k\",\"bootbinary\":\"sim_speed.riscv\",\"rootfs\":null}"; done
  echo "{\"benchmark_name\":\"$W\",\"common_simulation_outputs\":[\"uartlog\",\"memory_stats*.csv\",\"heartbeat.csv\"],\"workloads\":[$J]}" > $D/workloads/$W.json
  WIRE=""; for k in $(seq 0 $((N-1))); do
    if [ $N = 1 ]; then WIRE="+d2d_peer_0_0=loopback +d2d_peer_0_1=loopback +d2d_peer_0_2=loopback"
    else WIRE="$WIRE +d2d_peer_${k}_0=$(( (k+N-1)%N )):1 +d2d_peer_${k}_1=$(( (k+1)%N )):0 +d2d_peer_${k}_2=loopback"; fi; done
  PA="$(echo $WIRE) +d2d_fifodir=/tmp +d2d_latency=$L +fesvr-step-size=3072 +d2d_heartbeat=0 +heartbeat-polling-interval=30000000 +max-cycles=400000000"
  R=iris-configs/config_runtime_$W.yaml; SIMD=<manager-home>/firesim-runs-speedn
  sed -e "s/run_farm_tag: .*/run_farm_tag: $TAG/" -e "s#default_simulation_dir: .*#default_simulation_dir: $SIMD#" \
      -e "s/- f2.12xlarge: 1/- f2.48xlarge: 1/" -e "s/topology: .*/topology: no_net_config/" -e "s/no_net_num_nodes: .*/no_net_num_nodes: $N/" \
      -e "s/default_hw_config: .*/default_hw_config: f2_iris_study_16mb_m7n8p3_fix_q8/" -e "s|plusarg_passthrough: .*|plusarg_passthrough: \"$PA\"|" \
      -e "s/workload_name: .*/workload_name: $W.json/" $D/iris-configs/config_runtime_d2downer.yaml > $D/$R
  echo "=== $W $(date -u +%T)"; grep -E "run_farm_tag|f2\.|topology|no_net_num_nodes|default_hw_config|plusarg_passthrough|workload_name" $D/$R | tr -s ' '
  LOG=~/speedn-N$N-L$L.log; rm -f $LOG
  ( until grep -q "^=== runworkload" $LOG 2>/dev/null; do sleep 1; done
    IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
    scp -q $SSHO ~/speedn-watch.sh $IP:/tmp/ && ssh $SSHO $IP "nohup bash /tmp/speedn-watch.sh $SIMD $N /tmp/speedn-watch-N$N-L$L.txt > /dev/null 2>&1 < /dev/null &"
    echo "watcher on $IP $(date -u +%T)" ) &
  ~/iris-run-keep-m7n8fix.sh $R speedn-N$N-L$L > $LOG 2>&1; grep -q "^=== runworkload" $LOG || kill %1 2>/dev/null; wait
  grep -E "RUN_RESULT|STEP_FAILED|STOP=" $LOG
  Rd=$(ls -td $D/results-workload/*-$W | head -1); echo "results $Rd"
  IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
  sleep 5; scp -q $SSHO $IP:/tmp/speedn-watch-N$N-L$L.txt $Rd/ 2>/dev/null && echo "watch saved"; grep -E "CYC mid|CYC end" $Rd/speedn-watch-N$N-L$L.txt
  grep -a -h "CYC end\|FMR" $Rd/*/uartlog | sort | uniq -c
  [ -e ~/speedn-abort ] && { echo ABORTED; break; }
done
~/iris-farm-stop-m7n8fix.sh $D/$R
sleep 30; aws ec2 describe-instances --filters Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].[InstanceId,State.Name]" --output text
echo SPEEDN_CHAIN_DONE $(date -u +%T)
