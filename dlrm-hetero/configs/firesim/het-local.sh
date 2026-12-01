#!/bin/bash
# DLRM BOOM-only local baseline run N (heterogeneous-chiplets / link-latency): MegaBoom Linux alone (no_net_config, 1 slot,
# D2D loopback L=3072), image dlrm-local with /dlrm/nlocal per run, +loadmem-bin rmN-boom.img at PA 0x110000000.
# Own f2.12xlarge farm (tag irisrmNloc), TERMINATED at the end.
# usage: het-local.sh <N> [<previous chain's run log>: wait for its runworkload before infrasetup (same AGFI)]
set -u
N=$1; PREV=${2:-}
CY=~/chipyard-iris-m7n8fix; D=$CY/sims/firesim/deploy; TAG=irisrm${N}loc; E=~/d4-files; O=~/local-files
I=~/chipyard/software/firemarshal/images/firechip/dlrm-local
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/firesim.pem"
F=generators/firechip/bridgestubs/src/main/cc/bridges/d2d_link
(cd $E && grep "rm$N-boom.img" SHA256SUMS.d4 | sha256sum -c > /dev/null) || { echo STAGE_FAILED; exit 1; }
WANT=$([ $N = 3 ] && echo 1 || echo 4)
[ "$(debugfs -R 'cat /dlrm/nlocal' $O/dlrm-local-rm$N.img 2>/dev/null)" = $WANT ] || { echo NLOCAL_WRONG; exit 1; }
[ "$(md5sum $CY/$F.h | cut -c1-8)$(md5sum $CY/$F.cc | cut -c1-8)" = 72a876b49b0ff71a ] || { echo DRIVER_NOT_PATCHED; exit 1; }
PA="+d2d_fifodir=/tmp +fesvr-step-size=3072 +heartbeat-polling-interval=30000000 +d2d_heartbeat=60 +d2d_latency=3072 +d2d_peer_0_0=loopback +max-cycles=12000000000 +loadmem-bin=*-rm$N-boom.img@0x90000000"
W=iris-hetD4rm${N}loc; WD=$D/workloads/$W; mkdir -p $WD
ln -f $I/dlrm-local-bin $WD/dlrm-local-bin; ln -f $O/dlrm-local-rm$N.img $WD/dlrm-local-rm$N.img; ln -f $E/rm$N-boom.img $WD/rm$N-boom.img
cat > $D/workloads/$W.json <<J
{"benchmark_name":"$W","common_simulation_outputs":["uartlog","memory_stats*.csv","heartbeat.csv"],
 "workloads":[{"name":"hetD4rm${N}loc-boom","bootbinary":"dlrm-local-bin","rootfs":"dlrm-local-rm$N.img","simulation_inputs":["rm$N-boom.img"]}]}
J
R=iris-configs/config_runtime_$W.yaml; SIMD=/home/ubuntu/firesim-runs-$W
sed -e "s/run_farm_tag: .*/run_farm_tag: $TAG/" -e "s#default_simulation_dir: .*#default_simulation_dir: $SIMD#" \
    -e "s/- f2.48xlarge: 1/- f2.12xlarge: 1/" -e "s/topology: .*/topology: no_net_config/" -e "s/no_net_num_nodes: .*/no_net_num_nodes: 1/" \
    -e "s/default_hw_config: .*/default_hw_config: f2_hetero_megaboom_d2d/" -e "s|plusarg_passthrough: .*|plusarg_passthrough: \"$PA\"|" \
    -e "s/workload_name: .*/workload_name: $W.json/" $D/iris-configs/config_runtime_d2downer.yaml > $D/$R
echo "=== $W $(date -u +%T)"; grep -E "run_farm_tag|f2\.|topology|no_net_num_nodes|default_hw_config|plusarg_passthrough|workload_name" $D/$R | tr -s ' '
if [ -n "$PREV" ]; then echo "waiting for $PREV to reach runworkload $(date -u +%T)"
  until grep -qE "^=== runworkload|STEP_FAILED|IRIS_RUN_DONE" $PREV 2>/dev/null; do sleep 10; done; sleep 30; echo "go $(date -u +%T)"; fi
LOG=~/het-run-$W.log; rm -f $LOG
( until grep -q "^=== runworkload" $LOG 2>/dev/null; do sleep 2; done
  IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
  scp -q $SSHO ~/reaper-local.sh $IP:/tmp/ && ssh $SSHO $IP "nohup bash /tmp/reaper-local.sh $SIMD /tmp/het-kill-$W 1 7200 > /tmp/reaper-$W.log 2>&1 < /dev/null &"
  echo "reaper started on $IP $(date -u +%T)" ) &
T0=$(date +%s); ~/iris-run-keep-long.sh $R ${W#iris-} > $LOG 2>&1; wait
echo "$W wrapper wall $(( $(date +%s) - T0 ))s"; grep -E "RUN_RESULT|STEP_FAILED|STOP=" $LOG
IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
sleep 10; mkdir -p ~/het-reaper/$W; scp -q -r $SSHO $IP:/tmp/reaper-$W.log $IP:/tmp/het-kill-$W ~/het-reaper/$W/ 2>/dev/null
grep -vE "^STAMP" ~/het-reaper/$W/reaper-$W.log; echo "stamps: $(grep -c ^STAMP ~/het-reaper/$W/reaper-$W.log)"
echo "HET_LOCAL_RM${N}_DONE $(date -u +%T)"
~/iris-farm-stop-m7n8fix.sh $D/$R; sleep 30
aws ec2 describe-instances --filters Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].[InstanceId,State.Name]" --output text
echo "D4 rm${N}loc farm stop requested $(date -u +%T)"
