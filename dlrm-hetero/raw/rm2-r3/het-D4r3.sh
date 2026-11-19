#!/bin/bash
# DLRM D4 r3 (faster agent ba3b36e0, image dlrm-d4r3; d2d_closed_grace 2e10) run N (heterogeneous-chiplets / link-latency): MegaBoom Linux agent (node 0, dlrm-d4 image, +loadmem-bin rmN-boom.img
# at PA 0x110000000) + Iris q8 bare metal (node 1, dlrm_fw-vme, +loadmem-bin rmN-iris.img at PA 0x84000000), B3 topology,
# latency switch 3071 -> 83 at s = 3378100000. Own f2.12xlarge farm (tag irisrmN), TERMINATED at the end.
# usage: het-D4.sh <N> [<previous chain's run log>: wait for its runworkload before infrasetup (same AGFIs)]
set -u
N=$1; PREV=${2:-}
CY=~/chipyard-iris-m7n8fix; D=$CY/sims/firesim/deploy; TAG=irisrm${N}r3; E=~/d4-files
I=~/chipyard/software/firemarshal/images/firechip/dlrm-d4r3
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/firesim.pem"
F=generators/firechip/bridgestubs/src/main/cc/bridges/d2d_link
(cd $E && sha256sum -c SHA256SUMS.d4 > /dev/null) || { echo STAGE_FAILED; exit 1; }
[ "$(debugfs -R 'cat /dlrm/gate' $I/dlrm-d4r3.img 2>/dev/null)" = 3379100000 ] || { echo GATE_WRONG; exit 1; }
[ "$(md5sum $CY/$F.h | cut -c1-8)$(md5sum $CY/$F.cc | cut -c1-8)" = 72a876b49b0ff71a ] || { echo DRIVER_NOT_PATCHED; exit 1; }
SHARED="+d2d_fifodir=/tmp +fesvr-step-size=3072 +heartbeat-polling-interval=30000000 +d2d_heartbeat=60 +d2d_closed_grace=20000000000 +d2d_latency=3071 +d2d_latency_switch=3378100000:83 +max-cycles=11378100000 +d2d_peer_0_0=1:0 +d2d_peer_1_0=0:0 +d2d_peer_1_1=loopback +d2d_peer_1_2=loopback"
BOOMPA="$SHARED +loadmem-bin=*-rm$N-boom.img@0x90000000"
export HET_NODE1_PLUSARGS="$SHARED +loadmem-bin=*-rm$N-iris.img@0x4000000"
W=iris-hetD4rm${N}r3; WD=$D/workloads/$W; mkdir -p $WD
ln -f $I/dlrm-d4r3-bin $WD/dlrm-d4r3-bin; ln -f $I/dlrm-d4r3.img $WD/dlrm-d4r3.img
ln -f $E/dlrm_fw-vme.riscv $WD/dlrm_fw-vme.riscv; ln -f $E/rm$N-boom.img $WD/rm$N-boom.img; ln -f $E/rm$N-iris.img $WD/rm$N-iris.img
cat > $D/workloads/$W.json <<J
{"benchmark_name":"$W","common_simulation_outputs":["uartlog","memory_stats*.csv","heartbeat.csv"],
 "workloads":[{"name":"hetD4rm${N}r3-boom","bootbinary":"dlrm-d4r3-bin","rootfs":"dlrm-d4r3.img","simulation_inputs":["rm$N-boom.img"]},
              {"name":"hetD4rm${N}r3-iris","bootbinary":"dlrm_fw-vme.riscv","rootfs":null,"simulation_inputs":["rm$N-iris.img"]}]}
J
R=iris-configs/config_runtime_$W.yaml; SIMD=/home/ubuntu/firesim-runs-$W
sed -e "s/run_farm_tag: .*/run_farm_tag: $TAG/" -e "s#default_simulation_dir: .*#default_simulation_dir: $SIMD#" \
    -e "s/- f2.48xlarge: 1/- f2.12xlarge: 1/" -e "s/topology: .*/topology: hetero_megaboom_iris_b3_config/" -e "s/no_net_num_nodes: .*/no_net_num_nodes: 2/" \
    -e "s/default_hw_config: .*/default_hw_config: f2_hetero_megaboom_d2d/" -e "s|plusarg_passthrough: .*|plusarg_passthrough: \"$BOOMPA\"|" \
    -e "s/workload_name: .*/workload_name: $W.json/" $D/iris-configs/config_runtime_d2downer.yaml > $D/$R
echo "=== $W $(date -u +%T)"; grep -E "run_farm_tag|f2\.|topology|default_hw_config|plusarg_passthrough|workload_name" $D/$R | tr -s ' '
echo "node1 plusargs: $HET_NODE1_PLUSARGS"
if [ -n "$PREV" ]; then echo "waiting for $PREV to reach runworkload $(date -u +%T)"
  until grep -qE "^=== runworkload|STEP_FAILED|IRIS_RUN_DONE" $PREV 2>/dev/null; do sleep 10; done; sleep 30; echo "go $(date -u +%T)"; fi
LOG=~/het-run-$W.log; rm -f $LOG
( until grep -q "^=== runworkload" $LOG 2>/dev/null; do sleep 2; done
  IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
  scp -q $SSHO ~/reaper-d4.sh $IP:/tmp/ && ssh $SSHO $IP "nohup bash /tmp/reaper-d4.sh $SIMD /tmp/het-kill-$W 14400 > /tmp/reaper-$W.log 2>&1 < /dev/null &"
  echo "reaper started on $IP $(date -u +%T)" ) &
T0=$(date +%s); ~/iris-run-keep-long.sh $R ${W#iris-} > $LOG 2>&1; wait
echo "$W wrapper wall $(( $(date +%s) - T0 ))s"; grep -E "RUN_RESULT|STEP_FAILED|STOP=" $LOG
IP=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].PrivateIpAddress" --output text | head -1)
sleep 10; mkdir -p ~/het-reaper/$W; scp -q -r $SSHO $IP:/tmp/reaper-$W.log $IP:/tmp/het-kill-$W ~/het-reaper/$W/ 2>/dev/null
grep -vE "^STAMP|^LINK" ~/het-reaper/$W/reaper-$W.log; echo "stamps: $(grep -c ^STAMP ~/het-reaper/$W/reaper-$W.log)"
echo "HET_D4_RM${N}_DONE $(date -u +%T)"
~/iris-farm-stop-m7n8fix.sh $D/$R; sleep 30
aws ec2 describe-instances --filters Name=tag:fsimcluster,Values=$TAG --query "Reservations[].Instances[].[InstanceId,State.Name]" --output text
echo "D4 rm$N farm stop requested $(date -u +%T)"
