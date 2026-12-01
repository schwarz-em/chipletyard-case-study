#!/bin/bash -l
# usage: iris-run-keep.sh <runtime-config> <workload> [<workload> ...]
# Like iris-run-m5.sh but KEEPS the run farm up afterwards (for back-to-back runs on one
# f2.48xlarge). Configs should share run_farm_tag and set always_expand_run_farm: false so
# launchrunfarm reuses the running instance. Terminate explicitly with `firesim terminaterunfarm`.
RT=$1; shift
WORKLOADS=("$@")
set --
cd "${CHIPYARD:?set CHIPYARD to the chipyard checkout in hw/}" && source env.sh && cd sims/firesim && source sourceme-manager.sh >/dev/null && cd deploy
ARGS="-c $RT -a iris-configs/config_hwdb.yaml -r iris-configs/config_build_recipes.yaml"
trap 'echo "FARM_KEPT (terminate with firesim terminaterunfarm -c $RT)"; echo IRIS_RUN_DONE' EXIT
echo "=== launchrunfarm (reuses a running instance with this tag)"; firesim launchrunfarm $ARGS || { echo "STEP_FAILED=launchrunfarm"; exit 1; }
for w in "${WORKLOADS[@]}"; do
  sed -i "s/^\(    workload_name: \).*/\1iris-$w.json/" $RT
  echo "=== infrasetup ($w)"; firesim infrasetup $ARGS || { echo "STEP_FAILED=infrasetup_$w"; exit 1; }
  echo "=== runworkload iris-$w ($(grep -o "+d2d_latency=[0-9]*" $RT))"
  timeout 21600 firesim runworkload $ARGS; rc=$?
  R=$(ls -td results-workload/*-iris-$w | head -1)
  echo "RUN_RESULT iris-$w rc=$rc dir=$R"
  [ $rc -eq 124 ] && { echo "STOP=timeout_$w"; exit 1; }
done
echo "ALL_RUNS_FINISHED"
