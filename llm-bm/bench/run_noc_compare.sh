#!/usr/bin/env bash
# Rebuild the Iris study RTL sims (Iris NoC + 16-B tile ports; crossbar + 16-B;
# crossbar + 32-B study config; all with
# Saturn DMA and the mempress memcopy engine on hart 2) and run the on-chip copy
# benchmarks on each. Results: <out>/<config>-<test>.log, summary on stdout.
#
#   llm-bm/bench/run_noc_compare.sh [out_dir]
#
# Env: CY (chipyard checkout, default /scratch/schwarzem/chipyard-study-iris),
#      CONFIGS (default "IrisStudyNoCRTLConfig IrisStudyXbar16RTLConfig IrisStudyRTLConfig"), JOBS (make -j).
# Runs simv directly without +dramsim (SimDRAM's fixed-latency model): DRAMSim2
# warns on every 32-B request and slows the run; DRAM timing is not what these
# tests measure.
set -eo pipefail
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLMBM="$(dirname "$BENCH")"
CY="${CY:-/scratch/schwarzem/chipyard-study-iris}"
CONFIGS="${CONFIGS:-IrisStudyNoCRTLConfig IrisStudyXbar16RTLConfig IrisStudyRTLConfig}"
JOBS="${JOBS:-16}"
OUT="${1:-$LLMBM/build/noc_compare}"
mkdir -p "$OUT"

source "$CY/env.sh" >/dev/null 2>&1
make -C "$LLMBM" bench >/dev/null

for cfg in $CONFIGS; do
  echo "== build $cfg"
  make -C "$CY/sims/vcs" CONFIG="$cfg" -j"$JOBS" > "$OUT/$cfg-build.log" 2>&1 \
    || { echo "build failed: $OUT/$cfg-build.log"; exit 1; }
  simv="$CY/sims/vcs/simv-chipyard.harness-$cfg"
  # two-Shuttle Iris configs use the -iris2 builds (Rocket = hart 2, Saturn DMA, TCM1)
  case $cfg in IrisStudyRTLConfig) suf= ;; *) suf=-iris2 ;; esac
  for t in bypass_test dma_compare dma_paths; do
    bin="$LLMBM/build/bench/$t$suf.riscv"
    echo "== run $cfg $t"
    "$simv" +permissive +max-cycles=100000000 +loadmem="$bin" +permissive-off "$bin" \
      </dev/null > "$OUT/$cfg-$t.log" 2>&1 || echo "   (simv exit $?, see $OUT/$cfg-$t.log)"
    grep -E "PASS|FAIL|^DMA |^PATH |^TIME|TRAP|Assertion" "$OUT/$cfg-$t.log" | sed 's/^/   /'
  done
done
