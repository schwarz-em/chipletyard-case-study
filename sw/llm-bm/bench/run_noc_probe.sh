#!/usr/bin/env bash
# Run the split NoC probes (bench/noc_probe.c, PROBE_*) on several RTL configs as parallel simulations.
#   llm-bm/bench/run_noc_probe.sh <out_dir> <config>...
# Configs must already be built (sims/vcs simv-chipyard.harness-<config>). Env: CY, JOBS (parallel sims, default 16).
# Prints per config: size-sweep slope (B/cycle, 4..16 KiB) per path and the Saturn rates.
set -eo pipefail
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLMBM="$(dirname "$BENCH")"
CY="${CY:-<chipyard>}"
JOBS="${JOBS:-16}"
OUT="$1"; shift
[ -n "$OUT" ] && [ $# -gt 0 ] || { echo "usage: $0 <out_dir> <config>..."; exit 2; }
mkdir -p "$OUT"
source "$CY/env.sh" >/dev/null 2>&1
make -C "$LLMBM" noc_probes >/dev/null
PROBES=$(make -C "$LLMBM" -s --no-print-directory -f Makefile -f - <<<'p: ; @echo $(NOC_PROBES)' p)

for cfg in "$@"; do
  [ -x "$CY/sims/vcs/simv-chipyard.harness-$cfg" ] || { echo "not built: $cfg"; exit 1; }
  for p in $PROBES; do echo "$cfg $p"; done
done | xargs -P "$JOBS" -L 1 bash -c '
  cfg=$0 p=$1 bin='"$LLMBM"'/build/bench/noc_probe-$p-iris2.riscv
  cd '"$OUT"'   # simv writes ucli.key and friends in the cwd
  '"$CY"'/sims/vcs/simv-chipyard.harness-$cfg +permissive +max-cycles=20000000 +loadmem=$bin +permissive-off $bin \
    </dev/null > $cfg-$p.log 2>&1 || echo "   (simv exit $? for $cfg $p, see '"$OUT"'/$cfg-$p.log)"'

for cfg in "$@"; do
  echo "== $cfg"
  for p in $PROBES; do
    f="$OUT/$cfg-$p.log"
    grep -qE "noc_probe: PASS" "$f" || echo "   $p: no PASS line (see $f)"
    case $p in
      size_*) awk '/^SIZE/ {c[$3]=$4; path=$2}
                   END {printf "   SIZE %-12s slope %5.2f B/cycle, 32 B in %d cycles\n", path, (16384-4096)/(c[16384]-c[4096]), c[32]}' "$f" ;;
      sat_*)  awk '/^SAT/ {printf "   SAT %-5s %-12s %5.2f B/cycle\n", $2, $3, $4/$5}' "$f" ;;
    esac
  done
  grep -h "CPU Time" "$OUT/$cfg"-*.log | awk '{s+=$3; if($3>m)m=$3} END {printf "   sim CPU: %.0f s total, %.0f s longest\n", s, m}'
done
