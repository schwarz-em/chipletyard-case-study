#!/usr/bin/env bash
# M4 gate 3 (plans/M4.md): staged decode with the mempress copy engine in RTL
# (IrisStudyRTLConfig, VCS: 1 Shuttle + 1 Rocket, 8 MiB scratchpad).
# tiny, B=1 (prompt `short`), STEPS (default 4) steps, at C = 0, ~50% of the
# weights, and everything (default -C), each against an unstaged RTL run of the
# M3 path (KERNELS=vme, v1 blob): RECB lines must be identical, and K1 --check
# must pass. Saturn's unordered reductions make RTL and Spike differ in the last
# bits, so the reference is an RTL run too.
# Results: build/m4/rtl/<name>.{log,chk}; summary on stdout.
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SIMV=${SIMV:-/scratch/schwarzem/chipyard-study-iris/sims/vcs/simv-chipyard.harness-IrisStudyRTLConfig}
PY="$R/.venv/bin/python -I"; O="${O:-$H/build/m4/rtl}"; mkdir -p "$O"
STEPS=${STEPS:-4}; IDS=${IDS:-1}; MODEL=${MODEL:-tiny}; TAG=${TAG:-tiny_q80}
NAMES=(bos short short2 long)
gd=(); for i in ${IDS//,/ }; do gd+=("$R/golden/${TAG}-${NAMES[$i]}"); done
$PY "$R/tools/golden/pack_check.py" --steps "$STEPS" "$O/check.lbmc" "${gd[@]}" >/dev/null || exit 1
W=$("$H/build/m4/host/llm" "$R/models/blob/$MODEL.lbm2" -X 1 -p "$IDS" -n "$STEPS" | grep -o 'weights=[0-9]*' | cut -d= -f2)
CAPS=${CAPS:-"0 $((W / 2)) all"}

build() {  # <name> <extra ARGS> <make args...>
  local name=$1 cargs=$2; shift 2
  make -s -C "$H" BUILD="$O/build-$name" bare MODEL=$MODEL KERNELS=vme "$@" \
    ARGS="\"-n\",\"$STEPS\",\"-p\",\"$IDS\"$cargs" CHECK="$O/check.lbmc" > "$O/$name.build.log" 2>&1 \
    || { echo "$name: build failed"; return 1; }
  cp "$(ls "$O/build-$name"/bare/*.riscv)" "$O/$name.riscv"; rm -rf "$O/build-$name"
}
NAMES_RUN=(ref)
build ref "" || exit 1
for c in $CAPS; do
  if [ "$c" = all ]; then build C$c "" BLOBV=2 STAGE=mempress || exit 1
  else build C$c ",\"-C\",\"$c\"" BLOBV=2 STAGE=mempress || exit 1; fi
  NAMES_RUN+=(C$c)
done
for n in "${NAMES_RUN[@]}"; do
  ( cd "$O" && "$SIMV" +permissive +max-cycles=${MAXCYC:-200000000} +loadmem="$O/$n.riscv" +permissive-off "$O/$n.riscv" </dev/null > "$n.log" 2>&1 ) &
done
wait
ref=$(grep '^RECB' "$O/ref.log" | md5sum | cut -c1-12)
for n in "${NAMES_RUN[@]}"; do
  $PY "$R/tools/golden/check.py" "$O/$n.log" > "$O/$n.chk"
  h=$(grep '^RECB' "$O/$n.log" | md5sum | cut -c1-12)
  printf '%-10s %-4s %s recb=%s %s | %s | %s\n' "$n" "$(tail -1 "$O/$n.chk")" \
    "$([ "$h" = "$ref" ] && echo IDENTICAL || echo DIFFERENT)" "$(grep -c '^RECB' "$O/$n.log")" "$h" \
    "$(grep -m1 '^PLACE ' "$O/$n.log" | cut -c1-90)" "$(grep '^TOTAL' "$O/$n.log")"
done
