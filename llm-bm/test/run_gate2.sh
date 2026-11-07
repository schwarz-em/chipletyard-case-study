#!/usr/bin/env bash
# M3 gate 2 (plans/M3.md): end-to-end K1 checks on upstream Spike with VME,
# bare builds (VME needs M-mode), KERNELS=rvv and vme, two harts (PAR=2, spike -p3).
#   tiny:       prompts bos/short/short2, 64 steps, B=1 (each) and B=3
#   stories15M: prompts bos/short/short2/long, STEPS (default 256), B=1 (each) and B=4
#   stories42M: prompt short, STEPS, B=1 and B=4 (all four prompts)
# Runs in parallel (JOBS, default 24), each with its own build directory.
#   ONLY="15M-vme-B4 42M-vme-short"  runs just those names.
#   KLIST=ref  runs the reference build instead (gate 0: worst rel err must be exactly 0).
# Results: build/gate2/<name>.{txt,chk}; one summary line per run on stdout.
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SV=${SPIKE:-/scratch/schwarzem/spike-vme/install/bin/spike}
ISA=rv64gcv_zfh_zvfh_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
PY="$R/.venv/bin/python -I"; G="$R/golden"; O="$H/build/gate2"; mkdir -p "$O"
STEPS=${STEPS:-256}; JOBS=${JOBS:-24}
NAMES=(bos short short2 long)

run() {  # <name> <model> <tag> <steps> <prompt ids> <kernels>
  local name=$1 model=$2 tag=$3 steps=$4 ids=$5 k=$6 gd=() b="$O/build-$1"
  for i in ${ids//,/ }; do gd+=("$G/${tag}-${NAMES[$i]}"); done
  $PY "$R/tools/golden/pack_check.py" --steps "$steps" "$O/$name.lbmc" "${gd[@]}" >/dev/null || { echo "$name: pack failed"; return; }
  make -s -C "$H" BUILD="$b" bare MODEL="$model" KERNELS="$k" PAR=2 \
    ARGS="\"-n\",\"$steps\",\"-p\",\"$ids\",\"-q\"" CHECK="$O/$name.lbmc" > "$O/$name.build.log" 2>&1 \
    || { echo "$name: build failed ($O/$name.build.log)"; return; }
  timeout 7200 "$SV" -p3 --isa=$ISA "$b/bare/llm-$model$([ $k = ref ] || echo -$k)-par2.riscv" > "$O/$name.txt" 2>&1
  $PY "$R/tools/golden/check.py" "$O/$name.txt" > "$O/$name.chk"
  local worst; worst=$(grep -h 'worst rel err' "$O/$name.chk" | awk '{print $8}' | sort -g | tail -1)
  printf '%-18s %-4s worst rel err %s\n' "$name" "$(tail -1 "$O/$name.chk")" "${worst:-n/a}"
  rm -rf "$b" "$O/$name.lbmc"
}

LIST=()
for k in ${KLIST:-rvv vme}; do
  for i in 0 1 2; do LIST+=("tiny-$k-${NAMES[$i]} tiny tiny_q80 64 $i $k"); done
  LIST+=("tiny-$k-B3 tiny tiny_q80 64 0,1,2 $k")
  for i in 0 1 2 3; do LIST+=("15M-$k-${NAMES[$i]} stories15M stories15M_q80 $STEPS $i $k"); done
  LIST+=("15M-$k-B4 stories15M stories15M_q80 $STEPS 0,1,2,3 $k")
  LIST+=("42M-$k-short stories42M stories42M_q80 $STEPS 1 $k")
  LIST+=("42M-$k-B4 stories42M stories42M_q80 $STEPS 0,1,2,3 $k")
done

for spec in "${LIST[@]}"; do
  name=${spec%% *}
  if [ -n "$ONLY" ] && ! [[ " $ONLY " == *" $name "* ]]; then continue; fi
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  run $spec &
done
wait
