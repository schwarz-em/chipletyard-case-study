#!/usr/bin/env bash
# M4 gate 1 (plans/M4.md): staged decode is bit-identical to the unstaged vme
# build at every capacity, on upstream Spike with VME, two harts (hart 1 is the
# copy engine, STAGE=memcpy).
#   tiny:       prompts bos/short/short2 (B=1 each) and B=3, 64 steps
#   stories15M: prompt short (B=1) and B=4, STEPS (default 32)
# Capacities -C: 0, 25%, 50%, 90% of the weight bytes, and everything (weights
# + KV). The Spike scratchpad is SPAD_MIB (default 32) MiB so "everything" fits.
# Reference: KERNELS=vme, v1 blob, no staging (the M3 path, with the M4 S0
# attention). Every run also passes K1 --check (teacher-forced).
# Pass: identical RECB lines (logits hash per sequence and step) and check PASS.
# Results: build/m4/gate1/<name>.{txt,chk}; one summary line per run.
#   ONLY="tiny-B3 15M-B4" runs just those configurations (all capacities).
set -o pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"
source /scratch/schwarzem/chipyard-study-iris/env.sh >/dev/null 2>&1
SV=${SPIKE:-/scratch/schwarzem/spike-vme/install/bin/spike}
ISA=rv64gcv_zfh_zvfh_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
MEM=0x70000000:0x20000,0x80000000:0x80000000,0x580000000:0x$(printf %x $(( ${SPAD_MIB:-32} << 20 )))
PY="$R/.venv/bin/python -I"; G="$R/golden"; O="$H/build/m4/gate1"; mkdir -p "$O"
STEPS=${STEPS:-32}; JOBS=${JOBS:-24}
NAMES=(bos short short2 long)

build_run() {  # <out name> <model> <steps> <ids> <check blob> <extra make args...>
  local name=$1 model=$2 steps=$3 ids=$4 chk=$5; shift 5
  local b="$O/build-$name" cargs=$1; shift
  make -s -C "$H" BUILD="$b" bare MODEL="$model" KERNELS=vme "$@" \
    ARGS="\"-n\",\"$steps\",\"-p\",\"$ids\"$cargs" CHECK="$chk" > "$O/$name.build.log" 2>&1 \
    || { echo "$name: build failed ($O/$name.build.log)"; return 1; }
  local elf; elf=$(ls "$b"/bare/*.riscv)
  local p=1; [[ " $* " == *" STAGE=memcpy "* ]] && p=2
  timeout 7200 "$SV" -p$p -m$MEM --isa=$ISA "$elf" > "$O/$name.txt" 2>&1
  $PY "$R/tools/golden/check.py" "$O/$name.txt" > "$O/$name.chk"
  rm -rf "$b"
}

config() {  # <cfg name> <model> <tag> <steps> <ids>
  local cfg=$1 model=$2 tag=$3 steps=$4 ids=$5 gd=()
  for i in ${ids//,/ }; do gd+=("$G/${tag}-${NAMES[$i]}"); done
  local chk="$O/$cfg.lbmc"
  $PY "$R/tools/golden/pack_check.py" --steps "$steps" "$chk" "${gd[@]}" >/dev/null || { echo "$cfg: pack failed"; return; }
  build_run "$cfg-ref" "$model" "$steps" "$ids" "$chk" "" || return
  local W; W=$(grep -m1 -o 'weights=[0-9]*' "$O/$cfg-ref.txt" | cut -d= -f2)
  if [ -z "$W" ]; then  # the reference (v1 blob) prints no placement: ask the host build
    W=$("$H/build/m4/host/llm" "$R/models/blob/$model.lbm2" -X 1 -p "$ids" -n "$steps" | grep -o 'weights=[0-9]*' | cut -d= -f2)
  fi
  local caps=(0 $((W / 4)) $((W / 2)) $((W * 9 / 10)) 1099511627776) pids=()
  for c in "${caps[@]}"; do
    build_run "$cfg-C$c" "$model" "$steps" "$ids" "$chk" ",\"-C\",\"$c\"" BLOBV=2 STAGE=memcpy SPAD_MIB=${SPAD_MIB:-32} &
    pids+=($!)
  done
  wait "${pids[@]}"
  local ref; ref=$(grep '^RECB' "$O/$cfg-ref.txt" | md5sum | cut -c1-12)
  printf '%-22s ref  %s recb=%-4s %s\n' "$cfg" "$(tail -1 "$O/$cfg-ref.chk")" "$(grep -c '^RECB' "$O/$cfg-ref.txt")" "$ref"
  for c in "${caps[@]}"; do
    local n="$cfg-C$c" h pl
    h=$(grep '^RECB' "$O/$n.txt" | md5sum | cut -c1-12)
    pl=$(grep -m1 '^PLACE ' "$O/$n.txt" | awk '{print $3, $5}')
    local dma; dma=$(grep -m1 '^DMA' "$O/$n.txt" | awk '{print $3 + $4}')
    printf '%-22s %-4s %s recb=%-4s %s %s dma_bytes=%s %s\n' "$n" "$(tail -1 "$O/$n.chk")" \
      "$([ "$h" = "$ref" ] && echo IDENTICAL || echo DIFFERENT)" "$(grep -c '^RECB' "$O/$n.txt")" "$h" "$pl" "$dma" \
      "$([ "$dma" = "$W" ] && echo dma=sched || echo dma!=sched)"
  done
  rm -f "$chk"
}

LIST=()
for i in 0 1 2; do LIST+=("tiny-${NAMES[$i]} tiny tiny_q80 64 $i"); done
LIST+=("tiny-B3 tiny tiny_q80 64 0,1,2")
LIST+=("15M-short stories15M stories15M_q80 $STEPS 1")
LIST+=("15M-B4 stories15M stories15M_q80 $STEPS 0,1,2,3")

for spec in "${LIST[@]}"; do
  name=${spec%% *}
  if [ -n "$ONLY" ] && ! [[ " $ONLY " == *" $name "* ]]; then continue; fi
  config $spec &
done
wait
