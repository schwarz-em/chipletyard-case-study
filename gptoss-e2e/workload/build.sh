#!/usr/bin/env bash
# Rebuild the eight GPT-OSS-20B workload ELFs (model-c<k>.riscv runs on FireSim node k-1) from sw/llm-bm
# and check them against SHA256SUMS: they must be bit-identical to the binaries that ran on F2.
#
#   gptoss-e2e/workload/build.sh [OUT=<dir>]      (default: gptoss-e2e/workload/build)
#
# Needs riscv64-unknown-elf-gcc 16.1.0 on PATH (env/TOOLCHAIN.md); RVCC=... overrides it.
# Each chip's image (models/gpt-oss/gos/20b-chat1-tp8-r<k-1>.img) is loaded at host offset 0x04000000
# (target 0x84000000) by +loadmem-bin; build those with models/gpt-oss/README.md.
set -eo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$H/../.." && pwd)"
O="${OUT:-$H/build}"
STEPS=40 MODE=0                                   # 40 decode steps, free-running greedy
ARGS="\"-b\",\"1\",\"-n\",\"$STEPS\",\"-f\",\"$MODE\""
mkdir -p "$O"
for c in 1 2 3 4 5 6 7 8; do
  make -s -C "$ROOT/sw/llm-bm" gptoss-model-bare MAP=n8 KERNELS=vme DATA_BASE=0x84000000 TP=8 CHIP=$c RING=1 \
    BUILD="$O/tmp" EXTRA="-DQUANT_SCALAR_ABSMAX " GOSM_OUT="$O/model-c$c.riscv" ARGS="$ARGS" ${RVCC:+RVCC=$RVCC} \
    2>&1 | grep -v RWX || true
done
rm -rf "$O/tmp"
# The binaries must not contain a live vfmv.f.s (it hangs hart 0 on the original N8P3 image).
python3 -I "$H/check_vfmv.py" "$O"/model-c*.riscv
cd "$O"
grep 'model-c.\.riscv' "$H/SHA256SUMS" | sha256sum -c -
echo "all 8 ELFs match workload/SHA256SUMS"
