#!/usr/bin/env bash
# Rebuild the DLRM workload ELFs into workload/build/ and compare them with the ones that ran (SHA256SUMS).
#   Iris firmware: riscv64-unknown-elf-gcc 16.1 (env/TOOLCHAIN.md) + sw/llm-bm's RVV/VME kernels.
#   BOOM agent:    riscv64-unknown-linux-gnu-gcc 13.2 (Chipyard conda), static rv64gc, no vector instructions.
# Override the compilers with RVCC=... and LINUXCC=... .
#
# dlrm_agent-rv64.r3 (the agent of the final BOOM + accelerator runs) cannot be rebuilt: its source was
# superseded in place by the v3 agent (dlrm_agent-rv64.local), which adds the row-major BOOM-alone kernel.
# The two binaries differ only in main(), where the BOOM-alone setup/kernel are inlined; the ELF that ran is
# committed as workload/bin/dlrm_agent-rv64.r3. See README.md, "Known gaps".
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(dirname "$H")"; O="$H/workload/build"
RVCC=${RVCC:-riscv64-unknown-elf-gcc}
LINUXCC=${LINUXCC:-riscv64-unknown-linux-gnu-gcc}
LINUXOBJDUMP=${LINUXOBJDUMP:-${LINUXCC%gcc}objdump}
mkdir -p "$O"
rm -rf "$O/iris" && cp -a "$H/src/iris" "$O/iris" && mkdir -p "$O/common" && cp "$H/src/common/"* "$O/common/"
make -s -C "$O/iris" bare KERNELS=vme RVCC="$RVCC" LLMBM="$R/sw/llm-bm" 2>&1 | grep -v RWX || true
cp "$O/iris/build/bare/dlrm_fw-vme.riscv" "$O/dlrm_fw-vme.riscv"
(cd "$H/src/boom" && "$LINUXCC" -O2 -ffp-contract=off -fno-tree-vectorize -Wall -I../common -I"$R/sw/llm-bm/include" \
   -static -march=rv64gc -mabi=lp64d dlrm_agent.c "$R/sw/llm-bm/src/kernels_ref.c" -o "$O/dlrm_agent-rv64.local" -lm)
"$LINUXCC" -O2 -static -march=rv64gc -mabi=lp64d "$H/src/boom/rdcycle.c" -o "$O/rdcycle"   # FireMarshal overlay /rdcycle
for f in dlrm_agent-rv64.local rdcycle; do
  n=$("$LINUXOBJDUMP" -d "$O/$f" | grep -c vset || true)
  [ "$n" = 0 ] || { echo "$f has $n vset instructions: wrong toolchain (MegaBOOM has no RVV)"; exit 1; }
done
cd "$O"
grep -v '\.r3$' "$H/workload/SHA256SUMS" | sha256sum -c -
