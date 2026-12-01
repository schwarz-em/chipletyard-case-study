#!/usr/bin/env bash
# Rebuild the simulation-speed ELF (src/sim_speed.c) and check it against SHA256SUMS (the ELF that ran on F2).
# Same ELF on every node and at every L. Flags = sw/llm-bm BENCH_FLAGS. Toolchain: env/TOOLCHAIN.md.
#   workload/build.sh [outdir]      (default: workload/build)
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; O="${1:-$H/build}"; RVCC="${RVCC:-riscv64-unknown-elf-gcc}"
mkdir -p "$O"
"$RVCC" -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
  "$H/../src/sim_speed.c" -o "$O/sim_speed.riscv" 2>&1 | grep -v 'RWX permissions' || true
(cd "$O" && sha256sum -c "$H/SHA256SUMS")
