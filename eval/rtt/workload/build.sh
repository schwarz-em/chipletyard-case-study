#!/usr/bin/env bash
# Rebuild the round-trip-latency ELFs (sw/llm-bm/bench/d2d_lat.c, one per chip of the 8-chip ring) and check them
# against SHA256SUMS (the "v2" ELFs that ran at every L; raw/L83-v1 used an earlier version, workload/v1/SHA256SUMS,
# whose source was not kept). Flags = sw/llm-bm BENCH_FLAGS + -DIRIS_MAP_N8. Toolchain: env/TOOLCHAIN.md.
#   workload/build.sh [outdir]      (default: workload/build)
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; O="${1:-$H/build}"; RVCC="${RVCC:-riscv64-unknown-elf-gcc}"
SW="$H/../../../sw/llm-bm"
mkdir -p "$O"
for c in 1 2 3 4 5 6 7 8; do
  "$RVCC" -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs -DIRIS_MAP_N8 \
    -I"$SW/include" -DCHIP_ID=$c -DNCHIP=8 "$SW/bench/d2d_lat.c" -o "$O/ucie-lat-c$c.riscv" 2>&1 | grep -v 'RWX permissions' || true
done
(cd "$O" && sha256sum -c "$H/SHA256SUMS")
