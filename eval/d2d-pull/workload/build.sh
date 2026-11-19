#!/usr/bin/env bash
# d2d_pull ELFs (sw/llm-bm/bench/d2d_pull.c, `make MAP=n8 d2d-pull D2D_EXTRA=...`), one per chip of the 8-chip ring.
#
# Which ELF each run used (run name prefix -> variant):
#   link-*      LINK_ONLY    rebuilt here, checked against SHA256SUMS.rebuild (link/)
#   cycle-*     CYCLE_ONLY   cycle-A rebuilt here (cycA/); cycle-B's ELFs do not rebuild from this source (3/8)
#   hops-*      PULL_ONLY              } d2d_pull.c changed after these runs, so these ELFs do not rebuild from
#   sizes-*     PULL_ONLY + SIZES_EXT  } the committed source. The binaries that were in the build directory when
#   owner-*     OWNER_ONLY             } the runs started are committed in elfs/{pull,pullx,owner}/ (SHA256SUMS.elfs).
# Run-time hashes were not recorded; the build-directory timestamps precede each run (see ../PROVENANCE.md).
#   workload/build.sh [outdir]      (default: workload/build). Toolchain: env/TOOLCHAIN.md.
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; O="${1:-$H/build}"
SW="$H/../../../sw/llm-bm"
for v in "link:-DLINK_ONLY" "cycA:-DCYCLE_ONLY"; do
  n=${v%%:*}; f=${v#*:}
  mkdir -p "$O"; make -s -B -C "$SW" MAP=n8 BUILD="$O/$n" D2D_EXTRA="$f" d2d-pull > "$O/build-$n.log" 2>&1 \
    || { cat "$O/build-$n.log"; exit 1; }   # unused-function warnings are expected (each variant runs one test)
  mkdir -p "$O/check/$n"; cp "$O/$n"/bench/d2d_pull-n8-c*.riscv "$O/check/$n/"
done
(cd "$O/check" && sha256sum -c "$H/SHA256SUMS.rebuild")
(cd "$H/elfs" && sha256sum -c "$H/SHA256SUMS.elfs")
