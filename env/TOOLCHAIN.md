# Toolchain

The workload ELFs in every `workload/SHA256SUMS` were built with:

- `riscv64-unknown-elf-gcc` 16.1.0 (build g6afcc4f6d), newlib with libgloss-htif (`-specs=htif.specs`).
  GCC 16 is required: it emits the RVV 1.0 and VME/OPU instructions the kernels use, and an older compiler
  produces different (and for VME, failing) binaries.
- Linux user programs for the MegaBOOM chiplet (`dlrm-hetero/`): Chipyard's conda `riscv64-unknown-linux-gnu-gcc`
  13.2. GCC 16's glibc enables RVV, which MegaBOOM does not implement.
- Spike: riscv-isa-sim `f90d5af` (upstream; the VME extension is upstream), used by the host-side checks.

Put the toolchain on `PATH` (`RVCC=...` overrides the compiler in `sw/llm-bm/Makefile`), then e.g.
`gptoss-e2e/workload/build.sh` rebuilds the eight ELFs and checks them against `SHA256SUMS`.
