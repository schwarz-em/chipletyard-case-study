# moe-balance (paper case study 3). T0: regenerate results/phase4.csv from the UART logs (must equal the
# committed copy), then every moe.* claim and the two paper figures.
PY ?= python3
.PHONY: check figures elfs
check:
	$(PY) scripts/lba_phase3.py --out results/phase4.regen.csv > results/phase4.log
	cmp results/phase4.regen.csv results/phase4.csv && rm results/phase4.regen.csv
	$(PY) scripts/claims.py
	$(PY) ../figures/moe.py
figures:
	$(PY) ../figures/moe.py
	$(PY) scripts/lba_figs.py
# T1: rebuild the 24 ELFs that ran and check their SHA-256 (needs the GCC 16 toolchain, env/TOOLCHAIN.md)
elfs:
	workload/build.sh
