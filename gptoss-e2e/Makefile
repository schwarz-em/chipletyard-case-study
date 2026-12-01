# T0: regenerate results/ from raw/ and write results/claims.tsv (CLAIMS.md gos.*).
# T1: `make workload` rebuilds the eight ELFs and checks them against workload/SHA256SUMS.
PY ?= python3

.PHONY: check workload
check:
	$(PY) scripts/parse_e2e.py
	$(PY) scripts/parse_e2e.py --raw raw/chat1-q32 --out results-q32
	$(PY) scripts/claims.py
	cd raw/chat1 && sha256sum --quiet -c SHA256SUMS
	cd raw/chat1-q32 && sha256sum --quiet -c SHA256SUMS
workload:
	workload/build.sh
