# T0: regenerate the evaluation claims from the committed raw data (see README.md), and the two figures.
#   make check        claims into */results/claims.tsv, then figures/out/{rtt-latency,sim-speed}.pdf
#   make elfs         T1: rebuild the benchmark ELFs and check them against the ones that ran (RISC-V toolchain)
PY ?= python3
.PHONY: check elfs
check:
	$(PY) sim-speed/scripts/parse_speed.py
	$(PY) rtt/scripts/parse_rtt.py
	$(PY) ucie-link-model/scripts/parse_link_model.py
	$(PY) d2d-pull/scripts/parse_pull.py
	$(PY) ../figures/eval.py
	printf '# figures/eval.py\neval.rtt.figure\tfigures/out/rtt-latency.pdf\neval.speed.figure\tfigures/out/sim-speed.pdf\n' > results/claims.tsv
elfs:
	sim-speed/workload/build.sh
	rtt/workload/build.sh
	d2d-pull/workload/build.sh
