# DLRM on heterogeneous chiplets (paper case study 2).
#   make check      T0: raw F2 logs -> per-run tables -> analytical model -> claims.tsv + figures
#   make workload   T1: rebuild the ELFs and compare with workload/SHA256SUMS (needs the toolchains, env/TOOLCHAIN.md)
#   make images     T1: regenerate the data images (needs third_party/fetch.sh; ~3.1 GB)
PY ?= python3
CFGS := rm1 rm2 rm3
RUNS := results/runs

.PHONY: check runs model claims verify workload images
check: claims verify

runs:
	@mkdir -p $(RUNS)
	@for c in $(CFGS); do \
	  $(PY) scripts/collect_dlrm.py --boom raw/$$c-r3/*/hetD4$${c}r3-boom/uartlog --iris raw/$$c-r3/*/hetD4$${c}r3-iris/uartlog \
	    --name $$c-r3 -o $(RUNS)/$$c-r3 > /dev/null && \
	  $(PY) scripts/collect_dlrm.py --boom raw/$$c-local/*/hetD4$${c}loc-boom/uartlog --name $$c-local -o $(RUNS)/$$c-local > /dev/null \
	  || exit 1; done

model: runs
	$(PY) scripts/dlrm_model.py -o results/model > /dev/null

claims: model
	$(PY) scripts/claims.py

# The regenerated tables and model must equal the ones the paper was written from (results/reference/).
verify: model
	@$(PY) scripts/verify.py

workload:
	workload/build.sh

images:
	third_party/fetch.sh
	@for c in $(CFGS); do $(PY) scripts/dlrm_gen.py --cfg $$c --batch 64 --nbatches 32 --script 32 -o results/images/$$c-b64 || exit 1; done
	cd results/images && sha256sum -c SHA256SUMS
