# T0: regenerate every claim from committed data, then compare with the paper (CLAIMS.md).
STUDIES := eval gptoss-e2e dlrm-hetero moe-balance
PY ?= python3

.PHONY: check claims figures $(STUDIES)
check: claims
	$(PY) tools/check_claims.py
claims: $(STUDIES)
$(STUDIES):
	$(MAKE) -C $@ check PY=$(PY)
figures:
	$(MAKE) -C figures PY=$(PY)
