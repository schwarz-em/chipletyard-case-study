# Regenerate the paper's data figures into out/ (each script reads committed data by relative path).
PY ?= python3
SCRIPTS := $(filter-out paperstyle.py,$(wildcard *.py))
.PHONY: all
all:
	@mkdir -p out
	@for s in $(SCRIPTS); do echo "$(PY) $$s"; $(PY) $$s || exit 1; done
