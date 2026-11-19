# Iris side of the DLRM case study (dlrm/PLAN.md) on llm-bm's Q8_0 kernels.
#   make shm                          build/host/dlrm_fw-shm       (x86, ref kernels; with boom/dlrm_agent-host -s)
#   make script-host                  build/host/dlrm_fw-script    (x86, ref kernels; blocks from iris.img)
#   make script KERNELS=vme IMG=...   build/bare/dlrm_fw-vme-script-<tag>.riscv  (Spike; image linked in)
#   make bare KERNELS=vme             build/bare/dlrm_fw-vme.riscv (F2; iris.img via +loadmem-bin at DATA_BASE)
LLMBM   ?= $(abspath ../../../sw/llm-bm)
HOSTCC  ?= /usr/bin/gcc
COMMON  := -O2 -fno-tree-vectorize -ffp-contract=off -std=gnu11 -Wall -Wextra -Wno-unused-parameter \
           -I. -I../common -I$(LLMBM)/include
LSRCS   := $(LLMBM)/src/kernels_ref.c
PY      ?= python3
MKIMAGE ?= $(abspath ../../../tools/mkimage.py)
RVTOOLS ?=
RVCC    ?= $(if $(RVTOOLS),$(RVTOOLS)/bin/)riscv64-unknown-elf-gcc
DATA_BASE ?= 0x84000000
KERNELS ?= vme
ifeq ($(KERNELS),ref)
KARCH := rv64gc
KSRCS :=
KDEFS :=
else ifeq ($(KERNELS),vme)
KARCH := rv64gcv
KSRCS := $(LLMBM)/src/kernels_rvv.c $(LLMBM)/src/kernels_vme.c
KDEFS := -DKREF_WEAK -DKVME
else
$(error KERNELS must be ref or vme)
endif
comma := ,
DEPS := dlrm_fw.c ../common/dlrm_mbox.h

.PHONY: shm script-host script bare clean
shm: build/host/dlrm_fw-shm
build/host/dlrm_fw-shm: $(DEPS) $(LSRCS)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g dlrm_fw.c $(LSRCS) $(LLMBM)/src/platform_hosted.c -lm -o $@

script-host: build/host/dlrm_fw-script
build/host/dlrm_fw-script: $(DEPS) $(LSRCS)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g -DDLRM_SCRIPT dlrm_fw.c $(LSRCS) $(LLMBM)/src/platform_hosted.c -lm -o $@

# Spike: IMG=<dir>/iris.img (dlrm_gen --script K) linked in as .dataimg at DATA_BASE.
IMG  ?=
TAG  ?= $(notdir $(patsubst %/,%,$(dir $(IMG))))
IASM := build/bare/$(TAG).S
ifneq ($(IMG),)
$(IASM): $(IMG)
	@mkdir -p $(dir $@)
	$(PY) $(MKIMAGE) elf-asm $(abspath $(IMG)) -o $@
endif
script: build/bare/dlrm_fw-$(KERNELS)-script-$(TAG).riscv
build/bare/dlrm_fw-$(KERNELS)-script-$(TAG).riscv: $(DEPS) $(LSRCS) $(KSRCS) $(IASM)
	@mkdir -p $(dir $@)
	$(RVCC) $(COMMON) -march=$(KARCH) -mabi=lp64d $(KDEFS) -mcmodel=medany -specs=htif.specs -DLLM_BARE -DDLRM_SCRIPT \
	  -DDATA_BASE=$(DATA_BASE)UL dlrm_fw.c $(LSRCS) $(KSRCS) $(LLMBM)/src/platform_bare.c $(IASM) -lm \
	  -Wl$(comma)--section-start=.dataimg=$(DATA_BASE) -o $@

bare: build/bare/dlrm_fw-$(KERNELS).riscv
build/bare/dlrm_fw-$(KERNELS).riscv: $(DEPS) $(LSRCS) $(KSRCS)
	@mkdir -p $(dir $@)
	$(RVCC) $(COMMON) -march=$(KARCH) -mabi=lp64d $(KDEFS) -mcmodel=medany -specs=htif.specs -DLLM_BARE \
	  -DDATA_BASE=$(DATA_BASE)UL dlrm_fw.c $(LSRCS) $(KSRCS) $(LLMBM)/src/platform_bare.c -lm -o $@

clean:
	rm -rf build
