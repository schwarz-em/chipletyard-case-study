# llm-bm builds.
#   make pk      build/pk/llm.riscv       RISC-V, newlib, run under Spike + pk (gate builds)
#   make host    build/host/llm           native x86 (debug convenience, not a gate)
#   make bare MODEL=stories15M [ARGS='"-n","16","-p","1"']
#                build/bare/llm-$(MODEL).riscv   libgloss-htif, blob linked in
#
# Float flags must match the golden build (tools/golden/run_golden.sh):
# -O2, rv64gc, -ffp-contract=off, no -ffast-math.

ROOT     := $(abspath ..)
UP       := $(ROOT)/third_party/llama2.c
BUILD    := build
RVCC     ?= riscv64-unknown-elf-gcc
HOSTCC   ?= /usr/bin/gcc

COMMON   := -O2 -ffp-contract=off -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Iinclude -I$(BUILD)/gen
RVFLAGS  := $(COMMON) -march=rv64gc -mabi=lp64d
SRCS     := src/kernels_ref.c src/model.c src/forward.c src/main.c
HDRS     := $(wildcard include/*.h) $(BUILD)/gen/prompts.h

MODEL    ?= stories15M
BLOB     := $(ROOT)/models/blob/$(MODEL).lbm
ARGS     ?= "-n","16","-p","1"

.PHONY: all pk host bare bench clean
all: pk host

$(BUILD)/gen/encode_prompts: $(ROOT)/tools/encode_prompts.c $(UP)/runq.c
	@mkdir -p $(dir $@)
	$(HOSTCC) -O2 -w -I$(UP) $< -lm -o $@

$(BUILD)/gen/prompts.h: $(BUILD)/gen/encode_prompts $(ROOT)/tools/prompts.tsv $(UP)/tokenizer.bin
	$< $(UP)/tokenizer.bin $(ROOT)/tools/prompts.tsv > $@.tmp && mv $@.tmp $@

pk: $(BUILD)/pk/llm.riscv
$(BUILD)/pk/llm.riscv: $(SRCS) src/platform_hosted.c $(HDRS)
	@mkdir -p $(dir $@)
	$(RVCC) $(RVFLAGS) $(SRCS) src/platform_hosted.c -lm -o $@

host: $(BUILD)/host/llm
$(BUILD)/host/llm: $(SRCS) src/platform_hosted.c $(HDRS)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g $(SRCS) src/platform_hosted.c -lm -o $@

bare: $(BUILD)/bare/llm-$(MODEL).riscv
$(BUILD)/bare/llm-$(MODEL).riscv: $(SRCS) src/platform_bare.c src/blob_incbin.S $(HDRS) $(BLOB) FORCE
	@mkdir -p $(dir $@)
	$(RVCC) $(RVFLAGS) -mcmodel=medany -specs=htif_nano.specs -DLLM_BARE '-DLLM_ARGS=$(ARGS)' \
	  '-DBLOB_PATH="$(BLOB)"' $(SRCS) src/platform_bare.c src/blob_incbin.S -lm -o $@

# Bare-metal hardware checks for the Iris study SoC (plans/M2.md), rv64gcv.
# htif.specs (full newlib), not htif_nano.specs: the shared toolchain's newlib-nano
# faults in __call_exitprocs at exit (load at 0x200, mcause 5) on Spike and RTL alike.
BENCH_FLAGS := -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs
bench: $(BUILD)/bench/bypass_test.riscv $(BUILD)/bench/dma_compare.riscv $(BUILD)/bench/dma_compare_mempress.riscv $(BUILD)/bench/dma_paths.riscv
$(BUILD)/bench/dma_compare_mempress.riscv: bench/dma_compare.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) -DHAVE_MEMPRESS $< -o $@
$(BUILD)/bench/%.riscv: bench/%.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $< -o $@

FORCE:

clean:
	rm -rf $(BUILD)
