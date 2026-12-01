# llm-bm builds.
#   make pk      build/pk/llm.riscv       RISC-V, newlib, run under Spike + pk (gate builds)
#   make host    build/host/llm           native x86 (debug convenience, not a gate)
#   make bare MODEL=stories15M [ARGS='"-n","16","-p","1"']
#                build/bare/llm-$(MODEL).riscv   libgloss-htif (full newlib: newlib-nano faults at exit), blob linked in
#
# The prompt table (tools/prompts.tsv, encoded with upstream's tokenizer) depends
# on the model's vocab size. PROMPT_VOCAB defaults to 32000 (TinyStories), and to
# 512 for MODEL=tiny (tools/make_tiny_model.py, with TOKENIZER=models/tiny_tokenizer.bin).
# Builds for another vocab get their own gen/pk/host dirs (suffix -v<vocab>):
#   make pk PROMPT_VOCAB=512 TOKENIZER=../models/tiny_tokenizer.bin
#
# Float flags must match the golden build (tools/golden/run_golden.sh):
# -O2, rv64gc, -ffp-contract=off, no -ffast-math.

ROOT     := $(abspath ../..)
UP       := $(ROOT)/third_party/llama2.c
# MAP=n8: address map of the N = 8 F2 image (f2_iris_study_16mb_m7n8p3; include/iris_map.h):
# scratchpad 0x4000_0000, D2D window 0x4_0000_0000, chip-ID register 0x4100, TP up to 8.
# MESH=1 (MAP=n8, TP >= 6 even): 2 x TP/2 mesh routing instead of the ring (include/d2d.h).
# Each map/topology builds into its own tree (build-n8, build-n8-mesh); default: D1.
MAP      ?=
MESH     ?=
ifneq ($(filter-out n8,$(MAP)),)
$(error MAP must be empty (D1) or n8)
endif
ifneq ($(and $(MESH),$(if $(filter n8,$(MAP)),,x)),)
$(error MESH=1 needs MAP=n8)
endif
MAPDEFS  := $(if $(filter n8,$(MAP)),-DIRIS_MAP_N8,) $(if $(MESH),-DD2D_MESH,)
SPAD_BASE_HEX := $(if $(filter n8,$(MAP)),0x40000000,0x580000000)
BUILD    := build$(if $(MAP),-$(MAP),)$(if $(MESH),-mesh,)
RVCC     ?= riscv64-unknown-elf-gcc
HOSTCC   ?= /usr/bin/gcc

MODEL    ?= stories15M
ifeq ($(MODEL),tiny)
PROMPT_VOCAB ?= 512
TOKENIZER    ?= $(ROOT)/models/tiny_tokenizer.bin
else
PROMPT_VOCAB ?= 32000
TOKENIZER    ?= $(UP)/tokenizer.bin
endif
VSUF     := $(if $(filter 32000,$(PROMPT_VOCAB)),,-v$(PROMPT_VOCAB))
GEN      := $(BUILD)/gen$(VSUF)

# KERNELS: ref (scalar reference, bit-exact with upstream: the M0 gate),
#          rvv (Saturn RVV kernels), vme (RVV + VME/OPU for B >= 2). plans/M3.md.
# In rvv/vme builds the reference kernels are weak and overridden one by one.
KERNELS  ?= ref
KSUF     := $(if $(filter ref,$(KERNELS)),,-$(KERNELS))
COMMON   := -O2 -ffp-contract=off -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Iinclude -I$(GEN) $(MAPDEFS)
ifeq ($(KERNELS),ref)
KARCH    := rv64gc
KSRCS    :=
else ifeq ($(KERNELS),rvv)
KARCH    := rv64gcv
KSRCS    := src/kernels_rvv.c
else ifeq ($(KERNELS),vme)
KARCH    := rv64gcv
KSRCS    := src/kernels_rvv.c src/kernels_vme.c
else
$(error KERNELS must be ref, rvv or vme)
endif
KDEFS    := $(if $(KSRCS),-DKREF_WEAK,) $(if $(filter vme,$(KERNELS)),-DKVME,)
# PAR=2: bare builds split matmul/attention across Shuttle harts 0 and 1 (plans/M3.md K4).
# Only for two-Shuttle configs: the study config (1 Shuttle) has the Rocket tile as hart 1.
PAR      ?= 1
KDEFS    += $(if $(filter 2,$(PAR)),-DLLM_PAR,)
# STAGE=memcpy|mempress|sync: weight staging through the TCM (plans/M4.md S3;
# bare, BLOBV=2, PAR=1). SPAD_MIB sets the scratchpad size (default 8).
STAGE    ?=
STAGE_ID := $(if $(filter memcpy,$(STAGE)),1,$(if $(filter mempress,$(STAGE)),2,$(if $(filter sync,$(STAGE)),3,)))
KDEFS    += $(if $(STAGE_ID),-DLLM_STAGE=$(STAGE_ID),) $(if $(SPAD_MIB),'-DSPAD_BYTES=($(SPAD_MIB)u<<20)',)
# EXTRA: appended last (e.g. EXTRA=-ffp-contract=fast for the --check negative test).
RVFLAGS  := $(COMMON) -march=$(KARCH) -mabi=lp64d $(KDEFS) $(EXTRA)
SRCS     := src/kernels_ref.c $(KSRCS) src/model.c src/forward.c src/main.c src/check.c src/par.c src/stage.c src/stage_direct.c src/place.c src/tp.c
HDRS     := $(wildcard include/*.h) $(GEN)/prompts.h

# BLOBV=2: blob v2 (tools/pack_blob.py --packed, models/blob/<model>.lbm2): matmul
# weights pre-packed for the RVV/VME kernels (plans/M4.md S1); bare ELFs get -v2.
BLOBV    ?= 1
# TP=<N> CHIP=<k> (plans/M5.md): bare ELF for chip k (1..N) of an N-way split: its own
# shard blob (models/blob/<model>-tp<N>-r<k-1>.lbm[2], tools/pack_blob.py --tp) and the
# UCIe backend of src/tp.c. Hosted builds take -T/-R/-M at run time instead.
TP       ?=
CHIP     ?= 1
BLOBX    := lbm$(if $(filter 2,$(BLOBV)),2,)
RANK     := $(word $(CHIP),0 1 2 3 4 5 6 7)
ifeq ($(TP),)
BLOB     := $(ROOT)/models/blob/$(MODEL).$(BLOBX)
TSUF     :=
else
BLOB     := $(ROOT)/models/blob/$(MODEL)-tp$(TP)-r$(RANK).$(BLOBX)
TSUF     := -tp$(TP)c$(CHIP)
RVFLAGS  +=-DTP_D2D -DNCHIP=$(TP) -DCHIP_ID=$(CHIP)
endif
BSUF     := $(if $(filter 2,$(BLOBV)),-v2,)$(if $(STAGE),-$(STAGE),)$(TSUF)
ARGS     ?= "-n","16","-p","1"
# CHECK=<check blob> links tools/golden/pack_check.py output into the bare build (--check).
CHECK    ?=
CHECKDEF := $(if $(CHECK),'-DCHECK_PATH="$(abspath $(CHECK))"',)

.PHONY: all pk host bare bench d2d clean tpblobs noc_probes gptoss-host gptoss-bare gptoss-model-host gptoss-model-bare
all: pk host

# TP shard blobs: make tpblobs MODEL=<m> TP=<N> [BLOBV=2]
PY       ?= python3
Q8_tiny       := $(ROOT)/models/q8/tiny_q80.bin
Q8_stories15M := $(ROOT)/models/q8/stories15M_q80.bin
Q8_stories42M := $(ROOT)/models/q8/stories42M_q80_gs32.bin
TPRANKS  := $(if $(TP),$(wordlist 1,$(TP),0 1 2 3 4 5 6 7),)
# Shards are zero-padded to one size so every chip's ELF loads in the same time
# (src/tp.c: a peer must have programmed its router before our first remote write).
tpblobs: $(foreach r,$(TPRANKS),$(ROOT)/models/blob/$(MODEL)-tp$(TP)-r$(r).$(BLOBX))
	@m=$$(stat -c %s $^ | sort -n | tail -1); for f in $^; do truncate -s $$m $$f; done
$(ROOT)/models/blob/$(MODEL)-tp$(TP)-r%.$(BLOBX): $(ROOT)/tools/pack_blob.py $(Q8_$(MODEL))
	$(PY) $< $(if $(filter 2,$(BLOBV)),--packed,) --tp $(TP) --rank $* $(Q8_$(MODEL)) $@

$(BUILD)/encode_prompts: $(ROOT)/tools/encode_prompts.c $(UP)/runq.c
	@mkdir -p $(dir $@)
	$(HOSTCC) -O2 -w -I$(UP) $< -lm -o $@

$(GEN)/prompts.h: $(BUILD)/encode_prompts $(ROOT)/tools/prompts.tsv $(TOKENIZER)
	@mkdir -p $(dir $@)
	$< $(TOKENIZER) $(ROOT)/tools/prompts.tsv $(PROMPT_VOCAB) > $@.tmp && mv $@.tmp $@

pk: $(BUILD)/pk$(VSUF)$(KSUF)/llm.riscv
$(BUILD)/pk$(VSUF)$(KSUF)/llm.riscv: $(SRCS) src/platform_hosted.c $(HDRS)
	@mkdir -p $(dir $@)
	$(RVCC) $(RVFLAGS) $(SRCS) src/platform_hosted.c -lm -o $@

host: $(BUILD)/host$(VSUF)/llm
$(BUILD)/host$(VSUF)/llm: $(SRCS) src/platform_hosted.c $(HDRS)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g $(SRCS) src/platform_hosted.c -lm -o $@

PSUF     := $(if $(filter 2,$(PAR)),-par2,)
bare: $(BUILD)/bare/llm-$(MODEL)$(KSUF)$(PSUF)$(BSUF).riscv
$(BUILD)/bare/llm-$(MODEL)$(KSUF)$(PSUF)$(BSUF).riscv: $(SRCS) src/platform_bare.c src/blob_incbin.S $(HDRS) $(BLOB) FORCE
	@mkdir -p $(dir $@)
	$(RVCC) $(RVFLAGS) -mcmodel=medany -specs=htif.specs -DLLM_BARE '-DLLM_ARGS=$(ARGS)' \
	  '-DBLOB_PATH="$(BLOB)"' $(CHECKDEF) $(SRCS) src/platform_bare.c src/blob_incbin.S -lm -o $@

# Bare-metal hardware checks for the Iris study SoC (plans/M2.md), rv64gcv.
# htif.specs (full newlib), not htif_nano.specs: the shared toolchain's newlib-nano
# faults in __call_exitprocs at exit (load at 0x200, mcause 5) on Spike and RTL alike.
# GPT-OSS one-layer binary (plans/M6.md). Host: reference kernels, image from argv.
GOS_SRCS := src/gptoss.c src/gptoss_main.c src/stage_gos.c src/stage_direct.c src/place.c src/tp.c
# tp.c RX area for gptoss (plans/M6.md D6): 512 KiB; bare builds put it at the top of
# the scratchpad and placement keeps out of it. RING=1: ring collectives (N = 4).
# MAP=n8: tp.c keeps 8 KiB of flags (NMAX 8), so the data area is 504 KiB.
GOS_TPDEFS := '-DTP_DATA_BYTES=($(if $(filter n8,$(MAP)),504u,508u)*1024u)' $(if $(RING),-DTP_RING -DTP_RING_READY,)
GOS_TPRX   = $(shell printf 0x%x $$(($(SPAD_BASE_HEX) + ($(or $(SPAD_MIB),8) << 20) - 0x80000)))
GOS_TPBARE = $(if $(TP),-DTP_SPAD_RESERVE=0x80000u -DTP_RX=$(GOS_TPRX)UL,)
gptoss-host: $(BUILD)/host/gptoss$(if $(RING),-ring,)
$(BUILD)/host/gptoss$(if $(RING),-ring,): $(GOS_SRCS) src/kernels_ref.c src/platform_hosted.c $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g $(GOS_TPDEFS) $(GOS_SRCS) src/kernels_ref.c src/platform_hosted.c -lm -o $@

# Bare gptoss (KERNELS=vme, optionally STAGE=memcpy|mempress). The data image
# (tools/mkimage.py of a .gos) sits at DATA_BASE; GOS_IMG=<.img> links it into
# the ELF as its own segment (Spike, TSI); without GOS_IMG it is loaded separately.
DATA_BASE ?= 0x84000000
GOS_OUT  ?= $(BUILD)/bare/gptoss$(KSUF)$(if $(STAGE),-$(STAGE),).riscv
GOS_ASM  := $(if $(GOS_IMG),$(BUILD)/gosimg/$(notdir $(GOS_IMG)).S,)
$(BUILD)/gosimg/%.S: FORCE
	@mkdir -p $(dir $@)
	$(PY) $(ROOT)/tools/mkimage.py elf-asm $(abspath $(GOS_IMG)) -o $@
gptoss-bare: $(GOS_ASM) $(GOS_SRCS) src/platform_bare.c src/kernels_ref.c $(KSRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $(GOS_OUT))
	$(RVCC) $(RVFLAGS) $(GOS_TPDEFS) $(GOS_TPBARE) -mcmodel=medany -specs=htif.specs -DLLM_BARE -DDATA_BASE=$(DATA_BASE) '-DLLM_ARGS=$(ARGS)' \
	  $(GOS_SRCS) src/platform_bare.c src/kernels_ref.c $(KSRCS) $(GOS_ASM) -lm \
	  $(if $(GOS_ASM),-Wl$(comma)--section-start=.dataimg=$(DATA_BASE),) -o $(GOS_OUT)
comma := ,

# Whole-model GPT-OSS (plans/M7.md W1/W3): src/gptoss_model.c on a per-chip container
# (tools/pack_gptoss_model.py, then tools/mkimage.py image; loaded at DATA_BASE).
# No STAGE (the copy engine is per layer); TP=N CHIP=k RING=1 as gptoss-bare.
#   make gptoss-model-host [RING=1] [MAP=n8]       build/host/gptoss_model[-ring]
#   make gptoss-model-bare KERNELS=vme TP=8 CHIP=k RING=1 MAP=n8 [GOSM_OUT=...] ARGS='"-b","1","-n","4"'
GOSM_SRCS := src/gptoss.c src/gptoss_model.c src/stage_gos.c src/stage_direct.c src/place.c src/tp.c
gptoss-model-host: $(BUILD)/host/gptoss_model$(if $(RING),-ring,)
$(BUILD)/host/gptoss_model$(if $(RING),-ring,): $(GOSM_SRCS) src/kernels_ref.c src/platform_hosted.c $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) -g $(GOS_TPDEFS) $(GOSM_SRCS) src/kernels_ref.c src/platform_hosted.c -lm -o $@
GOSM_OUT ?= $(BUILD)/bare/gptoss_model$(KSUF)$(TSUF).riscv
gptoss-model-bare: $(GOSM_SRCS) src/platform_bare.c src/kernels_ref.c $(KSRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $(GOSM_OUT))
	$(RVCC) $(RVFLAGS) $(GOS_TPDEFS) $(GOS_TPBARE) -mcmodel=medany -specs=htif.specs -DLLM_BARE -DDATA_BASE=$(DATA_BASE) '-DLLM_ARGS=$(ARGS)' \
	  $(GOSM_SRCS) src/platform_bare.c src/kernels_ref.c $(KSRCS) -lm -o $(GOSM_OUT)

BENCH_FLAGS := -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs $(MAPDEFS)
# Two variants (the copy engine's hart and tile differ):
#   <name>.riscv        study config: 1 Shuttle, Rocket = hart 1, mempress only, one TCM
#   <name>-iris2.riscv  two-Shuttle Iris configs (IrisStudyNoCRTLConfig, IrisStudyXbar16RTLConfig):
#                       Rocket = hart 2 with Saturn DMA and mempress, two TCMs
BENCH_STUDY := -DDMA_HART=1 -DHAVE_MEMPRESS
BENCH_IRIS2 := -DDMA_HART=2 -DHAVE_SATURN_DMA -DHAVE_TCM1
bench: $(foreach t,bypass_test dma_compare dma_paths,$(BUILD)/bench/$(t).riscv $(BUILD)/bench/$(t)-iris2.riscv)
$(BUILD)/bench/bypass_test.riscv: bench/bypass_test.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $(BENCH_STUDY) $< -o $@
$(BUILD)/bench/bypass_test-iris2.riscv: bench/bypass_test.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $(BENCH_IRIS2) -DUSE_SATURN_DMA $< -o $@
$(BUILD)/bench/%-iris2.riscv: bench/%.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $(BENCH_IRIS2) -DHAVE_MEMPRESS $< -o $@
$(BUILD)/bench/%.riscv: bench/%.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $(BENCH_STUDY) $< -o $@

# NoC investigation (plans/NOC-investigation.md): one ELF per probe, run in parallel by
# bench/run_noc_probe.sh. noc_probe-<probe>-iris2.riscv, <probe> in NOC_PROBES.
NOC_PROBES := size_tcm0 size_tcm1 sat_spad sat_tcm0 sat_tcm1
noc_probes: $(foreach p,$(NOC_PROBES),$(BUILD)/bench/noc_probe-$(p)-iris2.riscv)
$(BUILD)/bench/noc_probe-%-iris2.riscv: bench/noc_probe.c
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) $(BENCH_IRIS2) -DHAVE_MEMPRESS -DPROBE_$* $< -o $@

# M5 gate 0: d2d_bench-n<N>-c<chip>.riscv (one ELF per chip). D2D_EXTRA=-DREPS=200 -DROUNDS=10000 for FPGA.
$(BUILD)/bench/d2d_bench-n%.riscv: bench/d2d_bench.c include/d2d.h
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) -ffp-contract=off -Iinclude $(BENCH_STUDY) $(D2D_EXTRA) \
	  -DNCHIP=$(word 1,$(subst -c, ,$*)) -DCHIP_ID=$(word 2,$(subst -c, ,$*)) $< -o $@
d2d: $(foreach n,$(if $(filter n8,$(MAP)),$(if $(MESH),8,4 8),2 3),$(foreach c,$(shell seq 1 $(n)),$(BUILD)/bench/d2d_bench-n$(n)-c$(c).riscv))

# Remote bulk reads (pull) over UCIe, N = 8 ring (MAP=n8 only): d2d_pull-n8-c<chip>.riscv.
$(BUILD)/bench/d2d_pull-n%.riscv: bench/d2d_pull.c include/d2d.h
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) -ffp-contract=off -Iinclude $(BENCH_STUDY) $(D2D_EXTRA) \
	  -DNCHIP=$(word 1,$(subst -c, ,$*)) -DCHIP_ID=$(word 2,$(subst -c, ,$*)) $< -o $@
d2d-pull: $(if $(filter n8,$(MAP)),$(foreach c,1 2 3 4 5 6 7 8,$(BUILD)/bench/d2d_pull-n8-c$(c).riscv))
	@$(if $(filter n8,$(MAP)),true,echo "d2d-pull needs MAP=n8" >&2; exit 1)

# d2d_pull startup-hang micro repro (2 chips, metasim): d2d_hangrepro-m<MODE>-c<chip>.riscv.
$(BUILD)/bench/d2d_hangrepro-m%.riscv: bench/d2d_hangrepro.c include/d2d.h
	@mkdir -p $(dir $@)
	$(RVCC) $(BENCH_FLAGS) -Iinclude $(BENCH_STUDY) $(D2D_EXTRA) \
	  -DNCHIP=2 -DMODE=$(word 1,$(subst -c, ,$*)) -DCHIP_ID=$(word 2,$(subst -c, ,$*)) $< -o $@
d2d-hangrepro: $(foreach m,1 2 3 4 5,$(foreach c,1 2,$(BUILD)/bench/d2d_hangrepro-m$(m)-c$(c).riscv))

# M3 gate 4 kernel rates (bare, VME), for RTL / FPGA. KRATES_PAR=-DLLM_PAR adds the
# two-hart split measurements (two-Shuttle Iris configs only: in the study config
# hart 1 is the Rocket tile, which has no vector unit).
KRATES_SRCS := bench/kernel_rates.c src/kernels_ref.c src/kernels_rvv.c src/kernels_vme.c src/par.c
$(BUILD)/bench/kernel_rates.riscv: $(KRATES_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -DKREF_WEAK $(KRATES_PAR) -Iinclude -Isrc -I$(GEN) $(KRATES_SRCS) -lm -o $@

# LBA Phase 0 (plans/LBA.md): GQA-shared paged attention vs k_attention. AGQA_EXTRA adds
# flags, e.g. -DNO_REF (RTL timing) or '-DTLIST=512' -DTMAX=512.
AGQA_SRCS := bench/attn_gqa_bench.c src/attn_gqa.c src/kernels_ref.c src/kernels_rvv.c
$(BUILD)/bench/attn_gqa_bench$(AGQA_TAG).riscv: $(AGQA_SRCS) include/attn_gqa.h $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKREF_WEAK $(AGQA_EXTRA) -Iinclude -Isrc -I$(GEN) $(AGQA_SRCS) -lm -o $@

# LBA Phase 0 (plans/LBA.md rev 4): one GPT-OSS-20B expert at the real shape.
# EXPR_TAG/EXPR_EXTRA: e.g. EXPR_TAG=-spike EXPR_EXTRA="-DSPIKE -DSMALL".
EXPR_SRCS := bench/expert_rate.c src/kernels_ref.c src/kernels_rvv.c src/kernels_vme.c
$(BUILD)/bench/expert_rate$(EXPR_TAG).riscv: $(EXPR_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -DKREF_WEAK $(EXPR_EXTRA) -Iinclude -Isrc -I$(GEN) $(EXPR_SRCS) -lm -o $@

# LBA Phase 2 (plans/LBA.md): moe_bal-<tag>-c<chip>.riscv. MBAL_PLANS: plan header (from
# tools/perfmodel/lba.py export or pack_lba.py --small) in MBAL_PLANDIR; MBAL_N chips;
# MBAL_EXTRA e.g. -DSPIKE -DLBA_IMG_FILE=<img> -DPLAN_MASK=1 for Spike.
MBAL_SRCS := bench/moe_bal.c src/kernels_ref.c src/kernels_rvv.c src/kernels_vme.c
MBAL_N ?= 8
$(BUILD)/bench/moe_bal$(MBAL_TAG)-c%.riscv: $(MBAL_SRCS) include/lba_img.h include/d2d.h $(wildcard src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -Wall -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs $(MAPDEFS) \
	  -DLLM_BARE -DKVME -DKREF_WEAK -DDMA_HART=1 -DHAVE_MEMPRESS -DNCHIP=$(MBAL_N) -DCHIP_ID=$* \
	  -DLBA_PLANS='"$(MBAL_PLANS)"' -I$(MBAL_PLANDIR) $(MBAL_EXTRA) -Iinclude -Isrc -I$(GEN) $(MBAL_SRCS) -lm -o $@

# Profiling variants (timing only, wrong results): kernel_rates-prof<k>.riscv with
# -DVME_PROFILE=<k> (see kernels_vme.c) and -DGEMV_PROFILE.
$(BUILD)/bench/kernel_rates-prof%.riscv: $(KRATES_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -DKREF_WEAK -DVME_PROFILE=$* -DGEMV_PROFILE -Iinclude -Isrc -I$(GEN) $(KRATES_SRCS) -lm -o $@

# Lean matmul bench (RTL iteration): mm_bench.riscv, and mm_bench-prof<k>.riscv
# with -DVME_PROFILE=<k> (see kernels_vme.c).
MMB_SRCS := bench/mm_bench.c src/kernels_ref.c src/kernels_rvv.c src/kernels_vme.c src/par.c
MMB_CC = $(RVCC) $(MMB_EXTRA) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -DKREF_WEAK -Iinclude -Isrc -I$(GEN)
$(BUILD)/bench/mm_bench.riscv: $(MMB_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(MMB_CC) $(MMB_SRCS) -lm -o $@
$(BUILD)/bench/mm_bench-prof%.riscv: $(MMB_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(MMB_CC) -DVME_PROFILE=$* '-DVARIANT="prof$*"' $(MMB_SRCS) -lm -o $@

# Unit tests (plans/M3.md gate 1), run on upstream Spike with VME:
#   make test SPIKE=<spike with the VME extension>
SPIKE    ?= spike
PK       ?= $(dir $(shell which spike))../riscv64-unknown-elf/bin/pk
TESTISA  := rv64gcv_zicntr_zihpm_zvl256b_zvt32t_zvt8e_zvti8i32mm_zvtofp8fmm
TESTSRCS := src/kernels_rvv.c src/kernels_vme.c
$(BUILD)/test/kernels_ref_renamed.o: src/kernels_ref.c test/ref_rename.h include/kernels.h
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -ffp-contract=off -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -Iinclude \
	  -include test/ref_rename.h -c $< -o $@
$(BUILD)/test/test_kernels.riscv: test/test_kernels.c $(TESTSRCS) $(BUILD)/test/kernels_ref_renamed.o $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -Iinclude -Isrc test/test_kernels.c $(TESTSRCS) $(BUILD)/test/kernels_ref_renamed.o -lm -o $@
# Gate 1: bare (VME needs M-mode) on upstream Spike with VME.
.PHONY: test-kernels
test-kernels: $(BUILD)/test/test_kernels.riscv
	$(SPIKE) --isa=$(TESTISA) $<

.PHONY: test
test: $(BUILD)/test/test_vexp.riscv
	$(SPIKE) --isa=$(TESTISA) $(PK) $<
$(BUILD)/test/%.riscv: test/%.c src/kernels_rvv.c
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -march=rv64gcv -mabi=lp64d -Iinclude -I$(GEN) $< -lm -o $@

# M6 S1: split-along-n matmul bit-exactness (VME/RVV on Spike; reference on the host).
$(BUILD)/test/test_split.riscv: test/test_split.c $(TESTSRCS) src/kernels_ref.c src/place.c $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(RVCC) -O2 -std=gnu11 -march=rv64gcv -mabi=lp64d -mcmodel=medany -specs=htif.specs \
	  -DLLM_BARE -DKVME -DKREF_WEAK -Iinclude -Isrc test/test_split.c $(TESTSRCS) src/kernels_ref.c src/place.c -lm -o $@
$(BUILD)/test/test_split-host: test/test_split.c src/kernels_ref.c src/place.c src/stage_direct.c $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(HOSTCC) $(COMMON) test/test_split.c src/kernels_ref.c src/place.c src/stage_direct.c -lm -o $@
.PHONY: test-split
test-split: $(BUILD)/test/test_split.riscv $(BUILD)/test/test_split-host
	$(BUILD)/test/test_split-host
	$(SPIKE) --isa=$(TESTISA) $<

FORCE:

clean:
	rm -rf $(BUILD)

# M4 S0: lean attention bench (RTL iteration).
ATB_SRCS := bench/attn_bench.c src/kernels_ref.c src/kernels_rvv.c src/kernels_vme.c src/par.c
$(BUILD)/bench/attn_bench.riscv: $(ATB_SRCS) $(wildcard include/*.h src/*.h)
	@mkdir -p $(dir $@)
	$(MMB_CC) $(ATB_SRCS) -lm -o $@
