# Software

`llm-bm/` holds the bare-metal software that ran on the study chiplets, in the same source state that built the ELFs in each study's `workload/SHA256SUMS`. Each study's `workload/build.sh` rebuilds its ELFs from here and checks them bit for bit.

## Reusable parts

These are the parts meant for public release.

| Part | Files | What it is |
|---|---|---|
| D2D / router API | `include/d2d.h`, `include/iris_map.h` | Programs this chip's ID and routing table. Covers remote load/store windows, ring and 2-D mesh routes on up to 8 chips, flags (store-remote / poll-local), and barriers |
| Collectives | `include/tp.h`, `src/tp.c` | Ring all-reduce, all-gather and argmax over UCIe remote stores. A hosted backend (N processes over shared memory) implements the same protocol for host checks |
| Bulk copies | `include/stage*.h`, `src/stage*.c`, `bench/d2d_pull.c` | Copy-engine (mempress) pulls driven by the Rocket hart, double-buffered into the TCM |
| int8 kernels | `include/kernels.h`, `src/kernels_{ref,rvv,vme}.c`, `include/vme.h` | Q8_0 matmul, attention and element-wise ops in three versions: a scalar reference, Saturn RVV, and Saturn + OPU (VME) outer products. The RVV and VME versions are bit-exact with the reference |
| GPT-OSS-20B port | `src/gptoss*.c`, `include/gptoss*.h`, `src/attn_gqa.c` | Whole-model tensor-parallel decode. Includes GQA attention with sinks and a sliding window, the MoE router and experts, and a sharded classifier with ring argmax |
| MoE balancing executor | `bench/moe_bal.c` | Runs per-step offload plans: row and token splits, with a helper pulling expert weights over D2D |

Build targets used by the paper:

| Target | Study |
|---|---|
| `make gptoss-model-bare MAP=n8 KERNELS=vme ...` | `gptoss-e2e/workload/build.sh` |
| `make` MoE balancing bench targets | `moe-balance/workload/` |
| `make d2d-pull MAP=n8` | `eval/d2d-pull/` |

The DLRM firmware (`dlrm-hetero/src/iris`) links against the kernels from here.

## Not yet cleaned up

- **Old llama2.c path.** `src/{model,forward,main,place,...}.c` and the default `make pk|host|bare` targets are the original TinyStories port. The paper doesn't use them; they are kept because the GPT-OSS path shares their headers.
- **Comments cite missing plans.** Comments refer to development plans (`plans/M5.md` and others) that aren't in this repository.
- **Diagnostic benches.** Several files in `bench/` are diagnostics from bring-up.

A tidied public library (the D2D API, collectives and kernels as a standalone package with examples) is planned. It will keep this tree as the reference that reproduces the paper's binaries.
