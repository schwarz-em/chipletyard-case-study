# Provenance

Imported 2026-11-18 from the development tree `hetero-study/dlrm/`, which was not under version control
(snapshot dated 2026-11-15), and from `chipletyard-case-study` (`sram-vs-bw-study/`) for the patch and FireMarshal
helper. Paths on the left are relative to this directory.

| Here | From | Changes |
|---|---|---|
| `src/boom/dlrm_agent.c`, `imgcheck.c` | `hetero-study/dlrm/boom/` | none (v3 agent source, 2026-11-14 12:19) |
| `src/boom/rdcycle.c` | `sram-vs-bw-study/hetero-boom/marshal/src/rdcycle.c` | none |
| `src/common/dlrm_mbox.h` | `hetero-study/dlrm/common/` | none |
| `src/iris/dlrm_fw.c`, `Makefile` | `hetero-study/dlrm/iris/` | Makefile: `LLMBM`, `PY`, `MKIMAGE`, `RVCC` defaults now relative / from `PATH` |
| `scripts/collect_dlrm.py`, `dlrm_check.py`, `dlrm_gen.py`, `dlrm_model.py` | `hetero-study/dlrm/tools/` | `sys.path` entries made relative |
| `scripts/uartlog.py` | `hetero-study/tools/uartlog.py` | none |
| `scripts/claims.py`, `verify.py`, `scrub_raw.py`, `Makefile`, `workload/build.sh` | new | |
| `configs/firesim/config_runtime/*` | `hetero-study/dlrm/firesim/config_runtime/` (rm{1,2,3}r3, rm{1,2,3}loc) | none |
| `configs/firesim/het-D4r3.sh`, `het-local.sh`, `hwdb_and_build_recipes.yaml`, `user_topology_snippet.py` | `hetero-study/dlrm/firesim/` | none |
| `configs/marshal/` | `hetero-study/dlrm/firesim/marshal/` | added `dlrm-d4r3/gate` (content identified by its SHA-256 in `dlrm-d4r3/SHA256SUMS`) |
| `configs/overlay{,-local}/dlrm/run-dlrm*.sh` | `hetero-study/dlrm/f2/overlay{,-local}/dlrm/` | none |
| `configs/deeprecsys/` | `hetero-study/dlrm/third_party/DeepRecSys/models/configs/` + `LICENSE` (DeepRecSys @ 1383176a) | none |
| `third_party/*.COMMIT` | `hetero-study/dlrm/third_party/` | none |
| `hw-patches/hetero-boom-config-on-a9c51f6b.v3.patch` | `hetero-study/dlrm/firesim/` (= `sram-vs-bw-study/hetero-boom/…v3.patch`) | none |
| `workload/bin/*` | `hetero-study/dlrm/f2/` (`dlrm_fw-vme.riscv`, `overlay/dlrm/dlrm_agent-rv64` → `.r3`, `overlay-local/dlrm/dlrm_agent-rv64` → `.local`) | renamed |
| `raw/rm{1,2,3}-{r3,local}/` | `hetero-study/dlrm/results/raw/` | dropped `.monitoring-dir/` and the empty `het-kill-*` dirs; `scripts/scrub_raw.py` applied to the manager logs |
| `results/reference/` | `hetero-study/dlrm/results/model.{json,md}`, `results/runs/rm{1,2,3}-{r3,local}.json` | none |
| `results/images/rmN-b64/summary.json`, `spike-script.out` | `hetero-study/dlrm/results/images/` | none; `SHA256SUMS` added |

Not imported:
- `results/images/*/{boom.img,iris.img,ref.npz}` (3.1 GB, regenerable), `shm-*.out`, `local-host.out` (host integration
  tests), `results/d0b-test64m.img` (D0 microbenchmark image).
- r1 and r2 runs (`results/raw/rm{1,2,3}`, `rm{1,2,3}-r2`, their `results/runs/` tables and runtime configs):
  superseded by r3 (faster quantizer). Same accelerator firmware; their Iris passes are bit-identical to r3.
- `results/runs/*.uartlog`, `*.md` (cleaned copies; regenerated from `raw/`), `results/fig/*.png` and
  `tools/dlrm_plots.py` (write-up figures; the paper's figures are in `figures/dlrm.py`).
- `f2/dlrm_agent-rv64.v1-1b898366` (r1/r2 agent), `boom/build.sh`, `iris/build/`, `WRITEUP.md`, `PLAN.md` (folded into
  README.md), `third_party/DeepRecSys/` (refetched by `third_party/fetch.sh`).
- The Hammer tool-calling workload in `hetero-study/` (not in the paper).
