# Provenance

Source: the development repository `chipletyard-case-study`, working tree based on `main` @ `cbbe906`. Most LBA
files there are untracked: they were written after that commit (2026-11-12 to 2026-11-18) and never committed.

Every path is relative to that repository unless noted.

| Here | From | Changes |
|---|---|---|
| `raw/phase4run-L{83,160,300}/` | `results/lba/phase4run-L*/` | none |
| `raw/phase0-expert/c{1,5}.uartlog` | `results/lba/phase0-expert/` | none; only the two logs the cost model reads |
| `models/v2`, `models/v3` | `results/lba/models/v2`, `v3` | none |
| `plans/v4` | `results/lba/plans-v4` | `plans-L32.h` dropped (built, never run); `plans.csv` keeps its L32 rows so a re-export compares byte for byte |
| `plans/v5` | `results/lba/plans-v5` | none |
| `results/phase4.csv` | `results/lba/phase4.csv` | none; `make check` regenerates it identically |
| `scripts/lba.py` | `tools/perfmodel/lba.py` (= `models/v3/lba.py`) | paths: pull logs from `eval/d2d-pull/raw` (`LBA_D2D`), expert logs from `raw/phase0-expert`, routing from `routing-skew/20b`, `freeze` into `models/` |
| `scripts/lba_phase3.py` | `tools/lba_phase3.py` | imports `lba` from `scripts/`; default runs, plans and output for the three sweeps; `--ids` |
| `scripts/lba_figs.py`, `pack_lba.py`, `lba_route_stats.py` | `tools/` | paths only (`pack_lba.py` imports `pack_gptoss` from `models/gpt-oss/`) |
| `scripts/claims.py`, `Makefile`, `workload/build.sh` | new | build commands recovered from the LBA development session (2026-11-13) |
| `workload/SHA256SUMS` | `llm-bm/build/bench/lba4/SHA256SUMS` (L83 rows), `lba4m/`, `lba5/` | — |
| `workload/IMAGES.SHA256SUMS` | `models/lba/SHA256SUMS` | — |
| `routing-skew/` | `tools/moe_route_skew.py`, `results/moe-skew/` (dumps from `models/dumps/{20b,20b-chat1}`) | paths |
| `configs/plusargs-L*-node0.txt` | first line of `raw/phase4run-L*/c1.uartlog` | one plusarg per line |
| `docs/WRITEUP.md`, `docs/dev-log.md`, `docs/LBA-plan.md`, `docs/figs/` | `results/lba/WRITEUP.md`, `results/lba/README.md`, `plans/LBA.md`, `results/lba/figs/*.png` | paths; "Wikipedia" → "Wikitext-103" where it names the routing data |
| `../figures/moe.py` | the paper repository's `figures-scratchpad/make_figs.py` (`moe_load_balance`, `moe_planners`) | paths; text of both PDFs identical to the paper's |

The firmware `../sw/llm-bm/bench/moe_bal.c` and its kernels are unchanged from `llm-bm/` in the same tree.
