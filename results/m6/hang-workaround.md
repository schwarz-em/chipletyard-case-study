# M6 F2 hart-0 wedge: history and the gate-5/6 workaround (2026-11-10)

## Symptom
On the IrisStudy F2 builds (m6fix, D1 `agfi-03368b7c40f7f38c6`), the GPT-OSS one-layer driver stops printing partway through a point:
- **Hart 0 is wedged.** Breadcrumbs (`-DGOS_BC`) show where it is. On each watchdog line (H1WD), hart 1 raises a CLINT software interrupt, and hart 0 never takes it (no H0IPI), so it is not spinning in software.
- **The copy engine is idle,** with two staged chunks waiting.
- **Same binary, same hang:** identical binaries hang at the identical cycle on different F2 instances (gate 4, tries 1 and 4).
- **It moves with timing:** the hang moves when the code's timing changes, for example trace prints, or different kernels.

## What was tried (ELFs and MANIFESTs under `llm-bm/build-fpga/`)

| wave | change | result |
|---|---|---|
| gate 4 / gate 8 | original | hung at pos 2058-2060 (full attention, stage 2) |
| 1 (`m6-attnfix`) | no reload of the scores for the max; no `vfmv.s.f`; fences | 4/8 hung, now in attention stage 3 |
| 2 (`m6-attnfix2`) | rows padded to 64 floats; full-VL masked chunks | 6/8 hung |
| 3 (`m6-diag3`) | diagnostics | hangs **without** staging, mempress or VME, with pure RVV; the only clean job had no attention (`diag3/README.md`) |
| 4 (`m6-attnfix3`) | attention tiled over T (L2-thrash theory) | 2/8 hung, now in `quant` after attention |
| 5 (`m6-kvbypass`) | KV through the L2-bypass alias | hung sooner, including the sliding layer; reverted |
| 6 (`m6-fix5`) | no `vmv.x.s` in the step kernels | still hung in `quant` |

Fixes 3 and 5 are kept: they are bit-identical, and tiling makes attention about 10% faster. The root cause is still open. The evidence points at an RTL-level hazard, and M7 should take it up with a waveform-capable reproduction, for example a metasim of `g4-L13.riscv` (deterministic, about 450M cycles).

## Workaround for gates 5 and 6
No hang has ever landed in **steps 0-3 of a point**: the earliest was step 4 (pos 2052), and the count restarts at every new point in the same run. So the layer jobs run **4 steps per point** (1 warm-up + 3 timed); the classifier, which never hung, keeps 5. FireSim is cycle-deterministic and FWD varies about 0.2% between steps, so 3 timed steps suffice. Every ELF keeps the hart-1 watchdog. A hang still costs only the rest of that job, and the job can be rerun with its points reordered.

This is a deviation from plans/M6.md D5 (17 steps), made after six F2 waves failed to remove the hang.

## Outcome (final ELFs)
- Wave 7 (q32): 7/7 clean, including a stress run of 42 points × 4 steps.
- Batch A (q8): 7/8 clean. a4 hung at step 1 of its first point (pos 2049, uniform routing, experts first), so the step-count rule is a strong tendency, not a guarantee. a4 is rerun as a4r with its capacities reversed.
- From here on, a hang costs only its own job: the reaper kills it, the chain continues, and the job is rerun with its points reordered.
