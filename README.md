# Chipletyard case study: on-chip SRAM vs off-chip bandwidth for LLM decode

llama2.c (TinyStories, int8) decode on multi-chiplet Iris-like SoCs in FireSim.
Does more on-chip SRAM or more HBM / die-to-die bandwidth help more?

- `PLAN.md`: the study plan. Milestone plans and results: `plans/M<n>.md`.
- `llm-bm/`: bare-metal-shaped `runq.c` port (`make pk|host|bare`). Its
  `bench/` holds hardware checks for the study SoC (`make bench`), including
  `run_noc_compare.sh`.
- `tools/`: model export and packing, golden reference runs, and `perfmodel/`,
  the analytical model (M1).
- `results/`: model and measurement outputs.
- `third_party/llama2.c`: upstream, as a submodule.

Hardware: chipyard `schwarz-em/chipyard` branch `study/iris-m2` (configs in
`generators/chipyard/src/main/scala/config/IrisStudyConfigs.scala`), with
rocket-chip `study/iris` and FireSim `study/hbm` from the schwarz-em forks.

Not in git: `.venv`, model checkpoints and packed blobs (`models/`, see
`plans/M0.md` and `models/SHA256SUMS`), and the full-logit golden dumps
(`tools/golden/run_golden.sh`).
