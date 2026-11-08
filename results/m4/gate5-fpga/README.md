# M4 gate 5, F2 (pass-through OPU clock gate AGFIs)

Binaries: llm-bm/build-fpga/m4 (study 99dce05), unchanged from attempt 1.
Runs used +d2d_latency=3072 and +fesvr-step-size=3072; the uartlogs have their CRs stripped.
- 4 MiB: agfi-0dc9c7dc28469ec92 (chipyard 007ff0e9, WNS +0.103, WHS +0.010), run 2026-11-08--08-20-47-iris-m4-4mb
- 8 MiB: agfi-0533534a44fe98277, run 2026-11-08--08-35-21-iris-m4-8mb (points-8mb.csv)
- 16 MiB: agfi-0a4deb5e608cce3ac, run 2026-11-08--08-47-59-iris-m4-16mb (points-16mb.csv)
summary.csv: every run, joined to predict-fpga.csv (model_err_pct = (pred - meas) / meas).

points-4mb.csv: `tools/m4_parse.py --freq-hz 1e9 --label 4mb 4mb-{ref,s4}-*.uartlog`.
Use measured_cycles (FWD), PHASE, WAIT and DMA. Ignore step_cycles and total_cycles,
which include printf cost on F2.
spike-ref-15M-B1-n32.txt: the same ref binary on Spike, used for the argmax comparison.
Summary and model comparison: plans/M4.md, Results log, "Gate 5, F2".
