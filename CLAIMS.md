# Paper claims and where they come from

Every quantitative claim in the paper's evaluation and case-study sections (and their restatements in the
abstract, introduction and conclusion) has one row here. `make check` regenerates every value from the committed
raw data and compares it, as a string at the paper's precision, with the **Value** column.

- **ID**: stable name. Scripts print `ID<TAB>value` lines into `<dir>/results/claims.tsv`.
- **Where**: paper section / table / figure.
- **Source**: the script that prints the value (relative to the repository root).
- Rows whose Source is `config` are read off a hardware configuration, not measured; the Source column names the file.
- Rows whose Source is `cited` come from other papers and are not reproduced here.

## Evaluation: setup and simulator fidelity (`eval/`)

| ID | Where | Claim | Value | Source |
|---|---|---|---|---|
| eval.link_latency | §D2D, §Eval fidelity | one-way UCIe latency, controller + PHY model, RTL sim (cycles) | 83 | `eval/ucie-link-model/scripts/parse_link_model.py` |
| eval.linkmodel.noncon_max_err | §Eval fidelity, conclusion | link model vs RTL, non-concurrent traffic, max \|error\| (%) | 2 | `eval/ucie-link-model/scripts/parse_link_model.py` |
| eval.linkmodel.con_max_err | §Eval fidelity | link model vs RTL, concurrent traffic, max \|error\| (%) | 6 | `eval/ucie-link-model/scripts/parse_link_model.py` |
| eval.linkmodel.table | Table link-model | 9 rows: RTL, model, error | (table) | `eval/ucie-link-model/scripts/parse_link_model.py` (DMA rows transcribed) |
| eval.rtt.intercept_1hop | §Eval fidelity, conclusion | remote-load RTT at 1 hop = 2L + c, c = | 35 | `eval/rtt/scripts/parse_rtt.py` |
| eval.rtt.per_hop | §Eval fidelity | each extra hop adds 2L + c, c = | 10 | `eval/rtt/scripts/parse_rtt.py` |
| eval.rtt.figure | Fig. rtt-latency | | (figure) | `figures/eval.py` |
| eval.speed.1chip_L83_khz | §Eval performance | 1 chiplet at L = 83 (kHz) | 840 | `eval/sim-speed/scripts/parse_speed.py` |
| eval.speed.1chip_max_mhz | §Eval performance | 1 chiplet, fastest point (MHz) | 8.7 | `eval/sim-speed/scripts/parse_speed.py` |
| eval.speed.figure | Fig. sim-speed | | (figure) | `figures/eval.py` |
| eval.speed.nchip | Table sim-scaling | MHz at N = 1 / 2 / 4 / 8, L = 83 | 0.79 / 0.65 / 0.64 / 0.63 | `eval/sim-speed/scripts/parse_speed.py` |
| eval.chiplet.mem | Table chiplet-mem | cache / scratchpad / DRAM capacities | (table) | config |
| eval.chiplet.ports | §Eval setup | UCIe ports per chiplet | 3 | config |

## Case study 1: GPT-OSS-20B on eight chiplets (`gptoss-e2e/`)

| ID | Where | Claim | Value | Source |
|---|---|---|---|---|
| gos.tokens | §Case GPT-OSS | decoded tokens, B = 1 | 40 | `gptoss-e2e/scripts/claims.py` |
| gos.image_gb | §Case GPT-OSS | per-chiplet memory image (GB) | 4.2 | `gptoss-e2e/scripts/claims.py` |
| gos.preload_min | §Case GPT-OSS | image preload wall time (minutes, parallel) | 10 | `gptoss-e2e/scripts/claims.py` |
| gos.cycles_per_token_m | §Case GPT-OSS, Table phases | cycles per token, rank 0 (M) | 169.1 | `gptoss-e2e/scripts/claims.py` |
| gos.wall_per_token_min | §Case GPT-OSS | wall-clock per token (minutes) | 4.3 | `gptoss-e2e/scripts/claims.py` |
| gos.sim_mhz | §Case GPT-OSS, intro (660 kHz) | effective simulation frequency (MHz) | 0.66 | `gptoss-e2e/scripts/claims.py` |
| gos.total_cycles_b | §Case GPT-OSS, conclusion (~7 B) | total simulated cycles (B) | 6.95 | `gptoss-e2e/scripts/claims.py` |
| gos.wall_hours | §Case GPT-OSS, conclusion (< 3 h) | total wall time (hours) | 2.9 | `gptoss-e2e/scripts/claims.py` |
| gos.phases | Table gptoss-phases | 9 phases + total: M cycles, % of token, B/cycle | (table) | `gptoss-e2e/scripts/claims.py` |

## Case study 2: DLRM on heterogeneous chiplets (`dlrm-hetero/`)

| ID | Where | Claim | Value | Source |
|---|---|---|---|---|
| dlrm.configs | Table dlrm-configs | tables, rows, dim, storage, lookups, MACs per config | (table) | dlrm-hetero/scripts/claims.py (configs/deeprecsys) |
| dlrm.boot_latency | §Case DLRM | link latency during Linux boot (cycles) | 3072 | dlrm-hetero/scripts/claims.py (runtime plusargs) |
| dlrm.speedup_max | §Case DLRM | max speedup over MegaBOOM alone | 34 | dlrm-hetero/scripts/claims.py (results/model.json) |
| dlrm.speedup_rm1 | §Case DLRM | RM1 speedup | 2.3 | dlrm-hetero/scripts/claims.py (results/model.json) |
| dlrm.speedup_rm2 | §Case DLRM | RM2 speedup | 1.6 | dlrm-hetero/scripts/claims.py (results/model.json) |
| dlrm.rm3_layer1_m | §Case DLRM | RM3 first dense layer, accelerator cycles per batch (M) | 11.8 | dlrm-hetero/scripts/claims.py (results/model.json) |
| dlrm.rm3_accel_m | §Case DLRM | RM3 accelerator cycles per batch (M) | 14.9 | dlrm-hetero/scripts/claims.py (results/model.json) |
| dlrm.fig_speedup | Fig. dlrm-speedup | | (figure) | figures/dlrm.py |
| dlrm.fig_breakdown | Fig. dlrm-breakdown | | (figure) | figures/dlrm.py |

## Case study 3: MoE load balancing (`moe-balance/`)

| ID | Where | Claim | Value | Source |
|---|---|---|---|---|
| moe.hot_share_l22 | §Case MoE | share of tokens selecting layer 22's hottest expert, Wikitext-103 (%) | 94 | moe-balance/scripts/claims.py |
| moe.straggler_max | §Case MoE | hottest chiplet finishes up to N x later than the average chiplet, no balancing, B = 2-4 | 2.0 | moe-balance/scripts/claims.py |
| moe.prior_imbalance | §Case MoE | 1.13-2.51x across 8 EP ranks | 1.13-2.51 | cited |
| moe.chunk_kib | §Case MoE | pull chunk (KiB) | 32 | moe-balance/scripts/claims.py |
| moe.hbm_queue | §Case MoE | HBM transaction queue entries | 32 | config |
| moe.points | §Case MoE | layers 22, 4, 15 x 4 decode steps | 12 | moe-balance/scripts/claims.py |
| moe.p2_max_err | §Case MoE | RTL-calibrated planner, max predicted-vs-measured speedup error (%) | 7 | moe-balance/scripts/claims.py |
| moe.p1a_pred_L300_B2 | abstract / conclusion | analytic planner predicted speedup, L = 300, B = 2 | 1.53 | moe-balance/scripts/claims.py |
| moe.p1a_meas_L300_B2 | abstract / conclusion | analytic planner measured speedup, L = 300, B = 2 | 0.95 | moe-balance/scripts/claims.py |
| moe.pull_rate | Table pull-rate | 1-hop copy-engine pull rate at L = 83 / 160 / 300 (B/cycle) | 10.9 / 6.0 / 3.3 | moe-balance/scripts/claims.py |
| moe.expert_bpc | Table pull-rate caption | expert kernel weight consumption, k = 1 (B/cycle) | 6.25 | moe-balance/scripts/claims.py |
| moe.fig_load_balance | Fig. moe-load-balance | | (figure) | figures/moe.py |
| moe.fig_planners | Fig. moe-planners | | (figure) | figures/moe.py |
