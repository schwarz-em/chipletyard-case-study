# Simulation speed

`src/sim_speed.c`: hart 0 spins a register-only xorshift loop (no memory or HTIF traffic) and prints `CYC mid`
after a 5 M-cycle warm-up and `CYC end` after a 40,221,944-cycle measured phase; other harts sleep. A watcher on the
F2 run host (`src/speed*-watch.sh`) stamps the wall time at which each line appears in every slot's uartlog.
`scripts/parse_speed.py` computes bench MHz = cycles / (t_end − t_mid) on node 0 → `results/speed.csv`, `results/claims.tsv`.

| Set | Runs | Host | Topology |
|---|---|---|---|
| `raw/1chip/` | L = 16 … 3072 (2026-11-17 sweep), L = 83 and 3072 (2026-11-16) | f2.12xlarge | 1 node, all 3 D2D ports in loopback |
| `raw/nchip/` | N = 1, 2, 4, 8 at L = 83 and 3072 | one f2.48xlarge for every run | N = 2: two links between the pair; N = 4, 8: bidirectional ring; unused ports in loopback |

Plusargs: `+d2d_latency=L +fesvr-step-size=3072 +d2d_heartbeat=0` (runtime YAMLs in `raw/*/scripts/`).
Target cycle counts are bit-identical in every run. `workload/build.sh` rebuilds the ELF and checks its SHA-256.
