Parameters: c_miss 218 cyc/row, c_elem 2.27 cyc/elem, c_q 18.8 cyc/value, R_I 14.9 MAC/cyc, c_out 7.9 cyc/output, c_call 1,092 cyc/layer, R_B 0.390 MAC/cyc, BW_pull 11.0 B/cyc, T_scrub 148,296 cyc

Fit sets: {"c_miss,c_elem": "rm1,rm2", "c_q": "rm1", "R_I,c_out,c_call": "rm3 layers", "R_B": "rm2", "BW_pull": "D0(a) prior", "T_scrub": "rm1"}

| config | quantity | model (M cycles) | measured (M cycles) | error |
|---|---|---|---|---|
| RM1 | BOOM gather | 11.92 | 11.92 | +0% |
| RM1 | BOOM quantize | 0.46 | 0.46 | +0% |
| RM1 | Iris MLP | 0.67 | 0.68 | -2% |
| RM1 | BOOM per batch T_B | 12.38 | 12.38 | -0% |
| RM1 | Iris per batch T_I | 0.82 | 0.84 | -1% |
| RM1 | end-to-end T_pipe | 12.38 | 12.41 | -0% |
| RM1 | BOOM alone T_alone | 28.87 | 28.92 | -0% |
| RM1 | bottleneck / speedup | BOOM / 2.3x | BOOM / 2.3x | |
| RM2 | BOOM gather | 89.34 | 89.34 | +0% |
| RM2 | BOOM quantize | 2.78 | 2.68 | +4% |
| RM2 | Iris MLP | 1.60 | 1.63 | -2% |
| RM2 | BOOM per batch T_B | 92.11 | 92.02 | +0% |
| RM2 | Iris per batch T_I | 1.76 | 1.80 | -2% |
| RM2 | end-to-end T_pipe | 92.11 | 92.11 | +0% |
| RM2 | BOOM alone T_alone | 144.58 | 144.48 | +0% |
| RM2 | bottleneck / speedup | BOOM / 1.6x | BOOM / 1.6x | |
| RM3 | BOOM gather | 3.72 | 3.85 | -3% |
| RM3 | BOOM quantize | 3.47 | 3.50 | -1% |
| RM3 | Iris MLP | 14.89 | 14.93 | -0% |
| RM3 | BOOM per batch T_B | 7.20 | 7.36 | -2% |
| RM3 | Iris per batch T_I | 15.05 | 15.11 | -0% |
| RM3 | end-to-end T_pipe | 15.05 | 15.33 | -2% |
| RM3 | BOOM alone T_alone | 533.16 | 524.11 | +2% |
| RM3 | bottleneck / speedup | Iris / 35.4x | Iris / 34.2x | |
