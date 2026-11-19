# DLRM run rm2-r3

- 32 batches of 64: loop 2,947.45 M cycles (92.11 M/batch), 695 samples/s at 1 GHz; rdtime x1000 2,947.45 M
- busy fraction: BOOM 99.9%, Iris 1.8%; outputs exact vs NumPy: 0

| per batch (steady median) | M cycles |
|---|---|
| gather | 89.339 |
| quant | 2.676 |
| post | 0.002 |
| wait | 0.000 |
| iris_pull | 0.020 |
| iris_pull_hw | 0.019 |
| iris_bot | 0.285 |
| iris_top | 1.326 |
| iris_work | 1.630 |
| iris_idle | 90.362 |
| iris_scrub | 0.148 |
| iris layers | 0.208, 0.076, 1.238, 0.070, 0.019 |

BOOM alone (4 batches): gather 89.35 + quant 2.68 + MLP 105.45 M cycles/batch; exact 4

PING RTT: min 7706, median 7719
