# DLRM run rm1-r3

- 32 batches of 64: loop 397.21 M cycles (12.41 M/batch), 5,156 samples/s at 1 GHz; rdtime x1000 397.21 M
- busy fraction: BOOM 99.8%, Iris 5.5%; outputs exact vs NumPy: 0

| per batch (steady median) | M cycles |
|---|---|
| gather | 11.919 |
| quant | 0.463 |
| post | 0.001 |
| wait | 0.000 |
| iris_pull | 0.004 |
| iris_pull_hw | 0.004 |
| iris_bot | 0.103 |
| iris_top | 0.577 |
| iris_work | 0.684 |
| iris_idle | 11.682 |
| iris_scrub | 0.148 |
| iris layers | 0.070, 0.033, 0.453, 0.105, 0.019 |

BOOM alone (4 batches): gather 11.93 + quant 0.48 + MLP 16.53 M cycles/batch; exact 4

PING RTT: min 7714, median 7727
