# DLRM run rm3-r3

- 32 batches of 64: loop 490.44 M cycles (15.33 M/batch), 4,176 samples/s at 1 GHz; rdtime x1000 490.44 M
- busy fraction: BOOM 48.1%, Iris 97.4%; outputs exact vs NumPy: 1

| per batch (steady median) | M cycles |
|---|---|
| gather | 3.854 |
| quant | 3.502 |
| post | 0.002 |
| wait | 7.736 |
| iris_pull | 0.038 |
| iris_pull_hw | 0.038 |
| iris_bot | 13.111 |
| iris_top | 1.775 |
| iris_work | 14.925 |
| iris_idle | 0.149 |
| iris_scrub | 0.148 |
| iris layers | 11.792, 1.259, 0.060, 1.037, 0.693, 0.045 |

BOOM alone (4 batches): gather 3.85 + quant 3.53 + MLP 1,091.93 M cycles/batch; exact 4

PING RTT: min 7715, median 7721
