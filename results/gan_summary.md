# GAN hyperparameter sweep (50 epochs)

One setting changed at a time; everything else stays at the baseline. Lower FID is better.

| Setting | Baseline value | Tested value | Best val FID | Result |
|---|---|---|---|---|
| Baseline (3 seeds) | – | – | 110.84 ± 3.38 | – |
| **Learning rate** | **2e-4** | **4e-4** | **102.62** | **Better** |
| **Batch size** | **128** | **64** | **103.86** | **Slightly better** |
| **Adam beta1** | **0.5** | **0.9** | **198.97** | **Much worse** |
| Learning rate | 2e-4 | 1e-4 | 128.23 | Much worse |
| Batch size | 128 | 256 | 131.03 | Much worse |
| Adam beta1 | 0.5 | 0.0 | 120.09 | Worse |
| Noise dimension | 100 | 128 | 109.77 | No real change |
| Noise dimension | 100 | 64 | 109.86 | No real change |

Result compares each run to the baseline average. Differences smaller than 2 std (6.76) are within seed-to-seed noise.
