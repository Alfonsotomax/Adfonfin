# VAE hyperparameter sweep (50 epochs)

One setting changed at a time; everything else stays at the baseline. Lower FID is better.

| Setting | Baseline value | Tested value | Best val FID | Result |
|---|---|---|---|---|
| Baseline (3 seeds) | – | – | 203.67 ± 1.68 | – |
| **Latent dimension** | **128** | **256** | **197.13** | **Better** |
| **Latent dimension** | **128** | **64** | **224.28** | **Much worse** |
| Learning rate | 1e-3 | 5e-4 | 209.53 | Worse |
| KL weight | 1.0 | 0.5 | 209.71 | Worse |
| Batch size | 128 | 256 | 207.29 | Slightly worse |
| Learning rate | 1e-3 | 2e-3 | 201.81 | No real change |
| Batch size | 128 | 64 | 201.80 | No real change |
| KL weight | 1.0 | 2.0 | 201.94 | No real change |
| Horizontal flip | on | off | 201.97 | No real change |

Result compares each run to the baseline average. Differences smaller than 2 std (3.37) are within seed-to-seed noise.
