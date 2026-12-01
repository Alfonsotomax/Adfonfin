# GAN hyperparameter sweep: results at 50 epochs

Lower FID is better. Δ is the change from the seed-0 baseline (negative = better).

| Run | Hyperparameter | Value | Seed | Epochs | Best val FID | Best epoch | Mean last 5 | Δ best vs baseline | Δ last-5 vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| baseline | (baseline) |  | 0 | 50 | 114.16 | 47 | 116.30 | +0.00 | +0.00 |
| baseline_seed1 | (baseline) |  | 1 | 50 | 107.40 | 49 | 112.67 | -6.76 | -3.64 |
| baseline_seed2 | (baseline) |  | 2 | 50 | 110.97 | 49 | 114.73 | -3.19 | -1.57 |
| lr_1e-4 | lr | 0.0001 | 0 | 50 | 128.23 | 49 | 129.46 | +14.07 | +13.15 |
| lr_4e-4 | lr | 0.0004 | 0 | 50 | 102.62 | 44 | 106.75 | -11.54 | -9.56 |
| batch_size_64 | batch_size | 64 | 0 | 50 | 103.86 | 49 | 108.71 | -10.30 | -7.60 |
| batch_size_256 | batch_size | 256 | 0 | 50 | 131.03 | 48 | 133.53 | +16.87 | +17.23 |
| beta1_0.0 | beta1 | 0 | 0 | 50 | 120.09 | 46 | 123.46 | +5.93 | +7.16 |
| beta1_0.9 | beta1 | 0.9 | 0 | 50 | 198.97 | 48 | 203.23 | +84.82 | +86.92 |
| noise_dim_64 | noise_dim | 64 | 0 | 50 | 109.86 | 48 | 114.62 | -4.30 | -1.68 |
| noise_dim_128 | noise_dim | 128 | 0 | 50 | 109.77 | 49 | 111.96 | -4.39 | -4.35 |

Seed-to-seed noise (baseline repeats): best_val_fid: mean 110.84, std 3.38 over 3 seeds; mean_last5_val_fid: mean 114.57, std 1.82 over 3 seeds
Differences smaller than about 2 std are within seed noise.
