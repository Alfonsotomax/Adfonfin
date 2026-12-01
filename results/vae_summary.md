# VAE hyperparameter sweep: results at 50 epochs

Lower FID is better. Δ is the change from the seed-0 baseline (negative = better).

| Run | Hyperparameter | Value | Seed | Epochs | Best val FID | Best epoch | Mean last 5 | Δ best vs baseline | Δ last-5 vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| baseline | (baseline) |  | 0 | 50 | 204.59 | 48 | 205.24 | +0.00 | +0.00 |
| baseline_seed1 | (baseline) |  | 1 | 50 | 204.68 | 41 | 205.35 | +0.09 | +0.11 |
| baseline_seed2 | (baseline) |  | 2 | 50 | 201.72 | 49 | 202.55 | -2.87 | -2.70 |
| lr_5e-4 | lr | 0.0005 | 0 | 50 | 209.53 | 47 | 210.15 | +4.94 | +4.91 |
| lr_2e-3 | lr | 0.002 | 0 | 50 | 201.81 | 45 | 202.44 | -2.78 | -2.80 |
| batch_size_64 | batch_size | 64 | 0 | 50 | 201.80 | 39 | 202.41 | -2.79 | -2.84 |
| batch_size_256 | batch_size | 256 | 0 | 50 | 207.29 | 49 | 208.01 | +2.70 | +2.77 |
| latent_dim_64 | latent_dim | 64 | 0 | 50 | 224.28 | 32 | 224.77 | +19.69 | +19.53 |
| latent_dim_256 | latent_dim | 256 | 0 | 50 | 197.13 | 38 | 198.17 | -7.46 | -7.07 |
| kl_beta_0.5 | kl_beta | 0.5 | 0 | 50 | 209.71 | 44 | 211.23 | +5.12 | +5.98 |
| kl_beta_2.0 | kl_beta | 2 | 0 | 50 | 201.94 | 48 | 202.63 | -2.65 | -2.61 |
| flip_off | flip | off | 0 | 50 | 201.97 | 36 | 203.11 | -2.62 | -2.14 |

Seed-to-seed noise (baseline repeats): best_val_fid: mean 203.67, std 1.68 over 3 seeds; mean_last5_val_fid: mean 204.38, std 1.59 over 3 seeds
Differences smaller than about 2 std are within seed noise.
