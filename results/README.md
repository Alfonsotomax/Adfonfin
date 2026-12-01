# Hyperparameter study results (screening round, 50 epochs)

One-factor-at-a-time (OFAT) sweeps for both models: every run is the notebook's
model with **one** hyperparameter changed. Each run trained for 50 epochs on the
same train split, scored every epoch by FID against the **val** split (5,000
generated samples, pytorch-fid Inception-v3, samples rounded to uint8 for both
models). Lower FID is better. Each run is scored by its **best** val FID.

The baseline was repeated with 3 seeds to measure how much FID moves from random
chance alone. A difference counts as real only if it is larger than about
2 standard deviations of that seed noise.

These are screening numbers, not final results: they are val-split FIDs at 50
epochs, not the 10,000-sample train+val / test FIDs used for the final model
comparison.

## GAN (DCGAN)

Baseline: lr 2e-4, batch 128, Adam beta1 0.5, noise dim 100. Constant learning rate.
Baseline over 3 seeds: **110.8 ± 3.4**, so differences under ~7 are noise.

| Hyperparameter | Baseline | Tested | Best val FID | vs baseline mean | Verdict |
|---|---|---|---|---|---|
| Learning rate | 2e-4 | **4e-4** | **102.6** | **-8.2** | **Better** |
| Learning rate | 2e-4 | 1e-4 | 128.2 | +17.4 | Worse |
| Batch size | 128 | **64** | **103.9** | **-6.9** | **Better (borderline)** |
| Batch size | 128 | 256 | 131.0 | +20.2 | Worse |
| Adam beta1 | 0.5 | 0.0 | 120.1 | +9.3 | Worse |
| Adam beta1 | 0.5 | 0.9 | 199.0 | +88.2 | Much worse (training broke down) |
| Noise dim | 100 | 64 | 109.9 | -0.9 | No effect |
| Noise dim | 100 | 128 | 109.8 | -1.0 | No effect |

Notes: every run gets 50 epochs, so a smaller batch also means more weight updates
(batch 64 makes 2x the updates of batch 128, batch 256 half). With beta1 0.9 the
discriminator overpowered the generator (D(G(z)) about 0.03).

![GAN FID curves](gan/fid_curves.png)

## VAE

Baseline: peak lr 1e-3 (cosine to 1e-5), batch 128, latent dim 128, KL weight 1.0
(warmed up over 5 epochs), random horizontal flips on. The cosine schedule is
compressed into the 50 epochs.
Baseline over 3 seeds: **203.7 ± 1.7**, so differences under ~3.4 are noise.

| Hyperparameter | Baseline | Tested | Best val FID | vs baseline mean | Verdict |
|---|---|---|---|---|---|
| Latent dim | 128 | **256** | **197.1** | **-6.6** | **Better** |
| Latent dim | 128 | 64 | 224.3 | +20.6 | Much worse |
| Peak learning rate | 1e-3 | 2e-3 | 201.8 | -1.9 | No effect |
| Peak learning rate | 1e-3 | 5e-4 | 209.5 | +5.8 | Worse |
| Batch size | 128 | 64 | 201.8 | -1.9 | No effect |
| Batch size | 128 | 256 | 207.3 | +3.6 | Slightly worse (borderline) |
| KL weight (beta) | 1.0 | 2.0 | 201.9 | -1.8 | No effect |
| KL weight (beta) | 1.0 | 0.5 | 209.7 | +6.0 | Worse |
| Flip augmentation | on | off | 202.0 | -1.7 | No effect |

![VAE FID curves](vae/fid_curves.png)

## Takeaways

- **GAN:** settings that give more or bigger updates (higher learning rate, smaller
  batch) helped within 50 epochs. The standard DCGAN beta1 = 0.5 was the best of
  the three values tried. Noise dimension does not matter.
- **VAE:** latent size is the one setting that matters; 256 helped and 64 hurt
  badly. Most other changes moved FID by about 2, within seed noise. Lowering the
  learning rate or KL weight hurt; raising them did not help.
- The VAE is much less sensitive to its hyperparameters than the GAN, and even its
  best run (197) is far behind the GAN (about 103-114).

## Caveats and next steps

- Only the baseline was repeated across seeds; every other setting ran once (seed 0).
- 50-epoch winners may not stay ahead at 200 epochs. Next: train the GAN winners
  (lr 4e-4, batch 64) and baseline to 200 epochs, and the VAE winner (latent 256)
  fresh at 200 epochs (its cosine schedule spans the run), then score each with the
  final 10,000-sample FID.

## Files

- `gan/`, `vae/`: `summary.md` / `summary.csv` (full table, including best epoch
  and mean of the last 5 epochs; deltas there are vs the seed-0 baseline) and
  `fid_curves.png`.
- `*/runs/<run>/`: `log.csv` (per-epoch losses and val FID), `config.json`,
  `done.json` and `samples_epoch_049.png` (64 samples at the final epoch).
  Checkpoints are not included (too large).
- Reproduce: `tools/sweep_gan.py --seed-repeats 2`, `tools/sweep_vae.py --seed-repeats 2`,
  then `tools/compare_sweep.py --model gan|vae --out-dir <runs dir>`.
