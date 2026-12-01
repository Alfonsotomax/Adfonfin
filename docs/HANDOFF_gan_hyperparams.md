# Handoff: GAN hyperparameter study

Context for continuing this work in a new Claude Code session (local, on Adam's PC).

## Project
- Team repo: `Alfonsotomax/Adfonfin` (TCU deep learning project, "thisdogdoesnotexist").
  Generates 64x64 RGB dog images; compares a VAE baseline vs a DCGAN using FID.
- This repo, `adamjawn/adfonfin-hyperparams`, is Adam's fork for the GAN hyperparameter
  study. Work happens on branch `claude/ecstatic-wozniak-2d3ge0`; when finished, open a
  pull request into `Alfonsotomax/Adfonfin`.
- Files:
  - `data/setup_data.ipynb`: builds the dataset (76,287 images, seeded 95/2.5/2.5 split).
  - `notebook/train_gan.ipynb`: DCGAN training (Colab). Current baseline config.
  - `notebook/VAE_training.ipynb`: VAE baseline.
  - `tools/benchmark_gan.py`: times the DCGAN on a machine and projects run length.
  - `docs/midterm_report.tex`: midterm report (still has 25-epoch numbers).

## Data (not in git)
On the team's Google Drive under `dog-project-data/processed/`:
- `dogs64.npy`: uint8 array (76287, 64, 64, 3), ~937 MB.
- `metadata.csv`: columns `idx, source, path, split` (`train` / `val` / `test`).
Download both to the PC (e.g. a `data/processed/` folder, git-ignored).

## Adam's machine
Windows, Intel Core Ultra 7 265F (20 cores), 32 GB DDR5, NVIDIA RTX 5060 desktop (8 GB VRAM).
- RTX 50-series needs PyTorch built for CUDA 12.8 or newer:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
  Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- Also needs `pytorch-fid`, `pandas`, `matplotlib`, `pillow`.
- Benchmark not run yet. Estimate from FLOPs/specs (unverified): ~35 s/epoch incl. FID on
  the 5060 (~2 h per 200 epochs) vs ~70 s/epoch on Colab T4 (~4 h). Run
  `python tools/benchmark_gan.py` first to get real numbers.

## Baseline GAN (from `notebook/train_gan.ipynb`)
- Generator: ConvTranspose 100 -> 512 -> 256 -> 128 -> 64 -> 3, BatchNorm + ReLU, Tanh out.
- Discriminator: Conv 3 -> 64 -> 128 -> 256 -> 512 -> 1 logit, LeakyReLU 0.2, BatchNorm
  (not on first layer).
- Weights init N(0, 0.02); BatchNorm weight N(1, 0.02), bias 0.
- BCEWithLogitsLoss; Adam lr 2e-4, betas (0.5, 0.999) for both G and D; batch 128,
  drop_last; constant LR (no scheduler); noise dim 100.
- Images uint8 -> float on GPU, scaled to [-1, 1]. No augmentation.
- Per epoch: 5,000 samples, FID (pytorch-fid, 2048-d) vs the val split (1,907 images);
  samples rounded to uint8 before scoring.
- Final: best-val-FID epoch's weights, 10,000 samples, FID vs train+val and vs test.
- Baseline 200-epoch result: best val FID 85.87 at epoch 198; final FID 72.24 (train+val),
  83.29 (test). Val-FID trajectory: ~230 (ep 3), 142 (ep 23), 117 (ep 43), 103 (ep 63),
  99 (ep 103), 94 (ep 143), 89 (ep 183). Still improving at 200.

## The study Adam wants
One-factor-at-a-time (OFAT): keep the baseline, change ONE hyperparameter at a time to other
values with everything else at baseline, compare FID. Then move to the next hyperparameter.

Agreed approach (values not yet confirmed by Adam; ask before starting):
- Candidates: lr 1e-4 / 4e-4; batch size 64 / 256; Adam beta1 0.0 / 0.9; noise dim 64 / 128.
- Screen every config at 50 epochs; run the 1-2 best to 200 epochs.
- Because the baseline uses a constant LR, its 50-epoch FID can be read from the existing
  200-epoch run's FID history (Drive: `checkpoints/gan/final/fid_history.csv`), though a
  fresh seeded baseline run is cleaner.
- Fix the random seed in every run. If time allows, run the baseline twice to measure
  seed-to-seed noise.
- Score each run the same way: best val FID, or mean of the last 5 epochs.
- Report limitation: OFAT misses interactions (e.g. lr x batch size).
- Estimated time: ~4 h on the PC for 8 configs + baseline at 50 epochs; ~3 h if one config
  at a time also runs in Colab in parallel.

## Status (2026-11-30, session on Adam's PC)
- Values above confirmed by Adam: lr 1e-4/4e-4, batch 64/256, beta1 0.0/0.9, noise dim 64/128;
  screen at 50 epochs, extend the 1-2 best to 200.
- PC set up: Python 3.12, venv at `%USERPROFILE%\venvs\adfonfin` (outside OneDrive), PyTorch
  2.11 cu128. See `tools/requirements.txt` for two pins (scipy<1.16, pandas<3) and why.
- Benchmark (RTX 5060, batch 128): 21 s/epoch training + ~10 s FID; ~26 min per 50-epoch run,
  ~1h45 per 200 epochs; batch 64/256 about the same per epoch. Peak VRAM ~1 GB at batch 256.
- Written and smoke-tested on synthetic data: `tools/train_gan.py`, `tools/sweep_gan.py`,
  `tools/compare_sweep.py`. In-memory FID matches pytorch-fid's PNG-folder route to ~0.003.
- Same-seed GPU runs are not bit-identical (cuDNN nondeterminism), so run baseline seed
  repeats (`--seed-repeats 2`) to measure noise.
- FID samples are ROUNDED to uint8 (matches `VAE_training.ipynb`). `train_gan.ipynb` truncates,
  so the sweep's FIDs are compared against the sweep's own fresh baseline, not the old 85.87.
  Adam flagged the GAN/VAE mismatch to the team for the final report numbers.
- Not done yet: download data from Drive, run the sweep.
- Later: VAE hyperparameter study (same OFAT approach; its cosine LR schedule means screening
  runs should use a 50-epoch schedule and winners rerun fresh at 200).

## Next steps
1. Confirm hyperparameters/values and epoch budget with Adam.
2. Write a local training script (e.g. `tools/train_gan.py`) that reproduces the notebook
   exactly but reads data from local paths and takes hyperparameters as CLI args
   (`--lr --batch-size --beta1 --noise-dim --epochs --seed --run-name`), logs per-epoch
   losses and val FID to CSV, saves checkpoints, and supports resume.
3. Write a sweep runner that runs the OFAT plan in order and skips finished runs.
4. Write a comparison script: FID-vs-epoch plot per hyperparameter + summary table.
5. Run the benchmark, then the sweep. Commit code (not data/checkpoints) to the fork branch.
