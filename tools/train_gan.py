"""Train the project's DCGAN locally with configurable hyperparameters.

Reproduces notebook/train_gan.ipynb (same models, init, loss, optimizer, data
scaling and per-epoch val FID), but reads the data from local files, takes the
hyperparameters as arguments, logs every epoch to CSV and can resume.

    python tools/train_gan.py --run-name baseline --epochs 50
    python tools/train_gan.py --run-name lr_1e-4 --lr 1e-4 --epochs 50
    python tools/train_gan.py --run-name baseline --epochs 200 --final-eval   # extends to 200

Differences from the notebook (none of them change the training itself, only how it is
scored and saved):
  * FID is computed in memory. The notebook wrote PNGs and let pytorch-fid read
    them back; PNG is lossless and pytorch-fid loads PNGs as uint8 / 255, so
    feeding the uint8 tensors / 255 straight into the same Inception network gives
    the same score without the disk I/O.
  * The val reference statistics are computed once and cached, instead of every epoch.
  * Only the best-val-FID and the latest checkpoints are kept (not one per epoch).
  * The FID samples use their own seeded RNG, so evaluation never shifts the
    training random stream and every run is scored on reproducible noise.
  * Generated samples are ROUNDED to uint8 before FID, matching the VAE notebook. The
    GAN notebook truncates, so FIDs here are not exactly comparable to its 85.87 / 72.24;
    compare sweep runs against this script's own baseline run.
  * Losses are logged as epoch means; the notebook printed the last batch only
    (also logged here as loss_d_last / loss_g_last).

Run output goes to <out-dir>/<run-name>/: config.json, log.csv, best.pt, last.pt,
samples_epoch_XXX.png, done.json and (with --final-eval) final_fid.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parent.parent

# Hyperparameters that define a run. Resuming with different values is an error;
# only --epochs may change (to extend a finished run).
HPARAMS = ("lr", "batch_size", "beta1", "beta2", "noise_dim", "seed")

LOG_FIELDS = ["epoch", "loss_d", "loss_g", "loss_d_last", "loss_g_last",
              "d_real", "d_fake", "val_fid", "epoch_time_s", "fid_time_s"]


# ----------------------------------------------------------------------------- models
# Identical to notebook/train_gan.ipynb.

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),        # 64 -> 32, no BN
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),      # 32 -> 16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),     # 16 -> 8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),     # 8 -> 4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0),       # 4 -> 1 logit
        )

    def forward(self, x):
        return self.net(x).view(-1)


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, kernel_size=4, stride=1, padding=0),  # 1 -> 4
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),         # 4 -> 8
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),         # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),          # 16 -> 32
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),            # 32 -> 64
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------- data

def load_splits(data_dir):
    """Return dict split -> uint8 tensor (N, 3, 64, 64), split by metadata.csv row,
    exactly as the notebook does."""
    images = np.load(Path(data_dir) / "dogs64.npy")
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    if len(meta) != len(images):
        raise SystemExit(f"metadata.csv has {len(meta)} rows but dogs64.npy has {len(images)} images")
    out = {}
    for split in ("train", "val", "test"):
        rows = meta.index[meta["split"] == split].to_numpy()
        out[split] = torch.from_numpy(np.ascontiguousarray(images[rows].transpose(0, 3, 1, 2)))
    del images
    return out


# ----------------------------------------------------------------------------- FID

class FID:
    """pytorch-fid's metric (Inception-v3 pool3, 2048-d), computed on in-memory uint8 images."""

    def __init__(self, device, cache_dir, batch_size=50):
        from pytorch_fid.inception import InceptionV3
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    @torch.no_grad()
    def activations(self, images_u8):
        acts = []
        for i in range(0, len(images_u8), self.batch_size):
            x = images_u8[i:i + self.batch_size].to(self.device).float() / 255.0
            pred = self.model(x)[0]
            acts.append(pred.squeeze(3).squeeze(2).cpu().numpy())
        return np.concatenate(acts)

    def stats(self, images_u8):
        act = self.activations(images_u8)
        return np.mean(act, axis=0), np.cov(act, rowvar=False)

    def reference_stats(self, name, images_u8):
        """Stats for a fixed image set, cached on disk keyed by name and content hash."""
        digest = hashlib.sha1(images_u8.numpy().tobytes()).hexdigest()[:12]
        path = self.cache_dir / f"{name}_{digest}.npz"
        if path.exists():
            f = np.load(path)
            return f["mu"], f["sigma"]
        print(f"Computing FID reference stats for '{name}' ({len(images_u8):,} images)...")
        mu, sigma = self.stats(images_u8)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=mu, sigma=sigma)
        return mu, sigma

    def score(self, images_u8, ref):
        from pytorch_fid.fid_score import calculate_frechet_distance
        mu, sigma = self.stats(images_u8)
        return float(calculate_frechet_distance(mu, sigma, ref[0], ref[1]))


@torch.no_grad()
def generate_u8(G, n, noise_dim, device, seed, batch_size):
    """n samples as uint8 (n, 3, 64, 64) on the CPU: (x + 1) * 127.5, clamp, ROUND, cast.
    Rounds like notebook/VAE_training.ipynb; the GAN notebook truncates (no .round()),
    which darkens samples by ~0.5/255 on average."""
    was_training = G.training
    G.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, n, batch_size):
        b = min(batch_size, n - i)
        z = torch.randn(b, noise_dim, 1, 1, device=device, generator=gen)
        out.append(((G(z) + 1) * 127.5).clamp(0, 255).round().to(torch.uint8).cpu())
    G.train(was_training)
    return torch.cat(out)


def save_grid(G, path, noise_dim, device, seed):
    from torchvision.utils import save_image
    imgs = generate_u8(G, 64, noise_dim, device, seed, 64)
    save_image(imgs.float() / 255.0, path, nrow=8)


# ----------------------------------------------------------------------------- helpers

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state(loader_gen):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_gen.get_state(),
    }


def set_rng_state(state, loader_gen):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    loader_gen.set_state(state["loader"])


def replace_with_retry(tmp, path, tries=20):
    """os.replace, retried: on Windows it fails while another process (OneDrive sync,
    a viewer reading log.csv, antivirus) has the target open."""
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.25 * (i + 1))


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    replace_with_retry(tmp, path)


def write_log(path, history):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(history)
    try:
        replace_with_retry(tmp, path)
    except PermissionError:
        # the log is rebuilt from last.pt on the next write, so don't kill the run over it
        print(f"warning: could not update {path} (file locked); will retry next epoch", flush=True)


def summarize(history):
    fids = [h["val_fid"] for h in history]
    best = min(history, key=lambda h: h["val_fid"])
    return {
        "epochs": len(history),
        "best_val_fid": best["val_fid"],
        "best_epoch": best["epoch"],
        "mean_last5_val_fid": float(np.mean(fids[-5:])),
        "final_val_fid": fids[-1],
    }


# ----------------------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--beta1", type=float, default=0.5)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--noise-dim", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=str(REPO / "data" / "processed"))
    ap.add_argument("--out-dir", default=str(REPO / "runs"))
    ap.add_argument("--fid-samples", type=int, default=5000, help="generated samples per epoch for val FID")
    ap.add_argument("--grid-every", type=int, default=10, help="save an 8x8 sample grid every N epochs (0 = off)")
    ap.add_argument("--final-eval", action="store_true",
                    help="after training: best-val-FID weights, 10k samples, FID vs train+val and vs test")
    ap.add_argument("--final-samples", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is fine; data is in RAM)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in HPARAMS}

    # Refuse to mix hyperparameters inside one run directory.
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"{run_dir} was created with different hyperparameters "
                             f"(saved vs requested): {diff}. Use another --run-name.")
    cfg_path.write_text(json.dumps({**config, "fid_samples": args.fid_samples}, indent=2))

    print(f"Run '{args.run_name}' on {device}: {config}, epochs={args.epochs}")
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = False

    G = Generator(latent_dim=args.noise_dim).to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)
    criterion = nn.BCEWithLogitsLoss()
    betas = (args.beta1, args.beta2)
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=betas)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=betas)

    loader_gen = torch.Generator().manual_seed(args.seed)
    history, start_epoch, best_fid = [], 0, float("inf")

    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if last_path.exists():
        # load on the CPU: RNG states must stay CPU ByteTensors; load_state_dict moves the rest
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        set_rng_state(ckpt["rng"], loader_gen)
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        best_fid = min(h["val_fid"] for h in history)
        write_log(run_dir / "log.csv", history)  # drop rows written after the last checkpoint
        print(f"Resuming after epoch {ckpt['epoch']} (best val FID so far {best_fid:.2f})")

    need_training = start_epoch < args.epochs
    if need_training or args.final_eval:
        data = load_splits(args.data_dir)
        print(f"Data: train {len(data['train']):,}, val {len(data['val']):,}, test {len(data['test']):,}")
        fid = FID(device, Path(args.out_dir) / "_fid_cache")
        val_ref = fid.reference_stats("val", data["val"])

    if need_training:
        loader = DataLoader(TensorDataset(data["train"]), batch_size=args.batch_size, shuffle=True,
                            drop_last=True, generator=loader_gen, num_workers=args.workers)

    for epoch in range(start_epoch, args.epochs):
        G.train()
        D.train()
        t0 = time.perf_counter()
        sums = torch.zeros(4, device=device)  # loss_d, loss_g, D(real), D(fake)
        n = 0
        for (real_u8,) in loader:
            real = real_u8.to(device).float() / 127.5 - 1  # uint8 [0,255] -> [-1,1]
            b = real.size(0)

            # discriminator
            opt_d.zero_grad()
            real_logits = D(real)
            loss_real = criterion(real_logits, torch.ones(b, device=device))
            z = torch.randn(b, args.noise_dim, 1, 1, device=device)
            fake = G(z)
            fake_logits = D(fake.detach())
            loss_fake = criterion(fake_logits, torch.zeros(b, device=device))
            loss_d = loss_real + loss_fake
            loss_d.backward()
            opt_d.step()

            # generator
            opt_g.zero_grad()
            loss_g = criterion(D(fake), torch.ones(b, device=device))
            loss_g.backward()
            opt_g.step()

            with torch.no_grad():
                sums += torch.stack([loss_d, loss_g, torch.sigmoid(real_logits).mean(),
                                     torch.sigmoid(fake_logits).mean()])
            n += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.perf_counter() - t0
        means = (sums / n).tolist()

        t1 = time.perf_counter()
        samples = generate_u8(G, args.fid_samples, args.noise_dim, device,
                              seed=args.seed * 100_003 + epoch, batch_size=args.batch_size)
        val_fid = fid.score(samples, val_ref)
        fid_time = time.perf_counter() - t1

        row = {"epoch": epoch, "loss_d": round(means[0], 5), "loss_g": round(means[1], 5),
               "loss_d_last": round(loss_d.item(), 5), "loss_g_last": round(loss_g.item(), 5),
               "d_real": round(means[2], 5), "d_fake": round(means[3], 5),
               "val_fid": round(val_fid, 4), "epoch_time_s": round(train_time, 2),
               "fid_time_s": round(fid_time, 2)}
        history.append(row)

        state = {"epoch": epoch, "G": G.state_dict(), "D": D.state_dict(),
                 "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                 "history": history, "config": config}
        if val_fid < best_fid:
            best_fid = val_fid
            atomic_save({"epoch": epoch, "G": G.state_dict(), "val_fid": val_fid, "config": config}, best_path)
        atomic_save({**state, "rng": rng_state(loader_gen)}, last_path)
        write_log(run_dir / "log.csv", history)
        if args.grid_every and ((epoch + 1) % args.grid_every == 0 or epoch + 1 == args.epochs):
            save_grid(G, run_dir / f"samples_epoch_{epoch:03d}.png", args.noise_dim, device, seed=12345)

        print(f"epoch {epoch:03d}  loss_d {means[0]:.3f}  loss_g {means[1]:.3f}  "
              f"D(x) {means[2]:.2f}  D(G(z)) {means[3]:.2f}  val FID {val_fid:.2f}"
              f"{' *' if val_fid <= best_fid else ''}  ({train_time:.0f}s + {fid_time:.0f}s FID)", flush=True)

    if not history:
        raise SystemExit("No epochs run.")
    summary = summarize(history)
    summary["config"] = config

    if args.final_eval:
        best = torch.load(best_path, map_location=device, weights_only=False)
        G.load_state_dict(best["G"])
        print(f"Final eval with epoch {best['epoch']} weights (val FID {best['val_fid']:.2f})...")
        trainval_ref = fid.reference_stats("trainval", torch.cat([data["train"], data["val"]]))
        test_ref = fid.reference_stats("test", data["test"])
        samples = generate_u8(G, args.final_samples, args.noise_dim, device,
                              seed=args.seed * 100_003 + 99_991, batch_size=args.batch_size)
        mu, sigma = fid.stats(samples)  # same 10k samples for both scores, as in the notebook
        from pytorch_fid.fid_score import calculate_frechet_distance
        fid_tv = float(calculate_frechet_distance(mu, sigma, *trainval_ref))
        fid_test = float(calculate_frechet_distance(mu, sigma, *test_ref))
        with open(run_dir / "final_fid.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "fid", "weights_epoch"])
            w.writerow(["train+val", round(fid_tv, 4), best["epoch"]])
            w.writerow(["test", round(fid_test, 4), best["epoch"]])
        summary.update(final_fid_trainval=fid_tv, final_fid_test=fid_test, final_weights_epoch=best["epoch"])
        print(f"Final FID  train+val: {fid_tv:.2f}   test: {fid_test:.2f}")

    (run_dir / "done.json").write_text(json.dumps(summary, indent=2))
    print(f"Done: best val FID {summary['best_val_fid']:.2f} at epoch {summary['best_epoch']}, "
          f"mean of last 5 {summary['mean_last5_val_fid']:.2f}")


if __name__ == "__main__":
    main()
