"""Train the VAE from notebook/VAE_training.ipynb with configurable hyperparameters.

    python tools/train_vae.py --run-name baseline --epochs 50
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from train_gan import (FID, atomic_save, load_splits, replace_with_retry, rng_state,
                       seed_everything, set_rng_state)

REPO = Path(__file__).resolve().parent.parent

HPARAMS = ("lr", "lr_min", "batch_size", "latent_dim", "kl_beta", "kl_warmup", "flip", "epochs", "seed")

LOG_FIELDS = ["epoch", "lr", "beta", "train_recon", "train_kl", "val_recon", "val_kl",
              "val_fid", "epoch_time_s", "fid_time_s"]


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x):
        x = torch.flatten(self.convs(x), start_dim=1)
        return self.fc_mu(x), self.fc_logvar(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.deconvs = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Tanh(),
        )

    def forward(self, z):
        return self.deconvs(self.fc(z).view(-1, 256, 4, 4))


class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decoder(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    b = x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / b
    recon_loss = F.mse_loss(recon, x, reduction="sum") / b
    return recon_loss + beta * kl, recon_loss, kl


@torch.no_grad()
def generate_u8(model, n, device, seed, batch_size=500):
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, n, batch_size):
        z = torch.randn(min(batch_size, n - i), model.latent_dim, device=device, generator=gen)
        out.append(((model.decoder(z) + 1) * 127.5).clamp(0, 255).round().to(torch.uint8).cpu())
    model.train(was_training)
    return torch.cat(out)


def save_grid(model, path, device, seed):
    from torchvision.utils import save_image
    save_image(generate_u8(model, 64, device, seed, 64).float() / 255.0, path, nrow=8)


def write_log(path, history):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(history)
    try:
        replace_with_retry(tmp, path)
    except PermissionError:
        print(f"warning: could not update {path} (file locked); will retry next epoch", flush=True)


def summarize(history):
    fids = [h["val_fid"] for h in history]
    best = min(history, key=lambda h: h["val_fid"])
    return {"epochs": len(history), "best_val_fid": best["val_fid"], "best_epoch": best["epoch"],
            "mean_last5_val_fid": float(np.mean(fids[-5:])), "final_val_fid": fids[-1]}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=50, help="length of training AND of the cosine schedule")
    ap.add_argument("--lr", type=float, default=1e-3, help="peak LR of the cosine schedule")
    ap.add_argument("--lr-min", type=float, default=1e-5, help="final LR of the cosine schedule")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--latent-dim", type=int, default=128)
    ap.add_argument("--kl-beta", type=float, default=1.0, help="KL weight after warm-up")
    ap.add_argument("--kl-warmup", type=int, default=5, help="epochs to ramp the KL weight up")
    ap.add_argument("--no-flip", dest="flip", action="store_false", help="disable random horizontal flips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=str(REPO / "data" / "processed"))
    ap.add_argument("--out-dir", default=str(REPO / "runs_vae"))
    ap.add_argument("--fid-samples", type=int, default=5000)
    ap.add_argument("--grid-every", type=int, default=10)
    ap.add_argument("--final-eval", action="store_true",
                    help="after training: best-val-FID weights, 10k samples, FID vs train+val and vs test")
    ap.add_argument("--final-samples", type=int, default=10_000)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in HPARAMS}

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"{run_dir} was created with different settings (saved vs requested): "
                             f"{diff}. Use another --run-name.")
    cfg_path.write_text(json.dumps({**config, "fid_samples": args.fid_samples}, indent=2))

    print(f"Run '{args.run_name}' on {device}: {config}")
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = False

    def lr_at(epoch):
        t = epoch / max(1, args.epochs - 1)
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(t * math.pi))

    model = VAE(args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader_gen = torch.Generator().manual_seed(args.seed)
    history, start_epoch, best_fid = [], 0, float("inf")

    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        set_rng_state(ckpt["rng"], loader_gen)
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        best_fid = min(h["val_fid"] for h in history)
        write_log(run_dir / "log.csv", history)
        print(f"Resuming after epoch {ckpt['epoch']} (best val FID so far {best_fid:.2f})")

    need_training = start_epoch < args.epochs
    if need_training or args.final_eval:
        data = load_splits(args.data_dir)
        print(f"Data: train {len(data['train']):,}, val {len(data['val']):,}, test {len(data['test']):,}")
        fid = FID(device, Path(args.out_dir) / "_fid_cache")
        val_ref = fid.reference_stats("val", data["val"])
    if need_training:
        train_loader = DataLoader(TensorDataset(data["train"]), batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, generator=loader_gen)
        val_loader = DataLoader(TensorDataset(data["val"]), batch_size=args.batch_size, shuffle=False)

    for epoch in range(start_epoch, args.epochs):
        lr = lr_at(epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        beta = args.kl_beta * min(1.0, (epoch + 1) / args.kl_warmup)

        model.train()
        t0 = time.perf_counter()
        sums = torch.zeros(2, device=device)
        for (batch,) in train_loader:
            x = batch.to(device, non_blocking=True).float() / 127.5 - 1.0
            if args.flip:
                flip = torch.rand(x.size(0), 1, 1, 1, device=device) < 0.5
                x = torch.where(flip, x.flip(3), x)
            recon, mu, logvar = model(x)
            loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += torch.stack([recon_loss.detach(), kl.detach()])
        train_recon, train_kl = (sums / len(train_loader)).tolist()

        model.eval()
        vsums = torch.zeros(2, device=device)
        with torch.no_grad():
            for (batch,) in val_loader:
                x = batch.to(device, non_blocking=True).float() / 127.5 - 1.0
                recon, mu, logvar = model(x)
                _, recon_loss, kl = vae_loss(recon, x, mu, logvar)
                vsums += torch.stack([recon_loss, kl])
        val_recon, val_kl = (vsums / len(val_loader)).tolist()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.perf_counter() - t0

        if not all(math.isfinite(v) for v in (train_recon, train_kl, val_recon, val_kl)):
            raise SystemExit(f"Non-finite loss at epoch {epoch}: train recon {train_recon} kl {train_kl}")

        t1 = time.perf_counter()
        val_fid = fid.score(generate_u8(model, args.fid_samples, device, seed=args.seed * 100_003 + epoch),
                            val_ref)
        fid_time = time.perf_counter() - t1

        row = {"epoch": epoch, "lr": float(f"{lr:.6g}"), "beta": round(beta, 4),
               "train_recon": round(train_recon, 3), "train_kl": round(train_kl, 3),
               "val_recon": round(val_recon, 3), "val_kl": round(val_kl, 3),
               "val_fid": round(val_fid, 4), "epoch_time_s": round(train_time, 2), "fid_time_s": round(fid_time, 2)}
        history.append(row)

        if val_fid < best_fid:
            best_fid = val_fid
            atomic_save({"epoch": epoch, "model": model.state_dict(), "val_fid": val_fid, "config": config},
                        best_path)
        atomic_save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                     "history": history, "config": config, "rng": rng_state(loader_gen)}, last_path)
        write_log(run_dir / "log.csv", history)
        if args.grid_every and ((epoch + 1) % args.grid_every == 0 or epoch + 1 == args.epochs):
            save_grid(model, run_dir / f"samples_epoch_{epoch:03d}.png", device, seed=12345)

        print(f"epoch {epoch:03d}  lr {lr:.1e}  beta {beta:.2f}  train recon {train_recon:.1f} kl {train_kl:.1f}  "
              f"val recon {val_recon:.1f} kl {val_kl:.1f}  val FID {val_fid:.2f}"
              f"{' *' if val_fid <= best_fid else ''}  ({train_time:.0f}s + {fid_time:.0f}s FID)", flush=True)

    if not history:
        raise SystemExit("No epochs run.")
    summary = summarize(history)
    summary["config"] = config

    if args.final_eval:
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        print(f"Final eval with epoch {best['epoch']} weights (val FID {best['val_fid']:.2f})...")
        trainval_ref = fid.reference_stats("trainval", torch.cat([data["train"], data["val"]]))
        test_ref = fid.reference_stats("test", data["test"])
        samples = generate_u8(model, args.final_samples, device, seed=args.seed * 100_003 + 99_991)
        mu, sigma = fid.stats(samples)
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
