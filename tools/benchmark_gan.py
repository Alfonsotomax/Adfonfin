"""Time the project's DCGAN on this machine and project how long a full run takes.

Uses random data with the real dataset's shape, so it needs no download.
Run it on your machine and in Colab (T4) to compare them:

    python tools/benchmark_gan.py
    python tools/benchmark_gan.py --batch-size 64 --epochs 100
"""
import argparse
import os
import platform
import time

import torch
import torch.nn as nn

TRAIN_IMAGES = 72_473      # size of the train split
FID_IMAGES = 5_000 + 1_907  # per-epoch FID: 5k generated samples + val reference


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, 0),
        )

    def forward(self, x):
        return self.net(x).view(-1)


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0), nn.BatchNorm2d(512), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def print_hardware(device):
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}")
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"CPU cores: {os.cpu_count()}")
    try:
        import psutil
        print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB "
              f"(the dataset needs ~1 GB as uint8)")
    except ImportError:
        pass
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB VRAM")
    elif device.type == "mps":
        print("GPU: Apple Silicon (MPS)")
    else:
        print("GPU: none found, running on CPU")
    print(f"Device used: {device}\n")


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def bench_train(device, batch_size, steps, warmup):
    G, D = Generator().to(device), Discriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    loss_fn = nn.BCEWithLogitsLoss()
    real_u8 = torch.randint(0, 256, (batch_size, 3, 64, 64), dtype=torch.uint8)
    ones = torch.ones(batch_size, device=device)
    zeros = torch.zeros(batch_size, device=device)

    def step():
        real = real_u8.to(device).float() / 127.5 - 1  # same CPU->GPU copy as the notebook
        opt_d.zero_grad()
        fake = G(torch.randn(batch_size, 100, 1, 1, device=device))
        loss_d = loss_fn(D(real), ones) + loss_fn(D(fake.detach()), zeros)
        loss_d.backward()
        opt_d.step()
        opt_g.zero_grad()
        loss_fn(D(fake), ones).backward()
        opt_g.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync(device)
    per_step = (time.perf_counter() - t0) / steps
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    return per_step, peak


def bench_fid(device, n_batches=4, batch=50):
    """Time Inception-v3 forward passes at 299x299, the cost behind each FID score."""
    try:
        from torchvision.models import inception_v3
    except ImportError:
        return None
    net = inception_v3(weights=None, aux_logits=True, init_weights=False).to(device).eval()
    x = torch.randn(batch, 3, 299, 299, device=device)
    with torch.no_grad():
        net(x)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(n_batches):
            net(x)
        sync(device)
    return (time.perf_counter() - t0) / (n_batches * batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--steps", type=int, default=50, help="timed training steps")
    ap.add_argument("--skip-fid", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    print_hardware(device)

    warmup = 3 if device.type == "cpu" else 10
    steps = min(args.steps, 10) if device.type == "cpu" else args.steps
    per_step, peak = bench_train(device, args.batch_size, steps, warmup)
    steps_per_epoch = TRAIN_IMAGES // args.batch_size
    epoch_train = per_step * steps_per_epoch

    print(f"Training (batch {args.batch_size}): {1 / per_step:.1f} steps/s, "
          f"{args.batch_size / per_step:,.0f} images/s")
    if peak is not None:
        print(f"Peak GPU memory: {peak:.2f} GB")
    print(f"One epoch ({steps_per_epoch} steps): {fmt(epoch_train)}")

    epoch_fid = 0.0
    if not args.skip_fid:
        per_img = bench_fid(device)
        if per_img is not None:
            epoch_fid = per_img * FID_IMAGES
            print(f"Per-epoch FID (~{FID_IMAGES:,} Inception passes, excl. PNG writing): "
                  f"{fmt(epoch_fid)}")

    total = (epoch_train + epoch_fid) * args.epochs
    print(f"\nEstimated {args.epochs}-epoch run: {fmt(total)} "
          f"({fmt(epoch_train * args.epochs)} training"
          + (f" + {fmt(epoch_fid * args.epochs)} FID)" if epoch_fid else ")"))


if __name__ == "__main__":
    main()
