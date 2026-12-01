"""Run the one-factor-at-a-time (OFAT) VAE hyperparameter sweep.

Every config is the notebook's VAE with ONE hyperparameter changed. Runs go one after
another through tools/train_vae.py; finished runs are skipped and an interrupted run
resumes from its last checkpoint, so it is safe to stop (Ctrl+C) and re-run.

    python tools/sweep_vae.py --list
    python tools/sweep_vae.py --seed-repeats 2          # screening: every config, 50 epochs
    python tools/sweep_vae.py --only lr_2e-3 kl_beta_0.5

The cosine LR schedule spans --epochs, so screening runs use a compressed 50-epoch
schedule. To confirm winners at full length, run them again under new names, e.g.
    python tools/train_vae.py --run-name lr_2e-3_e200 --lr 2e-3 --epochs 200 --final-eval
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from sweep_gan import fmt_value, keep_awake

REPO = Path(__file__).resolve().parent.parent

BASELINE = {"lr": 1e-3, "batch_size": 128, "latent_dim": 128, "kl_beta": 1.0, "flip": True}

GRID = {
    "lr": [5e-4, 2e-3],
    "batch_size": [64, 256],
    "latent_dim": [64, 256],
    "kl_beta": [0.5, 2.0],
    "flip": [False],
}

FLAGS = {"lr": "--lr", "batch_size": "--batch-size", "latent_dim": "--latent-dim", "kl_beta": "--kl-beta"}


def run_name(hp, v):
    if hp == "flip":
        return "flip_on" if v else "flip_off"
    return f"{hp}_{fmt_value(v)}"


def plan(seed_repeats):
    runs = [("baseline", {})]
    for hp, values in GRID.items():
        for v in values:
            runs.append((run_name(hp, v), {hp: v}))
    for i in range(1, seed_repeats + 1):
        runs.append((f"baseline_seed{i}", {"seed": i}))
    return runs


def status(run_dir, epochs):
    done = run_dir / "done.json"
    if done.exists() and json.loads(done.read_text())["epochs"] >= epochs:
        return "done"
    if (run_dir / "last.pt").exists():
        return "partial"
    return "todo"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-repeats", type=int, default=0)
    ap.add_argument("--only", nargs="+", metavar="RUN")
    ap.add_argument("--out-dir", default=str(REPO / "runs_vae"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("train_args", nargs=argparse.REMAINDER, help="extra args after -- go to train_vae.py")
    args = ap.parse_args()

    runs = plan(args.seed_repeats)
    if args.only:
        candidates = plan(max(args.seed_repeats, 9))
        unknown = set(args.only) - {n for n, _ in candidates}
        if unknown:
            sys.exit(f"Unknown run name(s): {sorted(unknown)}. Known: {[n for n, _ in plan(0)]} "
                     f"and baseline_seed1..9")
        runs = [r for r in candidates if r[0] in args.only]

    out = Path(args.out_dir)
    print(f"{'run':<20}{'status':<10}overrides  ({args.epochs} epochs)")
    for name, over in runs:
        print(f"{name:<20}{status(out / name, args.epochs):<10}{over or '(baseline)'}")
    if args.list:
        return

    extra = [a for a in args.train_args if a != "--"]
    keep_awake()
    failed = []
    for name, over in runs:
        if status(out / name, args.epochs) == "done" and not args.final_eval:
            print(f"\n=== {name}: already done, skipping")
            continue
        cfg = {**BASELINE, "seed": args.seed, **over}
        cmd = [sys.executable, str(REPO / "tools" / "train_vae.py"), "--run-name", name,
               "--epochs", str(args.epochs), "--out-dir", str(out), "--seed", str(cfg["seed"])]
        for hp, flag in FLAGS.items():
            cmd += [flag, repr(cfg[hp])]
        if not cfg["flip"]:
            cmd.append("--no-flip")
        if args.final_eval:
            cmd.append("--final-eval")
        cmd += extra
        print(f"\n=== {name}: {over or 'baseline'}", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"!!! {name} failed; continuing with the next run", flush=True)
            failed.append(name)

    if failed:
        sys.exit(f"\nFailed runs: {failed}")
    print("\nSweep finished.")


if __name__ == "__main__":
    main()
