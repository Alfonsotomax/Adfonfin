"""Run the one-factor-at-a-time (OFAT) GAN hyperparameter sweep.

Every config is the baseline with ONE hyperparameter changed. Runs go one after
another through tools/train_gan.py; finished runs are skipped and an interrupted
run resumes from its last checkpoint, so it is safe to stop (Ctrl+C) and re-run.

    python tools/sweep_gan.py --list                  # show the plan and what is done
    python tools/sweep_gan.py                         # screening: every config, 50 epochs
    python tools/sweep_gan.py --only lr_4e-4 beta1_0.0
    python tools/sweep_gan.py --only baseline lr_4e-4 --epochs 200 --final-eval   # extend the winners

Extending a 50-epoch run to 200 continues the same run (constant LR, so this is the
same as training 200 epochs from the start). It overwrites that run's done.json; the
50-epoch numbers stay in log.csv and compare_sweep.py reads them from there.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

BASELINE = {"lr": 2e-4, "batch_size": 128, "beta1": 0.5, "noise_dim": 100}

# hyperparameter -> values to test (the baseline value is the shared control run)
GRID = {
    "lr": [1e-4, 4e-4],
    "batch_size": [64, 256],
    "beta1": [0.0, 0.9],
    "noise_dim": [64, 128],
}


def fmt_value(v):
    """1e-4 -> '1e-4', 0.0 -> '0.0', 0.9 -> '0.9', 64 -> '64'."""
    if isinstance(v, float) and 0 < v < 1e-2:
        return f"{v:.0e}".replace("e-0", "e-")
    return str(v)


def plan(seed_repeats):
    """List of (run_name, overrides) in the order they will run."""
    runs = [("baseline", {})]
    for hp, values in GRID.items():
        for v in values:
            runs.append((f"{hp}_{fmt_value(v)}", {hp: v}))
    for i in range(1, seed_repeats + 1):  # extra baseline seeds to measure seed-to-seed noise
        runs.append((f"baseline_seed{i}", {"seed": i}))
    return runs


def keep_awake():
    """Ask Windows not to idle-sleep while this process runs (released when it exits).
    Changes no power settings; closing the lid or choosing Sleep still sleeps."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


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
    ap.add_argument("--seed-repeats", type=int, default=0,
                    help="also run the baseline with this many extra seeds (1, 2, ...)")
    ap.add_argument("--only", nargs="+", metavar="RUN", help="run only these run names")
    ap.add_argument("--out-dir", default=str(REPO / "runs"))
    ap.add_argument("--list", action="store_true", help="print the plan and status, then exit")
    ap.add_argument("--final-eval", action="store_true", help="pass --final-eval to each run")
    ap.add_argument("train_args", nargs=argparse.REMAINDER,
                    help="extra args after -- go to train_gan.py (e.g. -- --data-dir D:/data)")
    args = ap.parse_args()

    runs = plan(args.seed_repeats)
    if args.only:
        # --only may name extra baseline seeds (baseline_seed1..9) without --seed-repeats
        candidates = plan(max(args.seed_repeats, 9))
        unknown = set(args.only) - {name for name, _ in candidates}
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
        cmd = [sys.executable, str(REPO / "tools" / "train_gan.py"), "--run-name", name,
               "--epochs", str(args.epochs), "--out-dir", str(out),
               "--lr", repr(cfg["lr"]), "--batch-size", str(cfg["batch_size"]),
               "--beta1", repr(cfg["beta1"]), "--noise-dim", str(cfg["noise_dim"]),
               "--seed", str(cfg["seed"])]
        if args.final_eval:
            cmd.append("--final-eval")
        cmd += extra
        print(f"\n=== {name}: {over or 'baseline'}", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"!!! {name} failed; continuing with the next run", flush=True)
            failed.append(name)

    if failed:
        sys.exit(f"\nFailed runs: {failed}")
    print("\nSweep finished. Compare with: python tools/compare_sweep.py")


if __name__ == "__main__":
    main()
