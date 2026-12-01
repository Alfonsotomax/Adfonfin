"""Compare the GAN or VAE hyperparameter runs: FID-vs-epoch plots and a summary table.

    python tools/compare_sweep.py                    # GAN, compare at 50 epochs (the screening budget)
    python tools/compare_sweep.py --epochs 200
    python tools/compare_sweep.py --reference-csv path/to/fid_history.csv   # old notebook baseline
    python tools/compare_sweep.py --model vae --out-dir runs_vae

Each run is scored on its first --epochs epochs only, so a run extended to 200
epochs is still compared fairly at 50. Runs that have not reached --epochs yet
are shown in the plots but marked incomplete in the table.

Writes to runs/_compare/: summary.csv, summary.md, fid_curves.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
MODELS = {
    "gan": {"name": "GAN",
            "baseline": {"lr": 2e-4, "batch_size": 128, "beta1": 0.5, "noise_dim": 100},
            "labels": {"lr": "Learning rate", "batch_size": "Batch size", "beta1": "Adam beta1",
                       "noise_dim": "Noise dimension"}},
    "vae": {"name": "VAE",
            "baseline": {"lr": 1e-3, "batch_size": 128, "latent_dim": 128, "kl_beta": 1.0, "flip": True},
            "labels": {"lr": "Peak learning rate", "batch_size": "Batch size", "latent_dim": "Latent dimension",
                       "kl_beta": "KL weight (beta)", "flip": "Horizontal-flip augmentation"}},
}
# set from --model in main()
MODEL_NAME, BASELINE, HP_LABELS = "GAN", MODELS["gan"]["baseline"], MODELS["gan"]["labels"]


def fv(v):
    """Display a hyperparameter value: bools as on/off, numbers compactly."""
    if isinstance(v, (bool, np.bool_)):
        return "on" if v else "off"
    return f"{v:g}"

# Categorical slots 1-3 of the reference palette, in fixed order:
# baseline, lower value, higher value.
C_BASE, C_LOW, C_HIGH = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load_runs(out_dir):
    runs = []
    for d in sorted(Path(out_dir).iterdir()):
        if not (d / "config.json").exists() or not (d / "log.csv").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        log = pd.read_csv(d / "log.csv")
        if log.empty:
            continue
        changed = {k: cfg[k] for k in BASELINE if cfg[k] != BASELINE[k]}
        if len(changed) > 1:
            print(f"skipping {d.name}: changes more than one hyperparameter {changed}")
            continue
        runs.append({"name": d.name, "cfg": cfg, "log": log,
                     "hp": next(iter(changed), None), "value": next(iter(changed.values()), None)})
    return runs


def score(log, epochs):
    sub = log[log["epoch"] < epochs]
    best = sub.loc[sub["val_fid"].idxmin()]
    return {"epochs_run": len(sub), "complete": len(sub) >= epochs,
            "best_val_fid": best["val_fid"], "best_epoch": int(best["epoch"]),
            "mean_last5_val_fid": sub["val_fid"].tail(5).mean(),
            "final_val_fid": sub["val_fid"].iloc[-1],
            "train_min": sub["epoch_time_s"].sum() / 60}


def build_table(runs, epochs, seed):
    rows = []
    for r in runs:
        rows.append({"run": r["name"], "hyperparameter": r["hp"] or "(baseline)",
                     "value": r["value"] if r["hp"] else "", "seed": r["cfg"]["seed"],
                     **score(r["log"], epochs)})
    df = pd.DataFrame(rows)
    base = df[(df["hyperparameter"] == "(baseline)") & (df["seed"] == seed)]
    if len(base):
        for col in ("best_val_fid", "mean_last5_val_fid"):
            df[f"{col}_vs_baseline"] = df[col] - base.iloc[0][col]
    order = {"(baseline)": 0, **{hp: i + 1 for i, hp in enumerate(BASELINE)}}
    df["_o"] = df["hyperparameter"].map(order)
    df["_v"] = pd.to_numeric(df["value"], errors="coerce").fillna(-np.inf)
    return df.sort_values(["_o", "_v", "seed"]).drop(columns=["_o", "_v"]).reset_index(drop=True)


def seed_noise(df):
    """Spread of the baseline metrics across seeds, if repeats exist."""
    base = df[df["hyperparameter"] == "(baseline)"]
    if len(base) < 2:
        return None
    return {c: (base[c].mean(), base[c].std(ddof=1), len(base)) for c in ("best_val_fid", "mean_last5_val_fid")}


def plot(runs, epochs, seed, reference, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    ncols = 2 if len(BASELINE) <= 4 else 3
    nrows = -(-len(BASELINE) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.25 * nrows), sharex=True, sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for ax in axes.flat[len(BASELINE):]:
        ax.set_visible(False)
    base_runs = [r for r in runs if r["hp"] is None]
    main_base = next((r for r in base_runs if r["cfg"]["seed"] == seed), None)

    for ax, hp in zip(axes.flat, BASELINE):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        if reference is not None:
            ref = reference[reference["epoch"] < epochs]
            ax.plot(ref["epoch"], ref["fid"], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)),
                    label="notebook baseline (old run)")
        for r in base_runs:
            if r is main_base:
                continue
            lg = r["log"][r["log"]["epoch"] < epochs]
            ax.plot(lg["epoch"], lg["val_fid"], color=C_BASE, linewidth=1, alpha=0.45,
                    label=f"baseline, seed {r['cfg']['seed']}")
        if main_base:
            lg = main_base["log"][main_base["log"]["epoch"] < epochs]
            ax.plot(lg["epoch"], lg["val_fid"], color=C_BASE, linewidth=2,
                    label=f"baseline ({hp} = {fv(BASELINE[hp])})")

        variants = sorted((r for r in runs if r["hp"] == hp), key=lambda r: r["value"])
        for r in variants:
            color = C_LOW if r["value"] < BASELINE[hp] else C_HIGH
            lg = r["log"][r["log"]["epoch"] < epochs]
            ax.plot(lg["epoch"], lg["val_fid"], color=color, linewidth=2, label=f"{hp} = {fv(r['value'])}")
            best = lg.loc[lg["val_fid"].idxmin()]
            ax.plot(best["epoch"], best["val_fid"], "o", markersize=8, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        if main_base:
            lg = main_base["log"][main_base["log"]["epoch"] < epochs]
            best = lg.loc[lg["val_fid"].idxmin()]
            ax.plot(best["epoch"], best["val_fid"], "o", markersize=8, color=C_BASE,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)

        ax.set_title(HP_LABELS[hp], loc="left", fontsize=12, color=INK, fontweight="bold")
        ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)

    all_fids = np.concatenate([r["log"][r["log"]["epoch"] < epochs]["val_fid"].to_numpy() for r in runs])
    top = min(np.percentile(all_fids, 98) * 1.05, all_fids.max())  # keep early-epoch spikes from flattening the plot
    for i, ax in enumerate(axes.flat[:len(BASELINE)]):
        ax.set_ylim(max(0, all_fids.min() * 0.9), top)
        ax.set_xlim(-0.5, epochs - 0.5)
        ax.set_xlabel("epoch")
        ax.xaxis.set_tick_params(labelbottom=True)
        if i % ncols == 0:
            ax.set_ylabel("val FID (lower is better)")
    fig.suptitle(f"{MODEL_NAME} one-factor-at-a-time sweep: val FID per epoch (first {epochs} epochs; dot = best)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def to_markdown(df, noise, epochs):
    cols = ["run", "hyperparameter", "value", "seed", "epochs_run", "best_val_fid", "best_epoch",
            "mean_last5_val_fid", "best_val_fid_vs_baseline", "mean_last5_val_fid_vs_baseline"]
    cols = [c for c in cols if c in df]
    head = ["Run", "Hyperparameter", "Value", "Seed", "Epochs", "Best val FID", "Best epoch",
            "Mean last 5", "Δ best vs baseline", "Δ last-5 vs baseline"][:len(cols)]
    lines = [f"# {MODEL_NAME} hyperparameter sweep: results at {epochs} epochs", "",
             "Lower FID is better. Δ is the change from the seed-0 baseline (negative = better).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "value":
                v = fv(v) if not (isinstance(v, str) and v == "") else ""
            elif isinstance(v, float):
                v = f"{v:+.2f}" if c.endswith("_vs_baseline") else f"{v:.2f}"
            if c == "epochs_run" and not r["complete"]:
                v = f"{v} (incomplete)"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    if noise:
        lines += ["", "Seed-to-seed noise (baseline repeats): " + "; ".join(
            f"{c}: mean {m:.2f}, std {s:.2f} over {n} seeds" for c, (m, s, n) in noise.items()),
                  "Differences smaller than about 2 std are within seed noise."]
    else:
        lines += ["", "No baseline seed repeats yet, so seed-to-seed noise is unknown; "
                      "treat small differences with caution."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), default="gan")
    ap.add_argument("--epochs", type=int, default=50, help="compare on the first N epochs of each run")
    ap.add_argument("--seed", type=int, default=0, help="seed of the main baseline run")
    ap.add_argument("--out-dir", default=str(REPO / "runs"))
    ap.add_argument("--reference-csv", help="notebook fid_history.csv (columns epoch,fid) to overlay")
    args = ap.parse_args()
    global MODEL_NAME, BASELINE, HP_LABELS
    m = MODELS[args.model]
    MODEL_NAME, BASELINE, HP_LABELS = m["name"], m["baseline"], m["labels"]

    runs = load_runs(args.out_dir)
    if not runs:
        raise SystemExit(f"No runs with config.json and log.csv found in {args.out_dir}")
    reference = pd.read_csv(args.reference_csv) if args.reference_csv else None

    df = build_table(runs, args.epochs, args.seed)
    noise = seed_noise(df)
    dest = Path(args.out_dir) / "_compare"
    dest.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(dest / "summary.csv", index=False)
    md = to_markdown(df, noise, args.epochs)
    (dest / "summary.md").write_text(md, encoding="utf-8")
    plot(runs, args.epochs, args.seed, reference, dest / "fid_curves.png")
    print(md)
    print(f"Wrote {dest / 'summary.csv'}, {dest / 'summary.md'}, {dest / 'fid_curves.png'}")


if __name__ == "__main__":
    main()
