"""Aggregate repeated training runs: mean ± std table + confusion-matrix plots.

Expects the layout written by train.main:  <runs>/<model>/run_<i>/{test_report.txt, history.csv}
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from hns_projekt2.train.models import MODEL_NAMES, MODELS_KEYS

# Sequential single-hue ramp (blue, light -> dark): cell colour = share of the true class
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
])
TEXT_DARK, TEXT_LIGHT, TEXT_MUTED = "#191919", "#ffffff", "#666666"


def parse_report(path: Path) -> tuple[dict, list[str], np.ndarray]:
    """Read sklearn's classification_report text + the confusion matrix printed under it."""
    text = path.read_text()
    report, _, cm_text = text.partition("[[")

    metrics, classes = {}, []
    for line in report.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "accuracy":                      # "accuracy  0.9986  2943"
            metrics["test_acc"] = float(tokens[1])
        elif tokens[0] == "macro":                       # "macro avg  p  r  f1  support"
            metrics["macro_f1"] = float(tokens[4])
        elif len(tokens) == 5 and tokens[0] not in ("precision", "weighted"):
            name, p, r, f1, _ = tokens                   # "bad_wear  p  r  f1  support"
            classes.append(name)
            metrics |= {f"{name}_precision": float(p), f"{name}_recall": float(r), f"{name}_f1": float(f1)}

    counts = [int(n) for n in re.findall(r"\d+", cm_text)]
    k = len(classes)
    cm = np.array(counts[: k * k]).reshape(k, k)        # rows = true, cols = predicted
    return metrics, classes, cm


def collect(runs_dir: Path):
    rows, cms, classes = [], {}, None
    model_order = [m for m in MODELS_KEYS if (runs_dir / m).is_dir()]
    model_order += sorted(p.name for p in runs_dir.iterdir() if p.is_dir() and p.name not in model_order)

    for model in model_order:
        for run in sorted((runs_dir / model).glob("run_*")):
            report = run / "test_report.txt"
            if not report.exists():
                continue
            metrics, classes, cm = parse_report(report)
            history = run / "history.csv"
            if history.exists():
                h = pd.read_csv(history)
                metrics |= {"best_val_acc": h["val_acc"].max(), "sec_per_epoch": h["seconds"].mean()}
            rows.append({"model": model, "run": run.name, **metrics})
            cms.setdefault(model, []).append(cm)
    return pd.DataFrame(rows), cms, classes


def plot_confusion_matrices(cms: dict, classes: list[str], df: pd.DataFrame, out: Path):
    models = list(cms)
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 4.0),
                             squeeze=False, constrained_layout=True)
    k = len(classes)

    for ax, model in zip(axes[0], models):
        stack = np.stack(cms[model])                     # [runs, k, k]
        mean = stack.mean(0)
        std = stack.std(0, ddof=1) if len(stack) > 1 else np.zeros_like(mean)  # sample std, same as the table
        share = mean / mean.sum(1, keepdims=True)        # row-normalised: recall on the diagonal

        # pcolormesh with white edges = 2px gap between cells
        mesh = ax.pcolormesh(share, cmap=SEQ_BLUE, vmin=0, vmax=1, edgecolors="#ffffff", linewidth=2)
        ax.invert_yaxis()
        ax.set_aspect("equal")

        for i in range(k):
            for j in range(k):
                ink = TEXT_LIGHT if share[i, j] > 0.5 else TEXT_DARK
                count = f"{mean[i, j]:.1f}" + (f" ± {std[i, j]:.1f}" if len(stack) > 1 else "")
                ax.text(j + 0.5, i + 0.42, count, ha="center", va="center", fontsize=10, color=ink, weight="bold")
                ax.text(j + 0.5, i + 0.62, f"{share[i, j]:.2%}", ha="center", va="center", fontsize=9, color=ink)

        accs = df.loc[df.model == model, "test_acc"]
        ax.set_title(f"{MODEL_NAMES.get(model, model)}\nacc {accs.mean():.2%} ± {accs.std():.2%}"
                     f"  ({len(stack)} runs)", fontsize=10, color=TEXT_DARK)
        ax.set_xticks(np.arange(k) + 0.5, classes, fontsize=9, color=TEXT_DARK)
        ax.set_yticks(np.arange(k) + 0.5, classes, fontsize=9, color=TEXT_DARK, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=9, color=TEXT_MUTED)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0][0].set_ylabel("True", fontsize=9, color=TEXT_MUTED)
    cbar = fig.colorbar(mesh, ax=axes[0].tolist(), shrink=0.8, pad=0.02)
    cbar.set_label("Share of true class", fontsize=9, color=TEXT_MUTED)
    cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    cbar.outline.set_visible(False)
    fig.suptitle("Test confusion matrices: mean count ± std over runs", fontsize=11, color=TEXT_DARK)

    fig.savefig(out, dpi=200, facecolor="#ffffff")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Summarise repeated runs: mean ± std table + confusion matrices")
    parser.add_argument("-r", "--runs", type=str, default="runs", help="folder with <model>/run_<i>/ subfolders")
    parser.add_argument("-o", "--out", type=str, default=None, help="output folder (default: the runs folder)")
    args = parser.parse_args()

    runs_dir = Path(args.runs)
    out_dir = Path(args.out) if args.out else runs_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df, cms, classes = collect(runs_dir)
    if df.empty:
        raise SystemExit(f"No test_report.txt found under {runs_dir}/<model>/run_*/")

    df.to_csv(out_dir / "all_runs.csv", index=False)

    metric_cols = [c for c in df.columns if c not in ("model", "run")]
    order = list(dict.fromkeys(df.model))                # keep CNN -> ViT -> hybrid order
    agg = df.groupby("model", sort=False)[metric_cols].agg(["mean", "std"]).loc[order]
    agg.to_csv(out_dir / "summary.csv")

    # readable "mean ± std" table for the terminal
    pretty = pd.DataFrame(index=[MODEL_NAMES.get(m, m) for m in order])
    for col in metric_cols:
        mean, std = agg[(col, "mean")].values, agg[(col, "std")].fillna(0).values
        if col == "sec_per_epoch":
            pretty[col] = [f"{m:.1f} ± {s:.1f}" for m, s in zip(mean, std)]
        else:
            pretty[col] = [f"{m * 100:.2f} ± {s * 100:.2f}" for m, s in zip(mean, std)]
    pretty.insert(0, "runs", df.groupby("model", sort=False).size().loc[order].values)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("Metrics in % (mean ± std over runs), seconds per epoch\n")
        print(pretty.T.to_string())

    plot_confusion_matrices(cms, classes, df, out_dir / "confusion_matrices.png")
    print(f"\nSaved: {out_dir / 'summary.csv'}, {out_dir / 'all_runs.csv'}, {out_dir / 'confusion_matrices.png'}")


if __name__ == "__main__":
    main()
