"""Optional figures for the read-only Lichess chess puzzle benchmark."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BANDS = ("under1400", "1400to1999", "2000plus")


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_charts(csv_path, output_dir):
    rows = read_rows(csv_path)
    if not rows:
        raise ValueError("No puzzle results to plot")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = sorted({r["model"] for r in rows})
    by_model = {m: [r for r in rows if r["model"] == m] for m in models}

    # Figure 1: first move / entire tactic, not conflated.
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.8), 5))
    a = [np.mean([float(r["first_correct"]) for r in by_model[m]]) * 100 for m in models]
    b = [np.mean([float(r["full_line_correct"]) for r in by_model[m]]) * 100 for m in models]
    ax.bar(x - width/2, a, width, label="First move")
    ax.bar(x + width/2, b, width, label="Full solution")
    ax.set_xticks(x, models)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Puzzles solved (%)")
    ax.set_title("Search-free tactical puzzle solving by checkpoint")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "puzzle_first_vs_full.png", dpi=160)
    plt.close(fig)

    # Figure 2: per-rating-band first move accuracy.
    fig, ax = plt.subplots(figsize=(9, 5))
    xx = np.arange(len(BANDS))
    w = 0.82 / len(models)
    for i, name in enumerate(models):
        values = []
        for band in BANDS:
            group = [r for r in by_model[name] if r["rating_band"] == band]
            values.append(np.mean([float(r["first_correct"]) for r in group]) * 100 if group else 0.0)
        ax.bar(xx + (i - (len(models) - 1)/2)*w, values, w, label=name)
    ax.set_xticks(xx, ("<1400", "1400–1999", "2000+"))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Correct first move (%)")
    ax.set_xlabel("Lichess puzzle difficulty rating")
    ax.set_title("Tactical solving vs puzzle difficulty")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "puzzle_accuracy_by_rating.png", dpi=160)
    plt.close(fig)

    # Figure 3: equal-count normalized entropy terciles per model.
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ("low", "medium", "high")
    for name, group in by_model.items():
        sorted_rows = sorted(group, key=lambda r: float(r["first_normalized_entropy"]))
        accuracies = []
        for i in range(3):
            chunk = sorted_rows[len(sorted_rows)*i//3:len(sorted_rows)*(i+1)//3]
            accuracies.append(np.mean([float(r["first_correct"]) for r in chunk]) * 100 if chunk else np.nan)
        ax.plot(labels, accuracies, marker="o", label=name)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Normalized entropy tercile (within checkpoint)")
    ax.set_ylabel("Correct first move (%)")
    ax.set_title("Does model confidence predict tactical correctness?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "puzzle_entropy_vs_accuracy.png", dpi=160)
    plt.close(fig)
    print(f"Charts saved to {out.resolve()}")




def plot(csv_file, outdir):
    import matplotlib.pyplot as plt

    csv_file, outdir = Path(csv_file), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with csv_file.open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row.get("centipawn_loss") not in (None, "")]
    if not rows:
        raise ValueError("No engine scores in CSV. Re-run eval with --stockfish.")
    models = list(dict.fromkeys(row["model"] for row in rows))
    labels = ["normal", "modified"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(models))
    width = 0.35
    for j, condition in enumerate(labels):
        means = []
        for model in models:
            values = [float(r["centipawn_loss"]) for r in rows if r["model"] == model and r["condition"] == condition]
            means.append(np.mean(values) if values else np.nan)
        ax.bar(x + (j - 0.5) * width, means, width, label=condition)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean centipawn loss (lower is better)")
    ax.set_title("Move quality on held-out and modified positions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "move_quality_by_condition.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for model in models:
        selected = [r for r in rows if r["model"] == model and r["condition"] == "normal"]
        if len(selected) < 5:
            continue
        ent = np.array([float(r["normalized_entropy"]) for r in selected])
        loss = np.array([float(r["centipawn_loss"]) for r in selected])
        edges = np.quantile(ent, np.linspace(0, 1, 6))
        centers, means = [], []
        for i in range(5):
            keep = (ent >= edges[i]) & ((ent <= edges[i+1]) if i == 4 else (ent < edges[i+1]))
            if keep.any():
                centers.append(float(ent[keep].mean()))
                means.append(float(loss[keep].mean()))
        ax.plot(centers, means, marker="o", label=model)
    ax.set_xlabel("Normalized policy entropy (higher = more uncertain)")
    ax.set_ylabel("Mean centipawn loss")
    ax.set_title("Does model uncertainty predict move quality?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "entropy_vs_move_quality.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    phases = ["opening", "middlegame", "endgame"]
    x = np.arange(len(phases))
    width = 0.8 / max(1, len(models))
    for j, model in enumerate(models):
        means = []
        for phase in phases:
            selected = [float(r["top1"]) for r in rows if r["model"] == model
                        and r["condition"] == "normal" and r["phase"] == phase and r["top1"] != ""]
            means.append(np.mean(selected) if selected else np.nan)
        ax.bar(x + (j - (len(models)-1)/2) * width, means, width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(phases)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Stockfish top-move agreement")
    ax.set_title("Held-out decision quality by game phase")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "top_move_accuracy_by_phase.png", dpi=180)
    plt.close(fig)
    print("Saved three charts in", outdir)




def main():
    parser = argparse.ArgumentParser(description="Plot a puzzle or Stockfish evaluation CSV")
    parser.add_argument("kind", choices=("puzzle", "position"))
    parser.add_argument("--csv", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    (save_charts if args.kind == "puzzle" else plot)(args.csv, args.outdir)

if __name__ == "__main__":
    main()
