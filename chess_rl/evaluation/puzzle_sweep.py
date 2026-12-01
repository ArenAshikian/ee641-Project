"""Search-free Lichess puzzle sweep across all AVAILABLE archived EE641 chess checkpoints.

Read only. No network weights, training state or frozen puzzle manifest is changed.
Run: python -m chess_rl.evaluation.puzzle_sweep list
     python -m chess_rl.evaluation.puzzle_sweep eval --partition dev
     python -m chess_rl.evaluation.puzzle_sweep report --partition dev --plots
"""

import argparse
import csv
import gc
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from chess_rl.training.ppo import CHECKPOINTS, ROOT, read_historical, sha256
from chess_rl.evaluation.puzzles import (
    DEFAULT_MANIFEST, FIELDS, evaluate_one_puzzle, rating_band,
    reconstruct_puzzle, save_json, verify_manifest,
)

PARENT_V100_GAMES = 11840
SCALE_GAMES = 512
SCALE_LATEST_END = PARENT_V100_GAMES + 49 * SCALE_GAMES  # 36,928
STEMS = {
    "scale_latest": "ppo_scale_latest",
    "scale_pool": "ppo_scale_pool",
    "latest": "ppo_batch_continue",
    "pool": "ppo_historical_v100",
}
BRANCH_ORDER = ("v0", "pilot", "scale_latest", "latest", "scale_pool", "pool")
RUN_SCHEMA = 1


@dataclass(frozen=True)
class Snapshot:
    label: str
    branch: str
    games: int
    path: Path


def pilot_games(iteration):
    # V10 has 320 games; V11 through V100 contribute 128 games each.
    if iteration < 10:
        raise ValueError("Original long PPO archives start at V10")
    return 320 + 128 * (iteration - 10)


def games_for_step(branch, step):
    if branch in ("scale_latest", "scale_pool", "pool"):
        return PARENT_V100_GAMES + SCALE_GAMES * step
    if branch == "latest":
        return SCALE_LATEST_END + SCALE_GAMES * step
    raise ValueError(f"Unknown checkpoint branch: {branch}")


def discover(folder=CHECKPOINTS):
    """Collect each known permanent archive exactly once; do not invent missing versions.

    .pt files named latest.pt are mutable progress snapshots, not permanent archives.
    Independent smoke/pilot directories are not conflated with this main trajectory.
    """
    folder = Path(folder)
    found = []
    v0 = folder / "v0_supervised.pt"
    if v0.is_file():
        found.append(Snapshot("v0", "v0", 0, v0))
    for path in sorted(folder.glob("ppo_v[0-9][0-9][0-9][0-9].pt")):
        i = int(path.stem[-4:])
        if i >= 10:
            found.append(Snapshot(f"v{i:04d}", "pilot", pilot_games(i), path))
    for branch, directory in STEMS.items():
        for path in sorted((folder / directory).glob("s[0-9][0-9][0-9][0-9].pt")):
            step = int(path.stem[1:])
            if step >= 1:
                found.append(Snapshot(f"{branch}_s{step:04d}", branch,
                                      games_for_step(branch, step), path))
    # Order by family and then by the ACTUAL total number of self-play games.
    order = {b: i for i, b in enumerate(BRANCH_ORDER)}
    return sorted(found, key=lambda x: (order[x.branch], x.games, x.label))


def read_manifest(path, partition, limit=None):
    doc = verify_manifest(json.loads(Path(path).read_text(encoding="utf-8")))
    if partition not in ("dev", "confirm"):
        raise ValueError("Use partition dev or confirm")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least one")
    items = doc[partition] if limit is None else doc[partition][:limit]
    if not items:
        raise ValueError("No puzzle positions in selected partition")
    return doc, items


def output_path(partition, limit, output):
    if output:
        return Path(output)
    suffix = f"_smoke{limit}" if limit is not None else ""
    return ROOT / "outputs" / f"puzzle_sweep_{partition}{suffix}.csv"


def row_for_model(item, name, model, device, partition):
    result = evaluate_one_puzzle(model, item, device)
    board, _ = reconstruct_puzzle(item)
    return {"puzzle_id": item["id"], "model": name, "partition": partition,
            "rating": item["rating"], "rating_band": rating_band(item["rating"]),
            "themes": " ".join(item["themes"]),
            "solver_color": "white" if board.turn else "black", **result}


def load_existing_rows(csv_path, selected, items):
    if not csv_path.exists():
        return [], set()
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected existing CSV columns: select a new --output")
        rows = list(reader)
    allowed = {(m.label, item["id"]) for m in selected for item in items}
    keys = [(r["model"], r["puzzle_id"]) for r in rows]
    if len(keys) != len(set(keys)) or not set(keys).issubset(allowed):
        raise ValueError("CSV has repeated/unexpected model-puzzle keys. Do not mix evaluations.")
    return rows, set(keys)


def bootstrap_delta(baseline, candidate, field, repetitions=2000, seed=6412026):
    """Paired percentile bootstrap over puzzle IDs; exploratory per-checkpoint intervals."""
    common = sorted(set(baseline) & set(candidate))
    if not common:
        return None
    differences = np.asarray([float(candidate[i][field]) - float(baseline[i][field])
                              for i in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(differences), (repetitions, len(differences)))
    ci = np.percentile(differences[sampled].mean(axis=1), (2.5, 97.5))
    return {"n": len(common), "difference": float(differences.mean()),
            "ci95": [float(ci[0]), float(ci[1])]}


def summarize_sweep(rows, selected, puzzle_count):
    by_model = defaultdict(dict)
    for r in rows:
        by_model[r["model"]][r["puzzle_id"]] = r
    v0 = by_model.get("v0", {})
    checkpoints = []
    for snap in selected:
        rr = list(by_model[snap.label].values())
        if not rr:
            continue
        first = np.asarray([float(r["first_correct"]) for r in rr])
        full = np.asarray([float(r["full_line_correct"]) for r in rr])
        entropy = np.asarray([float(r["first_normalized_entropy"]) for r in rr])
        correct = sum(int(r["correct_moves"]) for r in rr)
        total = sum(int(r["solver_moves"]) for r in rr)
        paired = {}
        if snap.label != "v0" and v0:
            for field in ("first_correct", "full_line_correct", "first_normalized_entropy"):
                paired[field] = bootstrap_delta(v0, by_model[snap.label], field)
        by_rating = {}
        for band in ("under1400", "1400to1999", "2000plus"):
            subset = [r for r in rr if r["rating_band"] == band]
            if subset:
                by_rating[band] = {"n": len(subset),
                                   "first_move_accuracy": float(np.mean([
                                       float(r["first_correct"]) for r in subset])),
                                   "full_line_accuracy": float(np.mean([
                                       float(r["full_line_correct"]) for r in subset]))}
        checkpoints.append({"model": snap.label, "branch": snap.branch,
                            "ppo_games": snap.games, "file": str(snap.path),
                            "puzzles_completed": len(rr), "expected_puzzles": puzzle_count,
                            "first_move_accuracy": float(first.mean()),
                            "full_line_accuracy": float(full.mean()),
                            "per_solver_move_accuracy": correct / total,
                            "mean_normalized_entropy": float(entropy.mean()),
                            "by_rating_band": by_rating,
                            "paired_vs_v0": paired})
    return {"rows": len(rows), "checkpoints": checkpoints, "expected_puzzles_each": puzzle_count,
            "complete_models": sum(r["puzzles_completed"] == puzzle_count for r in checkpoints),
            "notes": [
                "All models see identical frozen puzzles; no search or weights update at evaluation.",
                "Only archived checkpoints physically present on disk are evaluated.",
                "Game counts include the shared V100 parent (11,840); branches must not be added as independent games.",
                "Paired 95% bootstrap intervals are exploratory and not adjusted for multiple checkpoints.",
                "Exact puzzle move matching can mark strong alternative moves wrong.",
                "Puzzle FEN lacks complete preceding history expected by the 61-plane encoder.",
                "External puzzle performance alone cannot rule out overlap with supervised training.",
            ]}


def write_report(csv_path, selected, puzzle_count, run_state, plots=False):
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = summarize_sweep(rows, selected, puzzle_count)
    summary["settings"] = run_state
    target = csv_path.with_name(csv_path.stem + "_summary.json")
    save_json(target, summary)
    metrics_csv = csv_path.with_name(csv_path.stem + "_checkpoint_metrics.csv")
    cols = ["model", "branch", "ppo_games", "puzzles_completed", "expected_puzzles",
            "first_move_accuracy", "full_line_accuracy", "per_solver_move_accuracy",
            "mean_normalized_entropy", "first_move_delta_vs_v0", "first_move_delta_ci_low",
            "first_move_delta_ci_high", "under1400_accuracy", "1400to1999_accuracy",
            "2000plus_accuracy"]
    with metrics_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for x in summary["checkpoints"]:
            delta = x["paired_vs_v0"].get("first_correct") or {}
            bands = x.get("by_rating_band", {})
            writer.writerow({key: value for key, value in {
                **{k: x.get(k) for k in cols},
                "first_move_delta_vs_v0": delta.get("difference"),
                "first_move_delta_ci_low": (delta.get("ci95") or [None, None])[0],
                "first_move_delta_ci_high": (delta.get("ci95") or [None, None])[1],
                "under1400_accuracy": bands.get("under1400", {}).get("first_move_accuracy"),
                "1400to1999_accuracy": bands.get("1400to1999", {}).get("first_move_accuracy"),
                "2000plus_accuracy": bands.get("2000plus", {}).get("first_move_accuracy"),
            }.items() if key in cols})
    print("\nModel                    PPO games   Puzzles  1st-move    Full-line   Entropy", flush=True)
    print("-" * 82, flush=True)
    for x in summary["checkpoints"]:
        print(f"{x['model']:<24} {x['ppo_games']:>9,}  {x['puzzles_completed']:>3}/{puzzle_count:<3}  "
              f"{x['first_move_accuracy']*100:>6.1f}%      {x['full_line_accuracy']*100:>6.1f}%    "
              f"{x['mean_normalized_entropy']:.3f}", flush=True)
    print("\nSaved", target, "and", metrics_csv, flush=True)
    if plots:
        plot_sweep(summary, csv_path.parent / (csv_path.stem + "_charts"))
    return summary


def plot_sweep(summary, folder):
    """Three plots, using normal Matplotlib defaults and no mandatory new dependency."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib in your .venv to create charts: "
                           ".venv\\Scripts\\python.exe -m pip install matplotlib") from exc
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoints = summary["checkpoints"]
    for metric, ylabel, filename in (
        ("first_move_accuracy", "Correct first moves (%)", "first_move_by_ppo_games.png"),
        ("full_line_accuracy", "Complete puzzle solutions (%)", "full_line_by_ppo_games.png"),
        ("mean_normalized_entropy", "Mean normalized legal-move entropy", "entropy_by_ppo_games.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 6))
        for branch in BRANCH_ORDER:
            points = sorted((x for x in checkpoints if x["branch"] == branch and
                             x["puzzles_completed"] == x["expected_puzzles"]),
                            key=lambda x: x["ppo_games"])
            if not points:
                continue
            xx = [x["ppo_games"] for x in points]
            scale = 100 if metric != "mean_normalized_entropy" else 1
            yy = [x[metric] * scale for x in points]
            ax.plot(xx, yy, marker="o", label=branch.replace("_", " "))
        ax.set_xlabel("Cumulative PPO self-play games (including shared parent)")
        ax.set_ylabel(ylabel)
        ax.set_title("EE641 puzzle benchmark: " + ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=170)
        plt.close(fig)
    print("Charts written to", folder, flush=True)


def run(args):
    all_models = discover(args.checkpoints)
    if args.branches != "all":
        branches = {x.strip() for x in args.branches.split(",") if x.strip()}
        bad = branches - set(BRANCH_ORDER)
        if bad:
            raise ValueError(f"Unknown branches: {sorted(bad)}; options: {BRANCH_ORDER}")
        all_models = [m for m in all_models if m.branch in branches]
    if not all_models:
        raise FileNotFoundError(f"No recognized model checkpoints found in {args.checkpoints}")
    if args.action == "list":
        for m in all_models:
            print(f"{m.label:<28} {m.games:>9,} games   {m.path}")
        print(f"\nFound {len(all_models)} archived checkpoints. 'latest.pt' progress files excluded.")
        return
    csv_path = output_path(args.partition, args.limit, args.output)
    state_path = csv_path.with_suffix(".run.json")
    if args.action == "report":
        if not csv_path.is_file() or not state_path.is_file():
            raise FileNotFoundError("No prior sweep CSV/run metadata found: " + str(csv_path))
        state = json.loads(state_path.read_text(encoding="utf-8"))
        selected = [m for m in all_models if m.label in state["models"]]
        if not selected:
            raise ValueError("Stored sweep models do not match discovered checkpoints")
        write_report(csv_path, selected, len(state["puzzle_ids"]), state, args.plots)
        return
    doc, items = read_manifest(args.manifest, args.partition, args.limit)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    expected_base = {"schema": RUN_SCHEMA, "partition": args.partition,
                     "puzzle_manifest_sha256": doc["sha256"],
                     "puzzle_ids": [x["id"] for x in items]}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if any(state.get(k) != v for k, v in expected_base.items()):
            raise ValueError("Existing output belongs to a different manifest/partition/limit. "
                             "Use a new --output file, do not mix results.")
        if not csv_path.exists():
            raise ValueError("Run manifest exists but CSV is missing; refusing to mix results")
    else:
        if csv_path.exists():
            raise ValueError("CSV exists without matching run manifest; use a new --output")
        state = {**expected_base, "models": {}, "evaluator": "exact-puzzle-uci-lines-v1"}
        save_json(state_path, state)
    previous, completed = load_existing_rows(csv_path, all_models, items)
    if any(r["model"] not in state["models"] for r in previous):
        raise ValueError("CSV contains models without provenance in run metadata")
    # Verify any checkpoint previously used has not changed on disk.
    for m in all_models:
        if m.label in state["models"]:
            expected = state["models"][m.label]
            if expected["relative_path"] != str(m.path.relative_to(args.checkpoints)):
                raise ValueError(f"Checkpoint path changed for {m.label}")
            if expected["sha256"] != sha256(m.path):
                raise ValueError(f"Checkpoint was modified since last run: {m.path}")
    print(f"Discovered {len(all_models)} checkpoints, {len(items)} puzzles, device={device}", flush=True)
    print("One checkpoint is loaded at a time. Existing rows are resumed.", flush=True)
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not previous:
            writer.writeheader()
        for index, snap in enumerate(all_models, 1):
            pending = [x for x in items if (snap.label, x["id"]) not in completed]
            if not pending:
                print(f"[{index}/{len(all_models)}] {snap.label}: already complete", flush=True)
                continue
            print(f"[{index}/{len(all_models)}] {snap.label} ({snap.games:,} PPO games): "
                  f"{len(pending)} puzzles remaining", flush=True)
            if snap.label not in state["models"]:
                state["models"][snap.label] = {
                    "relative_path": str(snap.path.relative_to(args.checkpoints)),
                    "sha256": sha256(snap.path), "branch": snap.branch,
                    "ppo_games": snap.games,
                }
                save_json(state_path, state)
            model = read_historical(snap.path, device)
            model.eval()
            try:
                for j, item in enumerate(pending, 1):
                    writer.writerow(row_for_model(item, snap.label, model, device, args.partition))
                    completed.add((snap.label, item["id"]))
                    if j % 25 == 0 or j == len(pending):
                        stream.flush()
                        print(f"   {j}/{len(pending)}", flush=True)
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            stream.flush()
            # Persist an up-to-date report after each checkpoint (restarts are safe).
            write_report(csv_path, all_models, len(items), state, False)
    write_report(csv_path, all_models, len(items), state, args.plots)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("list", "eval", "report"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--checkpoints", type=Path, default=CHECKPOINTS,
                         help="Folder containing v0_supervised.pt and PPO subfolders")
        cmd.add_argument("--branches", default="all",
                         help="all, or comma-separated: v0,pilot,scale_latest,latest,scale_pool,pool")
        if action != "list":
            cmd.add_argument("--partition", choices=("dev", "confirm"), default="dev")
            cmd.add_argument("--limit", type=int, help="Partial smoke test; uses separate output by default")
            cmd.add_argument("--output", help="Custom CSV path; default outputs/puzzle_sweep_dev.csv")
            cmd.add_argument("--plots", action="store_true", help="Make three PNG charts (needs matplotlib)")
        if action == "eval":
            cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
            cmd.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
