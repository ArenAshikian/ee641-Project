"""Read-only, no-search Lichess tactical-puzzle benchmark for EE 641.

Lichess puzzle CSV format: FEN is BEFORE the opponent's setup move.
Moves[0] is the setup move; Moves[1], [3], ... are solver moves; Moves[2],
[4], ... are scripted opponent replies. Never grade Moves[0] as our move.

The trained network takes exactly one forward pass for each solver position.
No Stockfish or puzzle answers are used for training. No model is updated.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import urllib.request
from urllib.parse import urlparse
from collections import defaultdict, Counter
from contextlib import contextmanager
from pathlib import Path

import chess
import numpy as np
import torch
import zstandard

from chess_rl.training.ppo import ROOT, read_historical, sha256
from chess_rl.evaluation.positions import (
    checksum, parse_models, policy_prediction, save_json,
)

SCHEMA = 1
SOURCE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
DEFAULT_SOURCE = ROOT / "data" / "lichess" / "lichess_db_puzzle.csv.zst"
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "puzzle_generalization.json"
BANDS = ("under1400", "1400to1999", "2000plus")
FIELDS = (
    "puzzle_id", "model", "partition", "rating", "rating_band", "themes",
    "solver_color", "solver_moves", "first_correct", "full_line_correct",
    "correct_moves", "move_accuracy", "first_predicted", "first_solution",
    "first_entropy", "first_normalized_entropy", "first_max_probability",
    "first_solution_probability", "puzzle_url", "played_uci_json",
    "actual_end_fen", "failed_at_move", "steps_json",
)


def rating_band(rating):
    if rating < 1400:
        return "under1400"
    if rating < 2000:
        return "1400to1999"
    return "2000plus"


def quotas(count):
    if count < 3:
        raise ValueError("Choose at least 3 puzzles per partition to cover every rating band")
    return {band: count // 3 + int(i < count % 3) for i, band in enumerate(BANDS)}


def partition_for_puzzle(puzzle_id, seed):
    digest = hashlib.sha256(f"{seed}:{puzzle_id}".encode()).digest()
    return "confirm" if int.from_bytes(digest[:8], "big") % 5 == 0 else "dev"


@contextmanager
def csv_stream(path):
    path = Path(path)
    if path.name.endswith(".zst"):
        with zstandard.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="") as stream:
            yield stream
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            yield stream


def source_fingerprint(path):
    path = Path(path)
    return {"size_bytes": path.stat().st_size, "sha256": sha256(path), "filename": path.name}


def download_puzzles(destination=DEFAULT_SOURCE):
    """Optional official-source download; never silently replaces an existing file."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Puzzle archive already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        raise FileExistsError(f"Partial download exists: {partial}. Remove it to restart")
    print(f"Downloading official Lichess puzzles to {destination}...", flush=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "EE641-Position-Puzzle-Evaluation/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as f:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                f.write(block)
        os.replace(partial, destination)
    except Exception:
        # Keep the .part file so failed/incomplete download cannot be mistaken for a real archive.
        raise
    print(f"Downloaded {destination.stat().st_size / (1024**2):.1f} MiB", flush=True)


def reconstruct_puzzle(item):
    """Return board after opponent setup and validated full recorded solution.

    A lone FEN has no past three moves; our encoder therefore sees partial
    history, a limitation recorded in the report.
    """
    board = chess.Board(item["fen"])
    moves = [chess.Move.from_uci(uci) for uci in item["moves"]]
    if len(moves) < 2:
        raise ValueError("Puzzle requires opponent setup and at least one solver move")
    if moves[0] not in board.legal_moves:
        raise ValueError("Illegal opponent setup move")
    board.push(moves[0])
    if board.is_game_over(claim_draw=True):
        raise ValueError("No playable puzzle position after setup")
    solver_color = board.turn
    replay = board.copy(stack=True)
    for i, move in enumerate(moves[1:], 1):
        if replay.turn != (solver_color if i % 2 else not solver_color):
            raise ValueError("Solution turn alternation is inconsistent")
        if move not in replay.legal_moves:
            raise ValueError(f"Illegal solution move at index {i}: {move.uci()}")
        replay.push(move)
    return board, moves[1:]


def source_game_id(game_url, puzzle_id):
    """Extract an original Lichess game ID from both published GameUrl forms.

    Current Lichess puzzle CSVs include URLs such as
    https://lichess.org/game/787zsVup/black#48; older data also uses
    https://lichess.org/787zsVup/black#48. The literal "game" segment is
    not an identity. Use a namespaced puzzle ID when a URL is unavailable.
    """
    segments = [segment for segment in urlparse(game_url or "").path.split("/") if segment]
    if segments and segments[0].lower() == "game":
        segments = segments[1:]
    if segments and segments[0].lower() not in ("training", "study"):
        return segments[0]
    return "puzzle:" + puzzle_id


def parse_record(raw, min_popularity, max_deviation, min_plays, rejected=None, examples=None):
    """Validate a puzzle while recording why rows fail quality/legality filters.

    `rejected` is optional so existing callers/tests remain compatible.
    """
    def fail(reason, detail=""):
        if rejected is not None:
            rejected[reason] += 1
        if examples is not None and len(examples) < 8:
            examples.append({"puzzle_id": str(raw.get("PuzzleId", "")),
                             "reason": reason, "detail": str(detail)[:300],
                             "game_url": str(raw.get("GameUrl", ""))[:140]})
        return None

    try:
        puzzle_id = raw["PuzzleId"].strip()
        rating = int(raw["Rating"])
        deviation = int(raw.get("RatingDeviation") or 0)
        popularity = int(raw.get("Popularity") or 0)
        plays = int(raw.get("NbPlays") or 0)
        if not puzzle_id or not (400 <= rating <= 3500):
            return fail("invalid_id_or_rating")
        if deviation > max_deviation:
            return fail("rating_deviation_too_high")
        if popularity < min_popularity:
            return fail("popularity_too_low")
        if plays < min_plays:
            return fail("not_enough_plays")
        game_url = raw.get("GameUrl", "").strip()
        game_id = source_game_id(game_url, puzzle_id)
        item = {"id": puzzle_id, "game_id": game_id,
                "fen": raw["FEN"].strip(),
                "moves": raw["Moves"].strip().split(), "rating": rating,
                "deviation": deviation, "popularity": popularity, "plays": plays,
                "themes": raw.get("Themes", "").split(), "game_url": game_url}
        # Puzzle FEN must be BEFORE the setup move; validate the entire line.
        reconstruct_puzzle(item)
        if rejected is not None:
            rejected["passed_filters_and_legal_moves"] += 1
        return item
    except (KeyError, ValueError, AssertionError, TypeError) as exc:
        return fail("malformed_fields_fen_or_solution_moves", f"{type(exc).__name__}: {exc}")


def show_rejection_summary(rejected, examples=None):
    print("Puzzle selection diagnostics:", flush=True)
    for label, count in sorted(rejected.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {label:40s} {count:>9,}", flush=True)
    if examples:
        print("First rejected-row examples:", flush=True)
        for item in examples:
            print("  " + json.dumps(item), flush=True)


def diagnose(source=DEFAULT_SOURCE, max_rows=20000, min_popularity=80,
             max_deviation=120, min_plays=100):
    """Inspect row rejection reasons WITHOUT producing an evaluation manifest."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Puzzle archive not found: {source}")
    rejected = Counter()
    examples = []
    seen_game_ids = set()
    scanned = 0
    with csv_stream(source) as stream:
        reader = csv.DictReader(stream)
        if not {"PuzzleId", "FEN", "Moves", "Rating"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("Not a Lichess puzzle CSV: required header fields missing")
        print("CSV headers:", reader.fieldnames, flush=True)
        for row in reader:
            scanned += 1
            if scanned == 1:
                print("First CSV record (shortened):", json.dumps({k:str(v)[:150] for k,v in row.items()}), flush=True)
            if scanned > max_rows:
                scanned = max_rows
                break
            item = parse_record(row, min_popularity, max_deviation, min_plays, rejected, examples)
            if item is not None:
                if item["game_id"] in seen_game_ids:
                    rejected["diagnose_duplicate_game_id"] += 1
                else:
                    seen_game_ids.add(item["game_id"])
    print(f"Parsed unique source game IDs: {len(seen_game_ids):,}", flush=True)
    print(f"Inspected {scanned:,} puzzle records with popularity >= {min_popularity}, "
          f"plays >= {min_plays}, deviation <= {max_deviation}", flush=True)
    show_rejection_summary(rejected, examples)
    return rejected


def prepare(source=DEFAULT_SOURCE, manifest=DEFAULT_MANIFEST, dev=300, confirm=300,
            max_rows=500000, seed=6412026, min_popularity=80,
            max_deviation=120, min_plays=100):
    """Freeze deterministic per-band reservoir samples from the official puzzle CSV.

    Partition is hashed BEFORE sampling; same ID cannot occur in both sets.
    Reservoir samples avoid choosing the first rows only. The upper bound
    max_rows is recorded: this is a sample, not a random sample of entire DB.
    """
    source, manifest = Path(source), Path(manifest)
    if not source.is_file():
        raise FileNotFoundError(f"Puzzle CSV missing: {source}. Run 'puzzle-eval.cmd download'")
    if manifest.exists():
        raise FileExistsError(f"Refusing to overwrite frozen puzzle manifest: {manifest}")
    if max_rows < 1:
        raise ValueError("--max-rows must be positive")
    needed = {"dev": quotas(dev), "confirm": quotas(confirm)}
    pools = {(p, b): [] for p in needed for b in BANDS}
    seen = defaultdict(int)
    rng = random.Random(seed)
    accepted = 0
    scanned = 0
    rejected = Counter()
    examples = []
    ids = set()
    game_ids = set()
    starting_fens = set()
    with csv_stream(source) as stream:
        reader = csv.DictReader(stream)
        if not {"PuzzleId", "FEN", "Moves", "Rating"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("Not a Lichess puzzle CSV: missing required header fields")
        for row in reader:
            scanned += 1
            if scanned > max_rows:
                scanned -= 1
                break
            if scanned % 100000 == 0:
                print(f"Scanning {scanned:,} puzzles; unique eligible so far: {accepted:,}", flush=True)
            item = parse_record(row, min_popularity, max_deviation, min_plays, rejected, examples)
            if item is None:
                continue
            if item["id"] in ids or item["game_id"] in game_ids:
                rejected["duplicate_id_or_source_game"] += 1
                continue
            start, _ = reconstruct_puzzle(item)
            if start.fen() in starting_fens:
                rejected["duplicate_starting_position"] += 1
                continue
            ids.add(item["id"])
            game_ids.add(item["game_id"])
            starting_fens.add(start.fen())
            accepted += 1
            # Split by original game identity, not puzzle ID, to prevent game leakage.
            p = partition_for_puzzle(item["game_id"], seed)
            b = rating_band(item["rating"])
            key = (p, b)
            seen[key] += 1
            target = needed[p][b]
            pool = pools[key]
            if len(pool) < target:
                pool.append(item)
            else:
                j = rng.randrange(seen[key])
                if j < target:
                    pool[j] = item
            if scanned % 100000 == 0:
                print(f"Puzzle records scanned: {scanned:,}; eligible: {accepted:,}", flush=True)
    show_rejection_summary(rejected, examples)
    if any(len(pools[(p, b)]) != n for p, m in needed.items() for b, n in m.items()):
        found = {f"{p}:{b}": len(pools[(p, b)]) for p in needed for b in BANDS}
        raise RuntimeError(f"Not enough eligible puzzles after {scanned} rows: {found}; "
                           "increase --max-rows or loosen rating/popularity filters")
    subsets = {p: sorted([item for band in BANDS for item in pools[(p, band)]],
                         key=lambda x: x["id"]) for p in needed}
    doc = {"schema": SCHEMA, "seed": seed, "source_url": SOURCE_URL,
           "source": source_fingerprint(source), "scanned_rows": scanned,
           "eligible_rows": accepted, "rejection_diagnostics": dict(rejected), "filters": {
               "min_popularity": min_popularity, "max_deviation": max_deviation,
               "min_plays": min_plays, "max_rows": max_rows},
           "notes": ("FEN precedes scripted opponent setup move; first listed move is NOT model choice. "
                     "CSV lacks preceding game history; encoder history channels are partial. "
                     "Source games and exact starting positions are deduplicated. "
                     "Puzzle provenance cannot guarantee no overlap with September supervised games."),
           **subsets}
    doc["sha256"] = checksum(doc)
    verify_manifest(doc)
    save_json(manifest, doc)
    print(f"Prepared {dev} dev / {confirm} confirm puzzles ({scanned:,} rows scanned), SHA={doc['sha256']}")
    return doc


def verify_manifest(doc):
    if doc.get("schema") != SCHEMA or doc.get("sha256") != checksum({k: v for k, v in doc.items() if k != "sha256"}):
        raise ValueError("Puzzle manifest missing or has invalid SHA-256")
    ids, games, fens = set(), set(), set()
    for p in ("dev", "confirm"):
        for item in doc.get(p, []):
            start, _ = reconstruct_puzzle(item)
            if item["id"] in ids or item.get("game_id", item["id"]) in games or start.fen() in fens:
                raise ValueError("Duplicate puzzle, source game, or start position across partitions")
            ids.add(item["id"])
            games.add(item.get("game_id", item["id"]))
            fens.add(start.fen())
    return doc


def evaluate_one_puzzle(model, item, device):
    """Replay puzzle against the recorded opponent sequence with one move per model turn.

    Every solver position is independently evaluated from the correct reference
    line (teacher-forced) so later moves can be measured even if an earlier
    move was wrong. 'full_line_correct' requires all solver moves correct.
    """
    board, moves = reconstruct_puzzle(item)
    steps = []
    for index, required in enumerate(moves):
        if index % 2 == 0:
            prediction = policy_prediction(model, board, device)
            chosen = prediction["move"]
            from chess_rl.encoding import action_for_move
            expected_action = action_for_move(board, required)
            reference_prob = prediction["distribution"].get(expected_action, 0.0)
            steps.append({"step": len(steps) + 1, "fen": board.fen(),
                          "predicted": chosen.uci(), "expected": required.uci(),
                          "correct": int(chosen == required), "legal_moves": prediction["legal_moves"],
                          "entropy": prediction["entropy"],
                          "normalized_entropy": prediction["normalized_entropy"],
                          "max_probability": prediction["max_probability"],
                          "solution_probability": reference_prob})
        board.push(required)
    # Actual puzzle attempt: apply the model's moves in order until its first
    # incorrect choice. The opponent uses the dataset's scripted responses.
    # Separate teacher-forced step evaluations above retain diagnostic data
    # about later decisions without falsely counting them as a solved puzzle.
    actual_board, _ = reconstruct_puzzle(item)
    actual_play = [item["moves"][0]]
    failed_at = None
    for index, required in enumerate(moves):
        if index % 2 == 0:
            predicted = chess.Move.from_uci(steps[index // 2]["predicted"])
            if predicted not in actual_board.legal_moves:
                raise AssertionError("Predicted move must be legal")
            actual_board.push(predicted)
            actual_play.append(predicted.uci())
            if predicted != required:
                failed_at = index // 2 + 1
                break
        else:
            actual_board.push(required)
            actual_play.append(required.uci())
    n = len(steps)
    first = steps[0]
    n_correct = sum(x["correct"] for x in steps)
    return {"solver_moves": n, "first_correct": first["correct"],
            "full_line_correct": int(n_correct == n), "correct_moves": n_correct,
            "move_accuracy": n_correct / n,
            "first_predicted": first["predicted"], "first_solution": first["expected"],
            "first_entropy": first["entropy"],
            "first_normalized_entropy": first["normalized_entropy"],
            "first_max_probability": first["max_probability"],
            "first_solution_probability": first["solution_probability"],
            "puzzle_url": "https://lichess.org/training/" + item["id"],
            "played_uci_json": json.dumps(actual_play, separators=(",", ":")),
            "actual_end_fen": actual_board.fen(),
            "failed_at_move": failed_at,
            "steps_json": json.dumps(steps, separators=(",", ":"))}


def bootstrap_model_pairs(rows, baseline=None, repeats=2000, seed=6412026):
    """Paired by puzzle ID. CI of accuracy differences; not human Elo."""
    by_model = defaultdict(dict)
    for row in rows:
        by_model[row["model"]][row["puzzle_id"]] = row
    if not by_model:
        return {}
    baseline = baseline or next(iter(by_model))
    results = {}
    rng = np.random.default_rng(seed)
    for name, puzzle_rows in by_model.items():
        if name == baseline:
            continue
        common = sorted(set(by_model[baseline]) & set(puzzle_rows))
        for metric in ("first_correct", "full_line_correct", "move_accuracy", "first_normalized_entropy"):
            differences = np.array([float(puzzle_rows[i][metric]) - float(by_model[baseline][i][metric])
                                    for i in common], dtype=float)
            if not len(differences):
                continue
            sims = np.array([rng.choice(differences, size=len(differences), replace=True).mean()
                             for _ in range(repeats)])
            results[f"{name}-minus-{baseline}:{metric}"] = {
                "puzzles": len(common), "difference": float(differences.mean()),
                "ci95": [float(x) for x in np.percentile(sims, [2.5, 97.5])]}
    return results


def summarize(rows, baseline=None):
    groups = defaultdict(list)
    for r in rows:
        tags = set(r["themes"].split())
        for group in (("all", "all"), ("rating_band", r["rating_band"])):
            groups[(r["model"],) + group].append(r)
        # A puzzle can belong to multiple overlapping tactical themes.
        for theme in ("mate", "mateIn1", "mateIn2", "fork", "pin", "skewer", "hangingPiece",
                      "endgame", "middlegame", "opening", "discoveredAttack", "defensiveMove"):
            if theme in tags:
                groups[(r["model"], "theme", theme)].append(r)
    stats = []
    for (model, kind, value), grp in sorted(groups.items()):
        a = np.array([float(x["first_correct"]) for x in grp])
        full = np.array([float(x["full_line_correct"]) for x in grp])
        moves_good = sum(int(x["correct_moves"]) for x in grp)
        moves_total = sum(int(x["solver_moves"]) for x in grp)
        entropy = np.array([float(x["first_normalized_entropy"]) for x in grp])
        corr = (float(np.corrcoef(entropy, a)[0, 1]) if len(grp) >= 4 and
                np.std(entropy) > 1e-12 and np.std(a) > 1e-12 else None)
        stats.append({"model": model, "group": kind, "value": value, "puzzles": len(grp),
                      "first_move_accuracy": float(a.mean()),
                      "full_line_accuracy": float(full.mean()),
                      "per_solver_move_accuracy": moves_good / moves_total,
                      "mean_first_normalized_entropy": float(entropy.mean()),
                      "entropy_first_move_correct_correlation": corr})
    by_id = {(r["puzzle_id"], r["model"]): r for r in rows}
    first_wrong = []
    # Preserve useful concrete failures in the summary, not just aggregate percentages.
    for (pid, model), row in sorted(by_id.items()):
        if int(row["first_correct"]) == 0 and len(first_wrong) < 20:
            first_wrong.append({"puzzle_id": pid, "model": model, "rating": int(row["rating"]),
                                "themes": row["themes"], "predicted": row["first_predicted"],
                                "solution": row["first_solution"],
                                "normalized_entropy": float(row["first_normalized_entropy"])})
    # Equal-count entropy terciles within each model: does lower entropy
    # actually correspond to better moves on independent puzzle positions?
    entropy_bins = []
    per_model = defaultdict(list)
    for row in rows:
        per_model[row["model"]].append(row)
    for model, rr in sorted(per_model.items()):
        rr = sorted(rr, key=lambda r: float(r["first_normalized_entropy"]))
        for i, label in enumerate(("low", "medium", "high")):
            band = rr[(len(rr) * i) // 3 : (len(rr) * (i + 1)) // 3]
            if band:
                entropy_bins.append({"model": model, "entropy_bin": label, "puzzles": len(band),
                                     "mean_entropy": float(np.mean([float(r["first_normalized_entropy"]) for r in band])),
                                     "first_move_accuracy": float(np.mean([float(r["first_correct"]) for r in band])),
                                     "full_line_accuracy": float(np.mean([float(r["full_line_correct"]) for r in band]))})
    return {"rows": len(rows), "groups": stats, "entropy_accuracy_bins": entropy_bins,
            "paired_checkpoint_differences":
            bootstrap_model_pairs(rows, baseline), "sample_wrong_first_moves": first_wrong,
            "method_notes": [
                "First move of Lichess Moves is opponent setup; not graded.",
                "Actual played puzzle line stops on first wrong solver move; saved as played_uci_json.",
                "Later solver moves evaluated along recorded correct line, including after earlier mistakes.",
                "Full-line success requires every solver move matching the recorded solution.",
                "Exact match can undercount other strong moves; puzzle labels are not unique engine truth.",
                "FEN-only puzzle source omits earlier game history expected by our 61-plane encoder.",
                "Lichess puzzle database may contain positions overlapping our human training games.",
                "This is not a human rating or proof of non-memorization."],
            }


def evaluate(manifest=DEFAULT_MANIFEST, partition="dev", checkpoint_specs=(),
             output=None, device=None, limit=None):
    doc = verify_manifest(json.loads(Path(manifest).read_text(encoding="utf-8")))
    if partition not in ("dev", "confirm"):
        raise ValueError("Unknown evaluation partition")
    items = doc[partition][:limit] if limit is not None else doc[partition]
    if not items:
        raise ValueError("No puzzles to evaluate")
    checkpoints = parse_models(checkpoint_specs)
    if not checkpoints:
        raise ValueError("Provide at least one --checkpoint label=path.pt")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output = Path(output or (ROOT / "outputs" / f"puzzle_{partition}.csv"))
    settings = {"manifest_sha256": doc["sha256"], "partition": partition,
                "puzzle_ids": [x["id"] for x in items], "model_sha256":
                {label: sha256(path) for label, path in checkpoints.items()},
                "evaluator": "exact-puzzle-uci-lines-v1", "device_type": device.type}
    run_manifest = output.with_suffix(".manifest.json")
    if run_manifest.exists():
        if json.loads(run_manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Existing output uses different data/models. Choose a new --output")
    elif output.exists():
        raise ValueError("CSV exists without a run manifest; refusing to overwrite")
    else:
        save_json(run_manifest, settings)
    previous = []
    if output.exists():
        with output.open("r", encoding="utf-8", newline="") as f:
            previous = list(csv.DictReader(f))
        expected = {(item["id"], name) for item in items for name in checkpoints}
        rows_keys = [(r["puzzle_id"], r["model"]) for r in previous]
        if len(set(rows_keys)) != len(rows_keys) or not set(rows_keys).issubset(expected):
            raise ValueError("Duplicate/unexpected puzzle-model rows in existing CSV")
    done = {(r["puzzle_id"], r["model"]) for r in previous}
    models = {name: read_historical(path, device) for name, path in checkpoints.items()}
    for model in models.values():
        model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not previous:
            writer.writeheader()
        for i, item in enumerate(items, 1):
            for name, model in models.items():
                if (item["id"], name) in done:
                    continue
                one = evaluate_one_puzzle(model, item, device)
                board, _ = reconstruct_puzzle(item)
                writer.writerow({"puzzle_id": item["id"], "model": name, "partition": partition,
                                 "rating": item["rating"], "rating_band": rating_band(item["rating"]),
                                 "themes": " ".join(item["themes"]),
                                 "solver_color": "white" if board.turn == chess.WHITE else "black",
                                 **one})
                f.flush()
            if i % 25 == 0 or i == len(items):
                print(f"Puzzles {i}/{len(items)} evaluated", flush=True)
    with output.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = summarize(rows, baseline=next(iter(checkpoints)))
    summary["settings"] = settings
    summary["expected_rows"] = len(items) * len(checkpoints)
    save_json(output.with_name(output.stem + "_summary.json"), summary)
    print("Summary written:", output.with_name(output.stem + "_summary.json"), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    down = sub.add_parser("download", help="Download the official Lichess puzzle CSV.zst")
    down.add_argument("--destination", default=str(DEFAULT_SOURCE))
    prep = sub.add_parser("prepare", help="Freeze rating-balanced dev/confirmation puzzle sets")
    prep.add_argument("--source", default=str(DEFAULT_SOURCE))
    prep.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    prep.add_argument("--dev", type=int, default=300)
    prep.add_argument("--confirm", type=int, default=300)
    prep.add_argument("--max-rows", type=int, default=500000)
    prep.add_argument("--seed", type=int, default=6412026)
    prep.add_argument("--min-popularity", type=int, default=80)
    prep.add_argument("--max-deviation", type=int, default=120)
    prep.add_argument("--min-plays", type=int, default=100)
    diag = sub.add_parser("diagnose", help="Show why puzzle rows pass/fail without saving a manifest")
    diag.add_argument("--source", default=str(DEFAULT_SOURCE))
    diag.add_argument("--max-rows", type=int, default=20000)
    diag.add_argument("--min-popularity", type=int, default=80)
    diag.add_argument("--max-deviation", type=int, default=120)
    diag.add_argument("--min-plays", type=int, default=100)
    ev = sub.add_parser("eval", help="Evaluate single-pass V0/PPO policies on frozen puzzles")
    ev.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ev.add_argument("--partition", choices=("dev", "confirm"), default="dev")
    ev.add_argument("--checkpoint", action="append", required=True, help="Repeat label=path.pt")
    ev.add_argument("--output")
    ev.add_argument("--device", choices=("cpu", "cuda"))
    ev.add_argument("--limit", type=int, help="Smoke test only: use a separate output")
    args = parser.parse_args()
    if args.action == "download":
        download_puzzles(args.destination)
    elif args.action == "prepare":
        prepare(args.source, args.manifest, args.dev, args.confirm, args.max_rows, args.seed,
                args.min_popularity, args.max_deviation, args.min_plays)
    elif args.action == "diagnose":
        diagnose(args.source, args.max_rows, args.min_popularity,
                 args.max_deviation, args.min_plays)
    else:
        evaluate(args.manifest, args.partition, args.checkpoint, args.output,
                 args.device, args.limit)


if __name__ == "__main__":
    main()
