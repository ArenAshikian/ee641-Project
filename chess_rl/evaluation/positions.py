"""Held-out chess position generalization benchmark (inference/evaluation ONLY).

The trained policy always chooses moves with one forward pass. Stockfish is
optional and is used only to evaluate, never to train or label new examples for
training. Position histories are retained for the existing 61-plane encoder.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import zstandard

from chess_rl.encoding import action_for_move, encode_board, legal_actions
from chess_rl.data.lichess import read_headers, read_raw_games, selection_reason
from chess_rl.training.ppo import ROOT, board_from_opening, read_historical, sha256

PHASES = ("opening", "middlegame", "endgame")
SCHEMA = 1
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "position_generalization_oct2026.json"


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def verify_manifest(doc):
    if doc.get("schema") != SCHEMA or doc.get("sha256") != checksum({k: v for k, v in doc.items() if k != "sha256"}):
        raise ValueError("Position manifest is corrupted or its hash does not match.")
    ids, game_ids, fens = set(), set(), set()
    for partition in ("dev", "confirm"):
        for item in doc[partition]:
            if item["id"] in ids or item["game_id"] in game_ids:
                raise ValueError("Duplicate position ID or source game across partitions.")
            ids.add(item["id"])
            game_ids.add(item["game_id"])
            for category in ("normal", "modified"):
                board = board_from_opening(item[category])
                if board.is_game_over(claim_draw=True) or board.fen() in fens:
                    raise ValueError("Duplicate or terminal benchmark position.")
                fens.add(board.fen())
    return doc


def phase_for_ply(ply):
    if ply <= 20:
        return "opening"
    if ply <= 60:
        return "middlegame"
    return "endgame"


def split_for_game(game_id, seed):
    # Whole-game split, before examining model or engine outputs.
    value = int.from_bytes(hashlib.sha256(f"{seed}:{game_id}".encode()).digest()[:8], "big")
    return "confirm" if value % 5 == 0 else "dev"


def targets(count):
    return {p: count // 3 + (i < count % 3) for i, p in enumerate(PHASES)}


def make_modified(board, actual_next, rng):
    """Take a different legal move and a legal reply, retaining side to move.

    These *are not* guaranteed to be sensible moves: report this distribution
    shift separately from natural held-out positions.
    """
    options = [m for m in board.legal_moves if m != actual_next]
    rng.shuffle(options)
    for first in options:
        candidate = board.copy(stack=True)
        candidate.push(first)
        if candidate.is_game_over(claim_draw=True):
            continue
        replies = list(candidate.legal_moves)
        rng.shuffle(replies)
        for reply in replies:
            candidate.push(reply)
            if not candidate.is_game_over(claim_draw=True):
                return [m.uci() for m in candidate.move_stack]
            candidate.pop()
    return None


@contextmanager
def pgn_stream(path):
    path = Path(path)
    if path.name.endswith(".zst"):
        with zstandard.open(path, "rt", encoding="utf-8", errors="replace") as stream:
            yield stream
    else:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            yield stream


def prepare(source=None, path=DEFAULT_MANIFEST, dev=300, confirm=300, seed=6412026,
            month="2026.10", max_scanned=1000000, stream_october=False):
    """Freeze independent dev/confirm sets, one normal+modified pair per game.

    When stream_october=True, use the repository's preexisting October PGN
    HTTP streaming reader, without downloading the entire compressed archive.
    """
    path = Path(path)
    if stream_october:
        if source is not None:
            raise ValueError("Use either --pgn or --stream-october, not both.")
        if month != "2026.10":
            raise ValueError("--stream-october always uses the October 2026 archive.")
        from chess_rl.evaluation.maia_confirmation import OCTOBER_URL, october_stream
        source_name = OCTOBER_URL
        source_bytes = None
        opening_stream = october_stream()
    else:
        if source is None:
            raise ValueError("Supply --pgn PATH or --stream-october.")
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        source_name = str(source.resolve())
        source_bytes = source.stat().st_size
        opening_stream = pgn_stream(source)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen manifest: {path}")
    required = {"dev": targets(dev), "confirm": targets(confirm)}
    counts = {s: defaultdict(int) for s in required}
    selected = {"dev": [], "confirm": []}
    all_fens, games_seen = set(), set()
    scanned = 0
    print(f"Preparing {dev} development and {confirm} confirmation source-game pairs", flush=True)
    print("Source:", source_name, flush=True)
    with opening_stream as stream:
        for raw in read_raw_games(stream):
            scanned += 1
            if scanned > max_scanned:
                break
            headers = read_headers(raw)
            if selection_reason(headers) != "accepted":
                continue
            if month and not (headers.get("UTCDate") or headers.get("Date", "")).startswith(month + "."):
                continue
            game_id = headers.get("Site") or checksum(raw)
            if game_id in games_seen:
                continue
            games_seen.add(game_id)
            partition = split_for_game(game_id, seed)
            if all(counts[partition][p] >= required[partition][p] for p in PHASES):
                continue
            game = chess.pgn.read_game(io.StringIO(raw))
            if not game or game.errors:
                continue
            moves = list(game.mainline_moves())
            possible = [i for i in range(8, len(moves)) if counts[partition][phase_for_ply(i)] < required[partition][phase_for_ply(i)]]
            if not possible:
                continue
            rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{game_id}:position".encode()).digest()[:8], "big"))
            rng.shuffle(possible)
            for ply in possible:
                board = game.board()
                for move in moves[:ply]:
                    board.push(move)
                if board.is_game_over(claim_draw=True) or board.fen() in all_fens or board.legal_moves.count() < 2:
                    continue
                modified = make_modified(board, moves[ply], rng)
                if not modified:
                    continue
                changed = board_from_opening(modified)
                if changed.fen() in all_fens or changed.fen() == board.fen():
                    continue
                normal = [m.uci() for m in board.move_stack]
                item = {"id": checksum(f"{game_id}:{ply}")[:20],
                        "game_id": game_id, "phase": phase_for_ply(ply), "ply": ply,
                        "normal": normal, "modified": modified}
                selected[partition].append(item)
                counts[partition][item["phase"]] += 1
                all_fens.update((board.fen(), changed.fen()))
                break
            if scanned % 5000 == 0:
                print(f"Scanned {scanned:,}: dev={len(selected['dev'])}, confirm={len(selected['confirm'])}", flush=True)
            if all(all(counts[s][p] >= required[s][p] for p in PHASES) for s in required):
                break
    if len(selected["dev"]) != dev or len(selected["confirm"]) != confirm:
        raise RuntimeError(f"Insufficient positions after {scanned:,} games: dev={len(selected['dev'])}/{dev}, "
                           f"confirm={len(selected['confirm'])}/{confirm}. Increase --max-scanned or use a larger archive.")
    doc = {"schema": SCHEMA, "seed": seed, "month": month, "source_path": source_name,
           "source_bytes": source_bytes, "source_mode": "official_http_stream" if stream_october else "local_pgn",
           "scanned_games": scanned,
           "design": "One independent source game per item; whole-game 80/20 hash split. "
                     "Normal held-out positions and two-legal-ply modifications; neither trained on.",
           "dev": selected["dev"], "confirm": selected["confirm"]}
    doc["sha256"] = checksum(doc)
    verify_manifest(doc)
    save_json(path, doc)
    return doc


def policy_prediction(model, board, device):
    """Exactly one network forward pass, then legality masking and entropy."""
    actions = legal_actions(board)
    if not actions:
        raise ValueError("Cannot evaluate a terminal position.")
    ids = sorted(actions)
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, _ = model(x)
        probs = torch.softmax(logits[0, ids].double(), dim=0).cpu().numpy()
    order = np.argsort(-probs, kind="stable")
    best_idx = int(order[0])
    entropy = float(-(probs * np.log(np.clip(probs, 1e-300, None))).sum())
    normalized = entropy / math.log(len(ids)) if len(ids) > 1 else 0.0
    return {"move": actions[ids[best_idx]], "entropy": entropy,
            "normalized_entropy": normalized, "max_probability": float(probs[best_idx]),
            "legal_moves": len(ids), "distribution": {ids[i]: float(p) for i, p in enumerate(probs)}}


def engine_analysis(engine, board, moves, limit):
    """Evaluate best 3 moves and model choices from same root, fixed node budget."""
    infos = engine.analyse(board, limit, multipv=min(3, board.legal_moves.count()))
    if isinstance(infos, dict):
        infos = [infos]
    best = infos[0]["pv"][0]
    pov = board.turn
    ranking = [info["pv"][0] for info in infos]
    reference_score = infos[0]["score"].pov(pov).score(mate_score=1000)
    out = {}
    for move in set(moves):
        if move in ranking:
            score = infos[ranking.index(move)]["score"].pov(pov).score(mate_score=1000)
        else:
            forced = engine.analyse(board, limit, root_moves=[move])
            score = forced["score"].pov(pov).score(mate_score=1000)
        out[move.uci()] = {"best_move": best.uci(), "top1": int(move == best),
                           "top3": int(move in ranking), "centipawn_loss": max(0, min(1000, reference_score - score))}
    return out


def bootstrap_differences(rows, baseline, seed=641, repeats=2000):
    """Paired bootstrap by source game, separately for each position condition."""
    by_model = defaultdict(dict)
    for row in rows:
        by_model[row["model"]][(row["id"], row["condition"])] = row
    results = {}
    ref = by_model.get(baseline, {})
    for model, current in by_model.items():
        if model == baseline:
            continue
        common = sorted(set(ref).intersection(current))
        for condition in ("normal", "modified"):
            for metric in ("top1", "top3", "centipawn_loss", "normalized_entropy"):
                differences = []
                for key in common:
                    if key[1] != condition:
                        continue
                    a, b = ref[key].get(metric), current[key].get(metric)
                    if a in (None, "") or b in (None, ""):
                        continue
                    differences.append(float(b) - float(a))
                if not differences:
                    continue
                diffs = np.asarray(differences, dtype=float)
                rng = np.random.default_rng(seed)
                samples = rng.choice(diffs, size=(repeats, len(diffs)), replace=True).mean(axis=1)
                results[f"{model}-minus-{baseline}:{condition}:{metric}"] = {
                    "mean_difference": float(diffs.mean()),
                    "ci95": [float(v) for v in np.percentile(samples, [2.5, 97.5])],
                    "independent_source_games": len(diffs)}
        # Difference in modification penalty relative to the baseline.
        for metric in ("top1", "centipawn_loss"):
            penalties = []
            for position_id in {k[0] for k in common}:
                keys = [(position_id, "normal"), (position_id, "modified")]
                if not all(k in ref and k in current for k in keys):
                    continue
                if any(ref[k].get(metric) in ("", None) or current[k].get(metric) in ("", None) for k in keys):
                    continue
                a = float(current[keys[1]][metric]) - float(current[keys[0]][metric])
                b = float(ref[keys[1]][metric]) - float(ref[keys[0]][metric])
                penalties.append(a - b)
            if penalties:
                diffs = np.asarray(penalties, dtype=float)
                rng = np.random.default_rng(seed)
                samples = rng.choice(diffs, size=(repeats, len(diffs)), replace=True).mean(axis=1)
                results[f"{model}-minus-{baseline}:extra_modification_penalty:{metric}"] = {
                    "mean_difference": float(diffs.mean()),
                    "ci95": [float(v) for v in np.percentile(samples, [2.5, 97.5])],
                    "independent_source_games": len(diffs)}
    return results


def entropy_quality(rows):
    """Do confidence and actual engine-measured errors agree?"""
    by_group = defaultdict(list)
    for row in rows:
        if row.get("centipawn_loss") not in (None, ""):
            by_group[(row["model"], row["condition"])].append(row)
    result = []
    for (model, condition), group in sorted(by_group.items()):
        ent = np.asarray([float(x["normalized_entropy"]) for x in group])
        loss = np.asarray([float(x["centipawn_loss"]) for x in group])
        correlation = (float(np.corrcoef(ent, loss)[0, 1])
                       if len(ent) > 2 and np.std(ent) > 1e-12 and np.std(loss) > 1e-12 else None)
        boundaries = np.quantile(ent, [0, 1/3, 2/3, 1])
        bins = []
        for i in range(3):
            selection = (ent >= boundaries[i]) & ((ent <= boundaries[i+1]) if i == 2 else (ent < boundaries[i+1]))
            bins.append({"bin": ["low", "medium", "high"][i], "n": int(selection.sum()),
                         "mean_centipawn_loss": float(loss[selection].mean()) if selection.any() else None,
                         "mean_entropy": float(ent[selection].mean()) if selection.any() else None})
        result.append({"model": model, "condition": condition, "n": len(group),
                       "entropy_cp_loss_correlation": correlation, "entropy_bins": bins})
    return result


def report(rows, baseline):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["condition"], row["phase"])].append(row)
    table = []
    for (model, condition, phase), group in sorted(grouped.items()):
        item = {"model": model, "condition": condition, "phase": phase, "n": len(group)}
        for field in ("top1", "top3", "centipawn_loss", "entropy", "normalized_entropy", "max_probability"):
            values = [float(r[field]) for r in group if r.get(field) not in (None, "")]
            item[field + "_mean"] = float(np.mean(values)) if values else None
        table.append(item)
    return {"groups": table, "paired_differences": bootstrap_differences(rows, baseline),
            "entropy_vs_move_quality": entropy_quality(rows),
            "interpretation": "Engine quality is a fixed-budget proxy, not proof of chess reasoning or lack of memorization. "
                              "Modified positions are a synthetic distribution shift."}


def parse_models(raw):
    found = {}
    for spec in raw:
        if "=" not in spec:
            raise ValueError("Use --checkpoint label=path.pt")
        name, location = spec.split("=", 1)
        if not name or not location or name in found:
            raise ValueError("Invalid or duplicate checkpoint label: " + spec)
        path = Path(location)
        if not path.is_file():
            raise FileNotFoundError(path)
        found[name] = path
    return found


def evaluate(manifest, partition, checkpoints, output, engine_path=None, nodes=20000,
             limit_items=None, device=None):
    doc = verify_manifest(json.loads(Path(manifest).read_text(encoding="utf-8")))
    chosen = doc[partition][:limit_items] if limit_items is not None else doc[partition]
    if not chosen:
        raise ValueError("No positions in the requested partition.")
    models = parse_models(checkpoints)
    if engine_path and not Path(engine_path).is_file():
        raise FileNotFoundError(engine_path)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    engine_hash = sha256(engine_path) if engine_path else None
    settings = {"manifest_sha256": doc["sha256"], "partition": partition,
                "position_ids": [x["id"] for x in chosen], "nodes": nodes if engine_path else None,
                "stockfish_sha256": engine_hash, "checkpoints": {name: sha256(p) for name, p in models.items()}}
    output = Path(output)
    meta = output.with_suffix(".manifest.json")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != settings:
            raise ValueError("Evaluation settings changed. Choose a new --output; do not mix results.")
    elif output.exists():
        raise ValueError("CSV exists without settings manifest. Refusing to overwrite results.")
    else:
        save_json(meta, settings)
    fields = ("id", "game_id", "phase", "condition", "model", "move", "legal_moves",
              "entropy", "normalized_entropy", "max_probability", "best_move",
              "top1", "top3", "centipawn_loss")
    previous = []
    if output.exists():
        with output.open(newline="", encoding="utf-8") as f:
            previous = list(csv.DictReader(f))
        if any(r["model"] not in models or r["id"] not in settings["position_ids"] for r in previous):
            raise ValueError("Existing CSV contains rows outside this evaluation.")
    done = {(r["id"], r["condition"], r["model"]) for r in previous}
    loaded = {name: read_historical(p, device) for name, p in models.items()}
    for model in loaded.values():
        model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path)) if engine_path else None
    if engine:
        config = {k: v for k, v in {"Threads": 1, "Hash": 64}.items() if k in engine.options}
        if config:
            engine.configure(config)
    try:
        with output.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not previous:
                writer.writeheader()
            for i, item in enumerate(chosen, 1):
                for condition in ("normal", "modified"):
                    board = board_from_opening(item[condition])
                    pending = [name for name in models if (item["id"], condition, name) not in done]
                    if not pending:
                        continue
                    predictions = {name: policy_prediction(loaded[name], board, device) for name in pending}
                    judgments = engine_analysis(engine, board, [p["move"] for p in predictions.values()],
                                                chess.engine.Limit(nodes=nodes)) if engine else {}
                    for name, p in predictions.items():
                        score = judgments.get(p["move"].uci(), {})
                        writer.writerow({"id": item["id"], "game_id": item["game_id"],
                                         "phase": item["phase"], "condition": condition, "model": name,
                                         "move": p["move"].uci(), "legal_moves": p["legal_moves"],
                                         "entropy": p["entropy"], "normalized_entropy": p["normalized_entropy"],
                                         "max_probability": p["max_probability"],
                                         "best_move": score.get("best_move"), "top1": score.get("top1"),
                                         "top3": score.get("top3"), "centipawn_loss": score.get("centipawn_loss")})
                        done.add((item["id"], condition, name))
                    f.flush()  # resumable after interruptions
                if i % 25 == 0 or i == len(chosen):
                    print(f"Positions {i}/{len(chosen)} complete", flush=True)
    finally:
        if engine:
            engine.quit()
    with output.open(newline="", encoding="utf-8") as f:
        results = list(csv.DictReader(f))
    summary = report(results, next(iter(models)))
    summary["settings"] = settings
    summary["completed_rows"] = len(results)
    summary["expected_rows"] = len(chosen) * 2 * len(models)
    save_json(output.with_name(output.stem + "_summary.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = sub.add_parser("prepare", help="Freeze disjoint natural and modified held-out positions")
    input_group = prepare_cmd.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--pgn", help="Local October 2026 PGN or PGN.zst")
    input_group.add_argument("--stream-october", action="store_true",
                             help="Stream October 2026 Lichess PGN using existing Maia confirmation reader")
    prepare_cmd.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    prepare_cmd.add_argument("--dev", type=int, default=300)
    prepare_cmd.add_argument("--confirm", type=int, default=300)
    prepare_cmd.add_argument("--month", default="2026.10")
    prepare_cmd.add_argument("--max-scanned", type=int, default=1000000)
    prepare_cmd.add_argument("--seed", type=int, default=6412026)
    eval_cmd = sub.add_parser("eval", help="Evaluate frozen checkpoint predictions; no model updates")
    eval_cmd.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    eval_cmd.add_argument("--partition", choices=("dev", "confirm"), default="dev")
    eval_cmd.add_argument("--checkpoint", action="append", required=True, help="Repeat label=path.pt")
    eval_cmd.add_argument("--stockfish", help="Optional local Stockfish executable for move quality")
    eval_cmd.add_argument("--nodes", type=int, default=20000)
    eval_cmd.add_argument("--limit", type=int, help="Smoke-test only: use a separate --output")
    eval_cmd.add_argument("--output", required=True)
    eval_cmd.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.command == "prepare":
        doc = prepare(args.pgn, args.manifest, args.dev, args.confirm, args.seed,
                      args.month, args.max_scanned, args.stream_october)
        print("Manifest frozen:", doc["sha256"])
    else:
        print(json.dumps(evaluate(args.manifest, args.partition, args.checkpoint, args.output,
                                  args.stockfish, args.nodes, args.limit, args.device), indent=2))


if __name__ == "__main__":
    main()
