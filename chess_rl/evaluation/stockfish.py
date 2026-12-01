"""Expanded, disjoint, fixed-protocol Stockfish position generalization evaluation.

V2 is additive: it does not change the existing position_generalization.py,
its frozen manifest, or any earlier output. The policy remains search-free.
Stockfish searches are evaluation-only and use equal nodes per resulting
position for the reference and each model's distinct candidate move.
"""
import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from chess_rl.data.lichess import read_headers, read_raw_games, selection_reason
from chess_rl.training.ppo import ROOT, board_from_opening, read_historical, sha256
from chess_rl.evaluation.positions import (
    PHASES, DEFAULT_MANIFEST, bootstrap_differences, checksum, entropy_quality,
    make_modified, phase_for_ply, policy_prediction, pgn_stream, report,
    save_json, split_for_game, targets, verify_manifest,
)

DEFAULT_EXPANDED = ROOT / "data" / "processed" / "position_generalization_oct2026_expanded_v2.json"
SCORING_VERSION = "after-move-equal-nodes-v2-20261123"
FIELDS = (
    "id", "game_id", "phase", "condition", "model", "move", "legal_moves",
    "entropy", "normalized_entropy", "max_probability", "best_move",
    "top1", "top3", "centipawn_loss", "cpl_capped_1000", "signed_cp_gap",
    "root_best_after_move_cp", "model_after_move_cp", "better_than_reference",
)


def read_exclusion(path):
    """Must exclude BOTH the original dev and still-unopened confirmation games."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Original manifest not found: {path}. Set --exclude-manifest correctly.")
    doc = verify_manifest(json.loads(path.read_text(encoding="utf-8")))
    entries = doc["dev"] + doc["confirm"]
    games = {x["game_id"] for x in entries}
    fens = {board_from_opening(x[c]).fen() for x in entries for c in ("normal", "modified")}
    return doc["sha256"], games, fens


def prepare_expanded(path=DEFAULT_EXPANDED, excluded=DEFAULT_MANIFEST, dev=3000,
                     seed=6412027, max_scanned=2000000, stream_october=True, pgn=None):
    """Freeze 3000 fresh source-game pairs. No v2 confirmation set needed.

    The original 300-game confirmation partition remains reserved for independent
    confirmation. Exact source game IDs and FENs from both original partitions
    are excluded BEFORE the new positions are selected.
    """
    if dev <= 0 or max_scanned < 1:
        raise ValueError("--dev and --max-scanned must be positive.")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Frozen expanded manifest already exists, refusing overwrite: {path}")
    old_hash, excluded_games, excluded_fens = read_exclusion(excluded)
    if stream_october:
        if pgn:
            raise ValueError("Choose --stream-october OR --pgn, not both.")
        from chess_rl.evaluation.maia_confirmation import OCTOBER_URL, october_stream
        source = OCTOBER_URL
        reader = october_stream()
        mode = "official_http_stream"
    elif pgn:
        path_pgn = Path(pgn)
        if not path_pgn.is_file():
            raise FileNotFoundError(path_pgn)
        source = str(path_pgn.resolve())
        reader = pgn_stream(path_pgn)
        mode = "local_pgn"
    else:
        raise ValueError("Select --stream-october or --pgn.")

    quotas = targets(dev)
    counts = defaultdict(int)
    chosen = []
    seen_fens = set(excluded_fens)
    seen_game_ids = set(excluded_games)
    scanned = 0
    print(f"Preparing {dev:,} NEW source games (2 positions each); old dev+confirm games excluded", flush=True)
    print(f"Excluded source games: {len(excluded_games):,}; source: {source}", flush=True)
    with reader as stream:
        for raw in read_raw_games(stream):
            scanned += 1
            if scanned > max_scanned:
                break
            headers = read_headers(raw)
            if selection_reason(headers) != "accepted":
                continue
            if not (headers.get("UTCDate") or headers.get("Date", "")).startswith("2026.10."):
                continue
            game_id = headers.get("Site") or checksum(raw)
            if game_id in seen_game_ids:
                continue
            seen_game_ids.add(game_id)
            # Randomly accept 80% of candidate source games, with a new seed.
            # The remaining 20% are not used or included in the output.
            if split_for_game(game_id, seed) != "dev":
                continue
            game = chess.pgn.read_game(io.StringIO(raw))
            if not game or game.errors:
                continue
            moves = list(game.mainline_moves())
            possible = [i for i in range(8, len(moves))
                        if counts[phase_for_ply(i)] < quotas[phase_for_ply(i)]]
            if not possible:
                continue
            rng_seed = f"{seed}:{game_id}:position"
            rng = random.Random(int.from_bytes(hashlib.sha256(rng_seed.encode()).digest()[:8], "big"))
            rng.shuffle(possible)
            # Avoid replaying the full game for each candidate ply.
            for ply in possible:
                board = game.board()
                for mv in moves[:ply]:
                    board.push(mv)
                if (board.is_game_over(claim_draw=True) or board.legal_moves.count() < 2
                        or board.fen() in seen_fens):
                    continue
                modified = make_modified(board, moves[ply], rng)
                if modified is None:
                    continue
                changed = board_from_opening(modified)
                if changed.fen() in seen_fens or changed.fen() == board.fen():
                    continue
                item = {
                    "id": checksum(f"{game_id}:{ply}")[:20], "game_id": game_id,
                    "phase": phase_for_ply(ply), "ply": ply,
                    "normal": [m.uci() for m in board.move_stack], "modified": modified,
                }
                chosen.append(item)
                counts[item["phase"]] += 1
                seen_fens.update((board.fen(), changed.fen()))
                if len(chosen) % 250 == 0:
                    print(f"Collected {len(chosen):,}/{dev:,} unique games "
                          f"(scanned {scanned:,}); phases={dict(counts)}", flush=True)
                break
            if len(chosen) == dev:
                break
            if scanned % 10000 == 0:
                print(f"Scanned {scanned:,} games; collected {len(chosen):,}/{dev:,}", flush=True)

    if len(chosen) != dev:
        raise RuntimeError(f"Insufficient fresh games after scanning {scanned:,}: collected "
                           f"{len(chosen):,}/{dev:,}. Try --max-scanned 5000000.")
    doc = {
        "schema": 1, "seed": seed, "month": "2026.10", "source_path": source,
        "source_mode": mode, "source_bytes": Path(pgn).stat().st_size if pgn else None,
        "scanned_games": scanned, "excluded_original_manifest_sha256": old_hash,
        "excluded_original_source_games": len(excluded_games),
        "scoring_protocol": SCORING_VERSION,
        "design": "3,000 fresh independent October 2026 source games; exclude all original dev "
                  "and original confirmation games/FENs; one natural + two-ply modified "
                  "position per source game; three balanced game-phase strata; no training.",
        "dev": chosen, "confirm": [],
    }
    doc["sha256"] = checksum(doc)
    verify_manifest(doc)
    save_json(path, doc)
    print("New manifest saved:", path, flush=True)
    print("Frozen SHA256:", doc["sha256"], flush=True)
    print("Phase totals:", dict(counts), flush=True)
    return doc


def clear_engine_cache(engine):
    """Avoid a previous model's search or a prior position biasing the next score."""
    if "Clear Hash" in engine.options:
        engine.configure({"Clear Hash": None})


def evaluated_after_move(engine, board, move, limit, pov):
    """Score a move by analyzing the resulting position for the same node budget.

    All candidate moves, including the reference best move, use this EXACT
    procedure and an independently cleared Stockfish hash.
    """
    child = board.copy(stack=True)
    child.push(move)
    if child.is_game_over(claim_draw=True):
        outcome = child.outcome(claim_draw=True)
        if outcome and outcome.winner is None:
            return 0
        return 10000 if outcome and outcome.winner == pov else -10000
    clear_engine_cache(engine)
    info = engine.analyse(child, limit)
    val = info["score"].pov(pov).score(mate_score=10000)
    if val is None:
        raise RuntimeError(f"Stockfish did not return a numeric score after {move.uci()}")
    return int(val)


def engine_analysis_equal_budget(engine, board, model_moves, nodes):
    """Best/top3 via one reference search; all move-quality scores via equal search.

    A single reference multiPV search chooses Stockfish's top 3 for categorical
    metrics. Scores are NOT mixed from this search and forced-root searches.
    Instead, after-move scores for the reference and every distinct network
    choice use the same fixed node budget, with a fresh hash each time.
    """
    if nodes <= 0:
        raise ValueError("Node budget must be positive")
    if board.is_game_over(claim_draw=True):
        raise ValueError("Terminal board in benchmark")
    clear_engine_cache(engine)
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                          multipv=min(3, board.legal_moves.count()))
    if isinstance(info, dict):
        info = [info]
    ranking = [row["pv"][0] for row in info]
    if not ranking or len(set(ranking)) != len(ranking):
        raise RuntimeError("Stockfish did not provide distinct principal variations")
    best = ranking[0]
    unique = sorted(set(model_moves) | {best}, key=lambda m: m.uci())
    if any(m not in board.legal_moves for m in unique):
        raise ValueError("A model predicted an illegal move")
    root_color = board.turn
    budget = chess.engine.Limit(nodes=nodes)
    scores = {move: evaluated_after_move(engine, board, move, budget, root_color)
              for move in unique}
    reference_score = scores[best]
    out = {}
    for move in set(model_moves):
        raw = reference_score - scores[move]
        loss = max(0, raw)
        out[move.uci()] = {
            "best_move": best.uci(), "top1": int(move == best), "top3": int(move in ranking),
            "centipawn_loss": loss, "cpl_capped_1000": min(1000, loss),
            "signed_cp_gap": raw,
            "root_best_after_move_cp": reference_score,
            "model_after_move_cp": scores[move],
            "better_than_reference": int(raw < 0),
        }
    return out



def paired_metrics_by_game(rows, comparisons, repeats=2000, seed=6412027):
    """Cluster/bootstrap the two positions from each source game together."""
    lookup = defaultdict(dict)
    for r in rows:
        lookup[r["model"]][(r["id"], r["condition"])] = r
    result = {}
    for left, right in comparisons:
        if left not in lookup or right not in lookup:
            continue
        for metric in ("top1", "top3", "cpl_capped_1000", "centipawn_loss"):
            differences = []
            source_ids = sorted({x[0] for x in lookup[left]} & {x[0] for x in lookup[right]})
            for pid in source_ids:
                keys = ((pid, "normal"), (pid, "modified"))
                if not all(k in lookup[left] and k in lookup[right] for k in keys):
                    continue
                a = np.mean([float(lookup[left][k][metric]) for k in keys])
                b = np.mean([float(lookup[right][k][metric]) for k in keys])
                differences.append(a - b)
            if differences:
                d = np.asarray(differences, dtype=float)
                rng = np.random.default_rng(seed)
                bootstrap = rng.choice(d, size=(repeats, len(d)), replace=True).mean(axis=1)
                result[f"{left}-minus-{right}:{metric}"] = {
                    "difference": float(np.mean(d)),
                    "ci95": [float(v) for v in np.percentile(bootstrap, [2.5, 97.5])],
                    "independent_source_games": len(d),
                    "note": "Mean of natural and modified per game; bootstrapped by entire source game."
                }
    return result


def enriched_v2_report(rows, names):
    """Main v2 scores and corrected robust per-game paired intervals."""
    existing = report(rows, names[0])
    for group in existing["groups"]:
        selected = [r for r in rows if (r["model"], r["condition"], r["phase"]) ==
                    (group["model"], group["condition"], group["phase"])]
        for metric in ("cpl_capped_1000", "signed_cp_gap", "better_than_reference"):
            group[metric + "_mean"] = float(np.mean([float(r[metric]) for r in selected]))
    comparisons = [(n, names[0]) for n in names[1:]]
    if "early17k" in names:
        comparisons += [("latest600k", "early17k"), ("pool600k", "early17k")]
    if "latest600k" in names and "pool600k" in names:
        comparisons.append(("pool600k", "latest600k"))
    existing["paired_combined_by_source_game"] = paired_metrics_by_game(rows, comparisons)
    return existing

def evaluate(manifest, partition, checkpoints, output, engine_path, nodes=100000,
             limit_items=None, device=None):
    doc = verify_manifest(json.loads(Path(manifest).read_text(encoding="utf-8")))
    if doc.get("scoring_protocol") != SCORING_VERSION:
        raise ValueError("This command requires the new expanded-v2 manifest, not the old one.")
    chosen = doc[partition][:limit_items] if limit_items is not None else doc[partition]
    if not chosen:
        raise ValueError("Selected partition has no positions")
    from chess_rl.evaluation.positions import parse_models
    models = parse_models(checkpoints)
    if len(models) < 2:
        raise ValueError("Supply at least two checkpoint labels")
    if not engine_path or not Path(engine_path).is_file():
        raise FileNotFoundError(f"Stockfish not found: {engine_path}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    settings = {
        "scoring_protocol": SCORING_VERSION, "manifest_sha256": doc["sha256"],
        "partition": partition, "position_ids": [x["id"] for x in chosen],
        "nodes_per_search": int(nodes), "stockfish_sha256": sha256(engine_path),
        "engine_threads": 1, "engine_hash_mb": 64,
        "reference": "top3 via multipv; after-move score of best + each distinct model move, same node budget",
        "checkpoints": {name: sha256(p) for name, p in models.items()},
    }
    output = Path(output)
    meta = output.with_suffix(".manifest.json")
    if meta.is_file():
        if json.loads(meta.read_text(encoding="utf-8")) != settings:
            raise ValueError("Existing output uses different models/settings. Choose a new --output.")
    elif output.exists():
        raise ValueError("CSV exists without matching manifest. Refusing to overwrite.")
    else:
        save_json(meta, settings)

    previous = []
    if output.is_file():
        with output.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Existing CSV columns do not match v2; refusing to append")
            previous = list(reader)
    allowable = {(x["id"], c, m) for x in chosen for c in ("normal", "modified") for m in models}
    keys = [(r["id"], r["condition"], r["model"]) for r in previous]
    if len(keys) != len(set(keys)) or not set(keys) <= allowable:
        raise ValueError("Existing CSV contains duplicate or unexpected rows")
    done = set(keys)
    pending_count = len(allowable) - len(done)
    print(f"Source games: {len(chosen):,}; model assessments: {len(allowable):,}; "
          f"already complete: {len(done):,}; remaining: {pending_count:,}", flush=True)
    if pending_count:
        loaded = {name: read_historical(path, device) for name, path in models.items()}
        for model in loaded.values():
            model.eval()
        output.parent.mkdir(parents=True, exist_ok=True)
        engine = chess.engine.SimpleEngine.popen_uci(str(Path(engine_path).resolve()))
        try:
            config = {k: v for k, v in {"Threads": 1, "Hash": 64}.items() if k in engine.options}
            if config:
                engine.configure(config)
            with output.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                if not previous:
                    writer.writeheader()
                for i, item in enumerate(chosen, 1):
                    for condition in ("normal", "modified"):
                        board = board_from_opening(item[condition])
                        todo = [name for name in models if (item["id"], condition, name) not in done]
                        if not todo:
                            continue
                        predictions = {name: policy_prediction(loaded[name], board, device) for name in todo}
                        decisions = engine_analysis_equal_budget(
                            engine, board, [p["move"] for p in predictions.values()], nodes)
                        for name, prediction in predictions.items():
                            move = prediction["move"]
                            row = {
                                "id": item["id"], "game_id": item["game_id"],
                                "phase": item["phase"], "condition": condition, "model": name,
                                "move": move.uci(), "legal_moves": prediction["legal_moves"],
                                "entropy": prediction["entropy"],
                                "normalized_entropy": prediction["normalized_entropy"],
                                "max_probability": prediction["max_probability"],
                                **decisions[move.uci()],
                            }
                            writer.writerow(row)
                            done.add((item["id"], condition, name))
                        f.flush()
                    if i % 25 == 0 or i == len(chosen):
                        print(f"Source games {i:,}/{len(chosen):,} complete", flush=True)
        finally:
            engine.quit()
    with output.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = enriched_v2_report(rows, list(models))
    result["settings"] = settings
    result["completed_rows"] = len(rows)
    result["expected_rows"] = len(allowable)
    result["scoring_notes"] = [
        "V2 evaluates Stockfish's root-selected best move AND each distinct network move after",
        "the move with the same nodes, same 1-thread engine, and a cleared hash per analysis.",
        "Top1/top3 use the single root MultiPV=3 reference search, not after-move ranking.",
        "Raw centipawn losses are not artificially capped; capped-1000 is a separate robustness metric.",
        "Mate results are mapped to +/-10000 centipawns; mean raw loss can be outlier-sensitive.",
        "Resample by independent source game, keeping normal/modified positions paired.",
        "A root move can score better than Stockfish's chosen best in its separate after-move search;",
        "signed_cp_gap preserves that information; centipawn_loss clamps negative gaps to zero.",
    ]
    # Important direct pairwise comparisons not limited to v0 baseline:
    save_json(output.with_name(output.stem + "_summary.json"), result)
    print("Results saved:", output, flush=True)
    print("Summary saved:", output.with_name(output.stem + "_summary.json"), flush=True)
    for name in models:
        mrows = [r for r in rows if r["model"] == name]
        if not mrows:
            continue
        loss = [float(r["cpl_capped_1000"]) for r in mrows]
        top1 = [int(r["top1"]) for r in mrows]
        print(f"  {name:<15} n={len(mrows):>5}  top1={np.mean(top1)*100:5.1f}%  "
              f"mean capped CP loss={np.mean(loss):7.2f}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Freeze 3,000 new games disjoint from original dev/confirm")
    prep.add_argument("--manifest", default=str(DEFAULT_EXPANDED))
    prep.add_argument("--exclude-manifest", default=str(DEFAULT_MANIFEST))
    inp = prep.add_mutually_exclusive_group(required=True)
    inp.add_argument("--stream-october", action="store_true")
    inp.add_argument("--pgn")
    prep.add_argument("--dev", type=int, default=3000)
    prep.add_argument("--seed", type=int, default=6412027)
    prep.add_argument("--max-scanned", type=int, default=2000000)
    ev = sub.add_parser("eval", help="Equal-budget Stockfish scoring, search-free policy")
    ev.add_argument("--manifest", default=str(DEFAULT_EXPANDED))
    ev.add_argument("--partition", choices=("dev",), default="dev")
    ev.add_argument("--checkpoint", action="append", required=True, help="label=path.pt, repeat")
    ev.add_argument("--stockfish", required=True)
    ev.add_argument("--nodes", type=int, default=100000)
    ev.add_argument("--limit", type=int)
    ev.add_argument("--output", required=True)
    ev.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    if args.command == "prepare":
        prepare_expanded(path=args.manifest, excluded=args.exclude_manifest,
                         dev=args.dev, seed=args.seed, max_scanned=args.max_scanned,
                         stream_october=args.stream_october, pgn=args.pgn)
    else:
        evaluate(args.manifest, args.partition, args.checkpoint, args.output,
                 args.stockfish, args.nodes, args.limit, args.device)


if __name__ == "__main__":
    main()
