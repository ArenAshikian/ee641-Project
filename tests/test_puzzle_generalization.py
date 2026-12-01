"""Standalone tests for tactical puzzle scoring, no real network or internet needed."""

import csv
from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np
import torch

from chess_rl.encoding import action_for_move
from chess_rl.evaluation.puzzles import (
    bootstrap_model_pairs, evaluate_one_puzzle, parse_record, partition_for_puzzle,
    prepare, quotas, rating_band, reconstruct_puzzle, summarize, diagnose,
    verify_manifest, source_game_id,
)


class PuzzleEvaluationTests(unittest.TestCase):
    # White's e4 is the setup move. Black must respond e5, white plays Nf3,
    # and Black's next solution move is Nf6.
    EXAMPLE = {"id": "tactical001", "game_id": "game001",
               "fen": chess.STARTING_FEN,
               "moves": ["e2e4", "e7e5", "g1f3", "g8f6"],
               "rating": 1570, "themes": ["middlegame", "fork"]}

    def test_first_move_is_opponent_setup_not_solution(self):
        board, moves = reconstruct_puzzle(self.EXAMPLE)
        self.assertFalse(board.turn)  # Black to move after e2e4
        self.assertEqual([m.uci() for m in moves], ["e7e5", "g1f3", "g8f6"])
        self.assertEqual(len(board.move_stack), 1)
        self.assertEqual(board.peek().uci(), "e2e4")

    def test_solution_line_validation_rejects_illegal_move(self):
        bad = dict(self.EXAMPLE, moves=["e2e4", "e2e5"])
        with self.assertRaises(ValueError):
            reconstruct_puzzle(bad)

    def test_correct_full_line_and_confidence(self):
        def choose_correct(model, board, device):
            expected = chess.Move.from_uci("e7e5" if len(board.move_stack) == 1 else "g8f6")
            return {"move": expected, "legal_moves": board.legal_moves.count(),
                    "entropy": 0.5, "normalized_entropy": 0.1,
                    "max_probability": 0.91,
                    "distribution": {action_for_move(board, expected): 0.91}}
        with patch("chess_rl.evaluation.puzzles.policy_prediction", new=choose_correct):
            result = evaluate_one_puzzle(None, self.EXAMPLE, torch.device("cpu"))
        self.assertEqual(result["solver_moves"], 2)
        self.assertEqual(result["first_correct"], 1)
        self.assertEqual(result["full_line_correct"], 1)
        self.assertEqual(result["move_accuracy"], 1.0)
        self.assertAlmostEqual(result["first_solution_probability"], 0.91)

    def test_wrong_first_move_does_not_erase_later_step_evaluation(self):
        def choose_wrong_first(model, board, device):
            chosen = chess.Move.from_uci("c7c5" if len(board.move_stack) == 1 else "g8f6")
            return {"move": chosen, "legal_moves": board.legal_moves.count(),
                    "entropy": 1.0, "normalized_entropy": 0.2,
                    "max_probability": 0.7,
                    "distribution": {action_for_move(board, chosen): 0.7}}
        with patch("chess_rl.evaluation.puzzles.policy_prediction", new=choose_wrong_first):
            result = evaluate_one_puzzle(None, self.EXAMPLE, torch.device("cpu"))
        self.assertEqual(result["first_correct"], 0)
        self.assertEqual(result["full_line_correct"], 0)
        self.assertEqual(result["correct_moves"], 1)
        self.assertEqual(result["move_accuracy"], 0.5)
        self.assertEqual(result["first_solution_probability"], 0.0)

    def test_rating_and_partition(self):
        self.assertEqual(rating_band(1399), "under1400")
        self.assertEqual(rating_band(1400), "1400to1999")
        self.assertEqual(rating_band(2000), "2000plus")
        self.assertEqual(sum(quotas(301).values()), 301)
        self.assertEqual(partition_for_puzzle("game12", 641), partition_for_puzzle("game12", 641))

    def test_parse_record_and_game_identity(self):
        raw = {"PuzzleId": "sample1", "FEN": chess.STARTING_FEN,
               "Moves": "e2e4 e7e5", "Rating": "1450", "RatingDeviation": "70",
               "Popularity": "91", "NbPlays": "3000", "Themes": "middlegame fork",
               "GameUrl": "https://lichess.org/exampleGame/black#40"}
        item = parse_record(raw, 80, 120, 100)
        self.assertEqual(item["game_id"], "exampleGame")
        self.assertEqual(item["moves"][1], "e7e5")
        self.assertIsNone(parse_record(dict(raw, RatingDeviation="300"), 80, 120, 100))

    def test_game_id_from_new_and_old_lichess_links(self):
        self.assertEqual(source_game_id("https://lichess.org/game/787zsVup/black#48", "00008"),
                         "787zsVup")
        self.assertEqual(source_game_id("https://lichess.org/787zsVup/black#48", "00008"),
                         "787zsVup")
        self.assertEqual(source_game_id("https://lichess.org/game/O8W3yIa7/black#68", "00JET"),
                         "O8W3yIa7")
        self.assertEqual(source_game_id("", "00008"), "puzzle:00008")
        self.assertNotEqual(source_game_id("https://lichess.org/game/787zsVup/black#48", "00008"),
                            source_game_id("https://lichess.org/game/O8W3yIa7/black#68", "00JET"))

    def test_parse_record_real_dataset_game_urls_no_false_deduplication(self):
        row = {"PuzzleId": "00008", "FEN": "r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24",
               "Moves": "f2g3 e6e7 b2b1 b3c1 b1c1 h6c1", "Rating": "1819",
               "RatingDeviation": "77", "Popularity": "95", "NbPlays": "10446",
               "Themes": "crushing hangingPiece long middlegame",
               "GameUrl": "https://lichess.org/game/787zsVup/black#48"}
        a = parse_record(row, 80, 120, 100)
        b = parse_record(dict(row, PuzzleId="00JET",
                              GameUrl="https://lichess.org/game/O8W3yIa7/black#68"),
                         80, 120, 100)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertEqual(a["game_id"], "787zsVup")
        self.assertEqual(b["game_id"], "O8W3yIa7")
        self.assertNotEqual(a["game_id"], b["game_id"])

    def test_rejection_diagnostics_identify_strict_filters(self):
        raw = {"PuzzleId": "sample1", "FEN": chess.STARTING_FEN,
               "Moves": "e2e4 e7e5", "Rating": "1450", "RatingDeviation": "250",
               "Popularity": "60", "NbPlays": "12", "Themes": "fork",
               "GameUrl": "https://lichess.org/game123"}
        reasons = Counter()
        self.assertIsNone(parse_record(raw, 80, 120, 100, reasons))
        self.assertEqual(reasons["rating_deviation_too_high"], 1)
        valid = parse_record(raw, 0, 500, 0, reasons)
        self.assertIsNotNone(valid)
        self.assertEqual(reasons["passed_filters_and_legal_moves"], 1)

    def test_diagnose_does_not_create_manifest(self):
        raw = {"PuzzleId": "sample1", "FEN": chess.STARTING_FEN,
               "Moves": "e2e4 e7e5", "Rating": "1450", "RatingDeviation": "250",
               "Popularity": "60", "NbPlays": "12", "Themes": "fork",
               "GameUrl": "https://lichess.org/game123"}
        with tempfile.TemporaryDirectory() as folder:
            csv_file = Path(folder) / "puzzles.csv"
            with csv_file.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(raw))
                writer.writeheader()
                writer.writerow(raw)
            reasons = diagnose(csv_file, max_rows=1, min_popularity=0,
                               max_deviation=500, min_plays=0)
            self.assertEqual(reasons["passed_filters_and_legal_moves"], 1)
            self.assertEqual(list(Path(folder).glob("*.json")), [])

    def test_frozen_reservoir_sampling_one_per_band_per_partition(self):
        # Six different opponent setup positions and unique source games.
        setups = ("e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "b2b3")
        by_partition = {"dev": [], "confirm": []}
        for i in range(10000):
            game_id = f"game{i}"
            side = partition_for_puzzle(game_id, 6412026)
            if len(by_partition[side]) < 3:
                by_partition[side].append(game_id)
            if all(len(v) == 3 for v in by_partition.values()):
                break
        rows = []
        for group in ("dev", "confirm"):
            for j, game_id in enumerate(by_partition[group]):
                move = setups[len(rows)]
                rows.append({"PuzzleId": f"id{len(rows)}", "FEN": chess.STARTING_FEN,
                             "Moves": f"{move} e7e5", "Rating": str((900, 1700, 2350)[j]),
                             "RatingDeviation": "50", "Popularity": "100", "NbPlays": "5000",
                             "Themes": "advantage middlegame", "GameUrl": f"https://lichess.org/{game_id}#20"})
        with tempfile.TemporaryDirectory() as tmp:
            csv_file = Path(tmp) / "puzzles.csv"
            manifest_file = Path(tmp) / "frozen.json"
            with csv_file.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            doc = prepare(csv_file, manifest_file, dev=3, confirm=3, max_rows=10)
            verify_manifest(doc)
            self.assertEqual(len(doc["dev"]), 3)
            self.assertEqual(len(doc["confirm"]), 3)
            with self.assertRaises(FileExistsError):
                prepare(csv_file, manifest_file, dev=3, confirm=3)
            doc["dev"][0]["rating"] = 1
            with self.assertRaises(ValueError):
                verify_manifest(doc)

    def test_paired_checkpoint_improvement(self):
        rows = []
        for i in range(24):
            for model in ("v0", "ppo"):
                solved = 1 if model == "ppo" else 0
                rows.append({"puzzle_id": f"p{i}", "model": model,
                             "first_correct": solved, "full_line_correct": solved,
                             "move_accuracy": float(solved),
                             "first_normalized_entropy": 0.25 if model == "ppo" else 0.5,
                             "themes": "fork", "rating_band": "1400to1999",
                             "solver_moves": 1, "correct_moves": solved, "rating": "1600",
                             "first_predicted": "e7e5", "first_solution": "e7e5"})
        paired = bootstrap_model_pairs(rows, baseline="v0", repeats=100)
        self.assertEqual(paired["ppo-minus-v0:first_correct"]["difference"], 1.0)
        stats = summarize(rows, baseline="v0")
        self.assertEqual(next(g for g in stats["groups"] if g["model"] == "ppo" and g["group"] == "all")["full_line_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
