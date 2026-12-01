"""No trained checkpoints, Stockfish, PGN archives, or network access required."""
import random
import unittest

import chess
import torch

from chess_rl.network import ChessNetwork
from chess_rl.training.ppo import board_from_opening
from chess_rl.evaluation.positions import (
    bootstrap_differences, checksum, entropy_quality, make_modified, phase_for_ply,
    policy_prediction, split_for_game, targets, verify_manifest,
)


class PositionGeneralizationTests(unittest.TestCase):
    def test_phase_and_counts(self):
        self.assertEqual([phase_for_ply(x) for x in (12, 40, 75)],
                         ["opening", "middlegame", "endgame"])
        self.assertEqual(sum(targets(301).values()), 301)
        self.assertEqual(split_for_game("abc", 7), split_for_game("abc", 7))

    def test_legal_modification_keeps_turn_and_history(self):
        normal = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]
        board = board_from_opening(normal)
        rng = random.Random(5)
        modified = make_modified(board, chess.Move.from_uci("d2d3"), rng)
        self.assertIsNotNone(modified)
        changed = board_from_opening(modified)
        self.assertEqual(changed.turn, board.turn)
        self.assertEqual(len(changed.move_stack), len(board.move_stack) + 2)
        self.assertNotEqual(changed.fen(), board.fen())

    def test_policy_entropy_uniform(self):
        class UniformNetwork(torch.nn.Module):
            def forward(self, positions):
                from chess_rl.encoding import ACTION_COUNT
                return torch.zeros((positions.shape[0], ACTION_COUNT)), torch.zeros(positions.shape[0])

        board = chess.Board()
        result = policy_prediction(UniformNetwork(), board, torch.device("cpu"))
        self.assertIn(result["move"], board.legal_moves)
        self.assertEqual(result["legal_moves"], 20)
        self.assertAlmostEqual(result["normalized_entropy"], 1.0, places=8)
        self.assertAlmostEqual(result["max_probability"], 0.05, places=8)

    def test_random_untrained_network_produces_legal_move(self):
        model = ChessNetwork(channels=8, blocks=1)
        model.eval()
        board = board_from_opening(["e2e4", "e7e5", "g1f3"])
        prediction = policy_prediction(model, board, torch.device("cpu"))
        self.assertIn(prediction["move"], board.legal_moves)
        self.assertTrue(0 <= prediction["normalized_entropy"] <= 1.000001)

    def test_manifest_tampering_detected(self):
        a = {"id": "a", "game_id": "game_a", "normal": ["e2e4"],
             "modified": ["d2d4", "g8f6"]}
        b = {"id": "b", "game_id": "game_b", "normal": ["g1f3"],
             "modified": ["c2c4", "e7e5"]}
        doc = {"schema": 1, "dev": [a], "confirm": [b]}
        doc["sha256"] = checksum(doc)
        verify_manifest(doc)
        doc["dev"][0]["normal"] = ["d2d3"]
        with self.assertRaises(ValueError):
            verify_manifest(doc)

    def test_paired_bootstrap_and_entropy_quality(self):
        rows = []
        for i in range(20):
            for cond in ("normal", "modified"):
                for model in ("v0", "ppo"):
                    rows.append({"id": str(i), "game_id": f"game_{i}", "condition": cond,
                                 "model": model, "top1": 1 if model == "ppo" else 0,
                                 "top3": 1 if model == "ppo" else 0,
                                 "centipawn_loss": 10 if model == "ppo" else 40,
                                 "normalized_entropy": 0.2 + 0.02 * i})
        result = bootstrap_differences(rows, "v0", repeats=100)
        self.assertAlmostEqual(result["ppo-minus-v0:normal:top1"]["mean_difference"], 1.0)
        self.assertEqual(result["ppo-minus-v0:normal:top1"]["independent_source_games"], 20)
        self.assertAlmostEqual(result["ppo-minus-v0:normal:centipawn_loss"]["mean_difference"], -30)
        self.assertEqual(result["ppo-minus-v0:extra_modification_penalty:top1"]["mean_difference"], 0)
        quality = entropy_quality(rows)
        self.assertEqual(len(quality), 4)
        self.assertIsNone(quality[0]["entropy_cp_loss_correlation"])  # constant loss


if __name__ == "__main__":
    unittest.main()
