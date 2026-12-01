"""Tests for checkpoint discovery/statistics. No checkpoint weights required."""
import tempfile
import unittest
from pathlib import Path

from chess_rl.evaluation.puzzle_sweep import (
    bootstrap_delta, discover, games_for_step, pilot_games, summarize_sweep,
)


class PuzzleCheckpointSweepTests(unittest.TestCase):
    def test_parent_counts_are_not_forgotten(self):
        self.assertEqual(pilot_games(10), 320)
        self.assertEqual(pilot_games(100), 11840)
        self.assertEqual(games_for_step("scale_latest", 49), 36928)
        self.assertEqual(games_for_step("scale_pool", 49), 36928)
        self.assertEqual(games_for_step("latest", 124), 100416)
        self.assertEqual(games_for_step("latest", 1100), 600128)
        self.assertEqual(games_for_step("pool", 1149), 600128)

    def test_discovery_finds_only_existing_permanent_archives(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = ["v0_supervised.pt", "ppo_v0010.pt", "ppo_v0100.pt",
                     "ppo_scale_latest/s0049.pt", "ppo_batch_continue/s0124.pt",
                     "ppo_batch_continue/s1100.pt", "ppo_historical_v100/s1149.pt",
                     "ppo_historical_v100/latest.pt", "ppo_pilot_archives/v0010.pt"]
            for name in paths:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            models = discover(root)
            self.assertEqual(len(models), 7)
            self.assertEqual({x.label: x.games for x in models}, {
                "v0": 0, "v0010": 320, "v0100": 11840,
                "scale_latest_s0049": 36928, "latest_s0124": 100416,
                "latest_s1100": 600128, "pool_s1149": 600128,
            })
            self.assertFalse(any(x.path.name == "latest.pt" for x in models))

    def test_paired_bootstrap_stays_zero_for_identical_predictions(self):
        b = {str(i): {"first_correct": i % 2} for i in range(30)}
        r = bootstrap_delta(b, b, "first_correct", repetitions=200)
        self.assertEqual(r["difference"], 0.0)
        self.assertEqual(r["ci95"], [0.0, 0.0])

    def test_sweep_summary(self):
        with tempfile.TemporaryDirectory() as d:
            models = discover(Path(d))
            # Empty discovery and rows produce a valid empty report.
            self.assertEqual(summarize_sweep([], models, 10)["complete_models"], 0)


if __name__ == "__main__":
    unittest.main()
