"""Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_position_generalization_v2.py

No real Stockfish executable or heavyweight network checkpoints required.
"""
import unittest
import chess
import chess.engine
from chess_rl.evaluation.stockfish import (
    SCORING_VERSION, engine_analysis_equal_budget, paired_metrics_by_game,
)


class FakeEngine:
    """Provides deterministic root PV and after-move scores, recording budgets."""
    options = {"Clear Hash": object()}

    def __init__(self, scores):
        self.scores = scores
        self.searched = []
        self.clear_count = 0

    def configure(self, values):
        if "Clear Hash" in values:
            self.clear_count += 1

    def analyse(self, board, limit, multipv=None):
        self.searched.append((tuple(x.uci() for x in board.move_stack), limit.nodes, multipv))
        if multipv is not None:
            # Reference best is e2e4, then d2d4 and g1f3.
            return [{"pv": [chess.Move.from_uci(m)]}
                    for m in ("e2e4", "d2d4", "g1f3")[:multipv]]
        assert board.move_stack
        last = board.move_stack[-1].uci()
        value = self.scores[last]
        # Info score from POV of root player White, after it has moved.
        return {"score": chess.engine.PovScore(chess.engine.Cp(value), chess.WHITE)}


class PositionScoringV2Tests(unittest.TestCase):
    def test_all_candidates_get_same_after_move_budget(self):
        board = chess.Board()
        best = chess.Move.from_uci("e2e4")
        other = chess.Move.from_uci("d2d4")
        engine = FakeEngine({"e2e4": 120, "d2d4": 85})
        scores = engine_analysis_equal_budget(engine, board, [best, other, other], 100000)
        self.assertEqual(scores[best.uci()]["centipawn_loss"], 0)
        self.assertEqual(scores[other.uci()]["centipawn_loss"], 35)
        self.assertEqual(scores[other.uci()]["cpl_capped_1000"], 35)
        self.assertEqual(scores[other.uci()]["top1"], 0)
        self.assertEqual(scores[other.uci()]["top3"], 1)
        self.assertEqual(len(engine.searched), 3)  # root + best after move + distinct candidate
        self.assertEqual([x[1] for x in engine.searched], [100000, 100000, 100000])
        self.assertEqual(engine.clear_count, 3)

    def test_reference_can_score_worse_on_followup(self):
        board = chess.Board()
        best = chess.Move.from_uci("e2e4")
        other = chess.Move.from_uci("d2d4")
        engine = FakeEngine({"e2e4": 60, "d2d4": 90})
        scores = engine_analysis_equal_budget(engine, board, [other], 100000)
        self.assertEqual(scores[other.uci()]["centipawn_loss"], 0)
        self.assertEqual(scores[other.uci()]["signed_cp_gap"], -30)
        self.assertEqual(scores[other.uci()]["better_than_reference"], 1)
        self.assertEqual(scores[other.uci()]["best_move"], "e2e4")

    def test_paired_bootstrap_clusters_modified_and_natural(self):
        rows = []
        for i in range(10):
            for condition in ("normal", "modified"):
                for model, loss in (("v0", 100), ("pool600k", 80)):
                    rows.append({"id": str(i), "model": model, "condition": condition,
                                 "top1": 0, "top3": 1, "centipawn_loss": loss,
                                 "cpl_capped_1000": loss})
        result = paired_metrics_by_game(rows, [("pool600k", "v0")], repeats=30)
        v = result["pool600k-minus-v0:cpl_capped_1000"]
        self.assertEqual(v["independent_source_games"], 10)
        self.assertEqual(v["difference"], -20)
        self.assertEqual(v["ci95"], [-20, -20])


if __name__ == "__main__":
    unittest.main()
