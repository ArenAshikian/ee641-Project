"""Run with .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_position_confirmation_v3.py"""
import unittest
import numpy as np
from chess_rl.evaluation.stockfish_confirmation import (
    SEED, N_GAMES, NODES, PRE_REGISTERED,
    paired_interval, source_game_effects,
)


class ConfirmationProtocolTests(unittest.TestCase):
    def test_locked_protocol(self):
        self.assertEqual(N_GAMES, 3000)
        self.assertEqual(NODES, 100000)
        self.assertEqual(PRE_REGISTERED['primary_comparison'], 'latest600k minus v0')
        self.assertEqual(PRE_REGISTERED['primary_metric'], 'cpl_capped_1000')
        self.assertEqual(PRE_REGISTERED['fixed_stockfish_nodes_per_search'], NODES)

    def test_game_pair_difference_averaging(self):
        rows = []
        for game, values in [('g1', (10, 30)), ('g2', (20, 40))]:
            for condition, delta in zip(('normal', 'modified'), values):
                rows.extend([
                    {'game_id': game, 'condition': condition, 'model': 'v0', 'cpl_capped_1000': '100'},
                    {'game_id': game, 'condition': condition, 'model': 'latest600k',
                     'cpl_capped_1000': str(100-delta)},
                ])
        differences = source_game_effects(rows, 'latest600k', 'v0', 'cpl_capped_1000')
        self.assertEqual(differences.tolist(), [-20., -30.])
        self.assertEqual(source_game_effects(rows, 'latest600k', 'v0', 'cpl_capped_1000', 'normal').tolist(),
                         [-10., -20.])

    def test_bootstrap_reproducibility_and_sign(self):
        diffs = np.asarray([-2, -4, -8, -5, -3, -7] * 40, dtype=float)
        a = paired_interval(diffs, seed=SEED, repeats=510)
        b = paired_interval(diffs, seed=SEED, repeats=510)
        self.assertEqual(a, b)
        self.assertLess(a['ci95'][1], 0)
        self.assertEqual(a['n_games'], 240)
        self.assertLess(a['ci95'][0], a['difference'])
        self.assertGreater(a['ci95'][1], a['difference'])


if __name__ == '__main__':
    unittest.main()
