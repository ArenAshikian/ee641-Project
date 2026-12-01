"""Fixed, opening-cluster tournament statistics for EE641 final evaluation.

No chess engines or project models are imported into this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median, mean
import numpy as np

SEED = 64120261125
DRAWS = 20000


def paired_bootstrap(values, seed=SEED, draws=DRAWS):
    a = np.asarray(list(values), dtype=np.float64)
    if a.ndim != 1 or len(a) < 5 or not np.isfinite(a).all():
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 256):
        n = min(draws - start, 256)
        ix = rng.integers(len(a), size=(n, len(a)))
        samples[start:start + n] = a[ix].mean(axis=1)
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def pair_scores(records, candidate, opponent, experiment):
    """Return opening_id -> both-color mean, ignoring incomplete pairs."""
    pairs = defaultdict(dict)
    for r in records.values():
        if (r['experiment'], r['candidate'], r['opponent']) != (experiment, candidate, opponent):
            continue
        oid, color = int(r['opening_id']), r['candidate_color']
        pairs[oid][color] = None if r['truncated'] else float(r['score'])
    return {i: (v['white'] + v['black']) / 2
            for i, v in pairs.items()
            if set(v) == {'white', 'black'} and all(x is not None for x in v.values())}


def describe_match(records, experiment, candidate, opponent, expected_pairs, seed=SEED):
    rows = [r for r in records.values() if (r['experiment'], r['candidate'], r['opponent']) ==
            (experiment, candidate, opponent)]
    finished = [r for r in rows if not r['truncated']]
    counts = Counter(r['score'] for r in finished)
    pairs = pair_scores(records, candidate, opponent, experiment)
    by_color = {}
    for color in ('white', 'black'):
        these = [r for r in finished if r['candidate_color'] == color]
        by_color[color] = {'games': len(these), 'score': (mean(r['score'] for r in these) if these else None)}
    return {
        'experiment': experiment, 'candidate': candidate, 'opponent': opponent,
        'scheduled_games': expected_pairs * 2, 'recorded_games': len(rows),
        'completed_games': len(finished), 'truncated': len(rows) - len(finished),
        'wins': counts[1.0], 'draws': counts[0.5], 'losses': counts[0.0],
        'completed_game_score': (mean(r['score'] for r in finished) if finished else None),
        'fully_completed_pairs': len(pairs),
        'paired_opening_score': (mean(pairs.values()) if pairs else None),
        'ci95_opening_bootstrap': paired_bootstrap(pairs.values(), seed=seed),
        'median_additional_plies': (median(r['plies'] for r in rows) if rows else None),
        'mean_wall_seconds': (mean(r['wall_seconds'] for r in rows) if rows else None),
        'termination_reasons': dict(Counter(r['termination'] for r in rows)),
        'by_candidate_color': by_color,
    }


def paired_model_difference(records, left, right, opponent='maia1900',
                            experiment='maia1900', expected_pairs=512, seed=SEED):
    a = pair_scores(records, left, opponent, experiment)
    b = pair_scores(records, right, opponent, experiment)
    ids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in ids]
    missing = expected_pairs - len(ids)
    # If a missing cluster could have either score difference -1 or +1,
    # this is the sharp range of all-opening differences without adjudication.
    observed_sum = sum(d)
    bounds = [(observed_sum - missing) / expected_pairs,
              (observed_sum + missing) / expected_pairs]
    return {
        'left': left, 'right': right, 'opponent': opponent,
        'expected_source_openings': expected_pairs,
        'complete_four_game_clusters': len(ids),
        'excluded_clusters': missing,
        'difference': mean(d) if d else None,
        'ci95': paired_bootstrap(d, seed=seed),
        'all_clusters_worst_best_bounds': bounds,
        'unusable_cluster_fraction': missing / expected_pairs,
    }


def primary_report(records, expected_pairs=512, full_schedule_complete=False):
    result = paired_model_difference(records, 'latest600k', 'ppo100k', expected_pairs=expected_pairs)
    result['prespecified'] = {
        'primary_comparison': 'latest600k-minus-ppo100k:maia1900',
        'metric': 'paired two-color opening score',
        'alpha': 0.05, 'ci': 'two-sided percentile cluster bootstrap',
        'seed': SEED, 'bootstrap_draws': DRAWS,
        'decision': 'CI entirely above zero supports positive competitive gain',
    }
    if not full_schedule_complete:
        result['status'] = 'NOT_TESTED_INCOMPLETE_SCHEDULE'
    elif result['unusable_cluster_fraction'] > .02:
        result['status'] = 'INCONCLUSIVE_EXCESS_TRUNCATION'
    elif result['ci95'] is None:
        result['status'] = 'INCONCLUSIVE_TOO_FEW_COMPLETE_PAIRS'
    elif result['ci95'][0] > 0:
        result['status'] = 'SUPPORTS_EXTENDED_TRAINING_IMPROVEMENT'
    elif result['ci95'][1] < 0:
        result['status'] = 'EVIDENCE_OF_DECLINE'
    else:
        result['status'] = 'INCONCLUSIVE'
    return result


def head_to_head_comparison(records, left, right, expected_pairs=256, seed=SEED):
    opponent = right
    scores = pair_scores(records, left, opponent, 'headtohead')
    values = list(scores.values())
    ci = paired_bootstrap(values, seed=seed)
    return {
        'matchup': left + '_vs_' + right,
        'expected_pairs': expected_pairs, 'completed_pairs': len(values),
        'score': mean(values) if values else None,
        'ci95': ci, 'exploratory': True,
        'all_pair_score_bounds': [sum(values)/expected_pairs,
                                  (sum(values) + expected_pairs-len(values))/expected_pairs],
    }


# Earlier Maia protocol: different record format and rounding.
def score_from_record(record):
    if record.get('truncated'):
        return None
    return record.get('score')


def summarize_games(records, expected_pairs, seed=2026, bootstrap=2000):
    """Keep truncated games out of scores AND their full paired opening out of CI."""
    wins = sum(r['score'] == 1.0 for r in records if not r['truncated'])
    draws = sum(r['score'] == 0.5 for r in records if not r['truncated'])
    losses = sum(r['score'] == 0.0 for r in records if not r['truncated'])
    truncated = sum(bool(r['truncated']) for r in records)
    played = wins + draws + losses
    pairs = {}
    for row in records:
        pairs.setdefault(int(row['opening_id']), {})[row['color']] = score_from_record(row)
    values = []
    for pair in pairs.values():
        if ('white' in pair and 'black' in pair and
                pair['white'] is not None and pair['black'] is not None):
            values.append((float(pair['white']) + float(pair['black'])) / 2)
    ci = maia_paired_bootstrap(values, seed=seed, bootstrap=bootstrap)
    return {
        'wins': wins, 'draws': draws, 'losses': losses, 'truncated': truncated,
        'total_games': len(records), 'completed_games': played,
        'expected_games': expected_pairs*2,
        'score_completed': round((wins + draws*.5)/played, 5) if played else None,
        'complete_pairs': len(values), 'ci95_paired': ci,
    }


def maia_paired_bootstrap(values, seed=2026, bootstrap=2000):
    if len(values) < 5:
        return None
    numbers = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Avoid large intermediate allocations for larger evaluations.
    means = []
    for _ in range(bootstrap):
        means.append(float(numbers[rng.integers(0, len(numbers), size=len(numbers))].mean()))
    return [round(float(x), 5) for x in np.quantile(means, [.025, .975])]


def compare_models(a_records, b_records, seed=2026):
    """Paired bootstrap differences across matching opening IDs and BOTH colors."""
    def complete_pairs(rows):
        by_pair = {}
        for row in rows:
            by_pair.setdefault(int(row['opening_id']), {})[row['color']] = score_from_record(row)
        return {i: (sum(scores.values())/2) for i, scores in by_pair.items()
                if set(scores) == {'white', 'black'} and all(v is not None for v in scores.values())}
    a, b = complete_pairs(a_records), complete_pairs(b_records)
    indices = sorted(set(a) & set(b))
    if not indices:
        return {'matched_opening_pairs': 0, 'score_delta': None, 'ci95_paired_difference': None}
    differences = [a[i] - b[i] for i in indices]
    return {'matched_opening_pairs': len(indices),
            'score_delta': round(float(np.mean(differences)), 5),
            'ci95_paired_difference': maia_paired_bootstrap(differences, seed=seed)}
