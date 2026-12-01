"""Prespecified, independently frozen Stockfish V2 confirmation benchmark.

ADD-ON: does not edit V2's development files, original development/confirmation
manifest, model files, or trained policies. The new confirmation set is not
inspected with models until `eval` is invoked after freezing.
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
import chess.pgn
import numpy as np

from chess_rl.data.lichess import read_headers, read_raw_games, selection_reason
from chess_rl.training.ppo import ROOT, board_from_opening, sha256
from chess_rl.evaluation.positions import (
    DEFAULT_MANIFEST, checksum, make_modified, phase_for_ply, pgn_stream,
    save_json, split_for_game, targets, verify_manifest,
)
from chess_rl.evaluation.stockfish import (
    DEFAULT_EXPANDED, SCORING_VERSION, FIELDS,
    evaluate as evaluate_v2, read_exclusion,
)

CONFIRM_MANIFEST = ROOT / 'data' / 'processed' / 'position_generalization_oct2026_confirmation_v3.json'
CONFIRM_OUTPUT = ROOT / 'outputs' / 'stockfish_v2_confirmation_3000games.csv'
DEFAULT_ENGINE = ROOT / 'engines' / 'stockfish.exe'
SEED = 6412029
NODES = 100000
N_GAMES = 3000
ORIGINAL_SHA = '0f5c493c0119366123b0b9223362a713fb36b2cb3baafd1398fe085702b1e9aa'
DEV_SHA = 'd5572aeb26534c75e6f8a39e5b521238e40a503a8369c005cdc9dd75709b40e6'
ENGINE_SHA = '45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0'
CHECKPOINTS = [
    ('v0', 'v0_supervised.pt', '407ae27f7033f1070da7e8fe45dc9146cf89a1bad4dde60fc2f562accd30593e'),
    ('early17k', 'ppo_scale_latest/s0010.pt', '3e9dc8d009cab2f257733e7c1ba2a6dea325fe1cb92fab77028add3da7120d94'),
    ('ppo100k', 'ppo_batch_continue/s0124.pt', '72b4fcb6efdda3ae065859642c73f075b02744821764dc482f04954a55a0f5a9'),
    ('latest600k', 'ppo_batch_continue/s1100.pt', 'b40bbc9267c162551f852fd1df6f03f2b9e613fbfd49e8095ec5f1aa4ead1126'),
    ('pool600k', 'ppo_historical_v100/s1149.pt', 'bdd6a727924d7a4a7c581800f99738def1663a6c16247f5679b37a0bf7489f2c'),
]
PRE_REGISTERED = {
    'status': 'specified_before_new_confirmation_predictions',
    'design': '3000 new October source games; natural + 2-ply modified pairs; 1000 source games per ply-defined phase',
    'primary_comparison': 'latest600k minus v0',
    'primary_metric': 'cpl_capped_1000',
    'primary_aggregation': 'mean of natural and modified loss per source game; then mean over games',
    'primary_inference': 'two-sided 95% percentile bootstrap interval resampling 3000 source games as clusters',
    'primary_decision': 'support for lower capped loss only if entire 95% interval is below zero',
    'secondary_exploratory': [
        'pool600k vs latest600k on capped loss',
        'early17k vs v0 on capped loss',
        'ppo100k vs v0 on capped loss',
        'top1/top3 agreement',
        'natural vs modified positions separately',
        'fraction of decisions with loss >=200 and >=500 cp',
        'policy entropy and selected-move probability',
    ],
    'multiplicity_note': 'Only one confirmatory primary comparison. Others exploratory; intervals unadjusted.',
    'fixed_stockfish_nodes_per_search': NODES,
    'fixed_stockfish_binary_sha256': ENGINE_SHA,
    'fixed_checkpoint_sha256': {name: digest for name, _, digest in CHECKPOINTS},
}


def source_exclusions(original=DEFAULT_MANIFEST, dev=DEFAULT_EXPANDED):
    """Get all held-out game IDs and positions, validating both frozen manifests."""
    first_sha, first_games, first_fens = read_exclusion(original)
    second_sha, second_games, second_fens = read_exclusion(dev)
    if first_sha != ORIGINAL_SHA or second_sha != DEV_SHA:
        raise ValueError('Previous frozen manifest SHA256 differs from the evaluated dataset. '
                         f'Original={first_sha}, development={second_sha}. '
                         'Do not proceed until you identify the exact old manifests.')
    if first_games & second_games or first_fens & second_fens:
        raise ValueError('Prior benchmark sources overlap; refusing to create confirmation.')
    return (first_games | second_games), (first_fens | second_fens)


def prepare_confirmation(path=CONFIRM_MANIFEST, original=DEFAULT_MANIFEST, dev=DEFAULT_EXPANDED,
                         count=N_GAMES, max_scanned=5000000, stream_october=False, pgn=None):
    """Create confirmation sample without scoring or loading any neural networks."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Confirmation manifest is already frozen: {path}')
    if count != N_GAMES:
        raise ValueError(f'The preregistered sample size is fixed at {N_GAMES} games.')
    excluded_games, excluded_fens = source_exclusions(original, dev)
    if stream_october and pgn:
        raise ValueError('Choose either --stream-october or --pgn, not both.')
    if stream_october:
        from chess_rl.evaluation.maia_confirmation import OCTOBER_URL, october_stream
        source, reader, mode = OCTOBER_URL, october_stream(), 'official_http_stream'
    elif pgn:
        pgn_path = Path(pgn)
        if not pgn_path.is_file():
            raise FileNotFoundError(pgn_path)
        source, reader, mode = str(pgn_path.resolve()), pgn_stream(pgn_path), 'local_pgn'
    else:
        raise ValueError('Specify --stream-october or --pgn.')

    quotas, counts = targets(count), defaultdict(int)
    chosen = []
    seen_game_ids, seen_fens = set(excluded_games), set(excluded_fens)
    scanned = 0
    print(f'Freezing {N_GAMES:,} source games for the ONLY confirmatory evaluation.', flush=True)
    print(f'Excluding {len(excluded_games):,} old source games and {len(excluded_fens):,} old FENs.', flush=True)
    print('Source:', source, flush=True)
    with reader as stream:
        for raw in read_raw_games(stream):
            scanned += 1
            if scanned > max_scanned:
                break
            headers = read_headers(raw)
            if selection_reason(headers) != 'accepted':
                continue
            if not (headers.get('UTCDate') or headers.get('Date', '')).startswith('2026.10.'):
                continue
            game_id = headers.get('Site') or checksum(raw)
            if game_id in seen_game_ids:
                continue
            seen_game_ids.add(game_id)
            # New deterministic source-game holdout assignment, not adjusted using model results.
            if split_for_game(game_id, SEED) != 'confirm':
                continue
            game = chess.pgn.read_game(io.StringIO(raw))
            if not game or game.errors:
                continue
            moves = list(game.mainline_moves())
            indices = [i for i in range(8, len(moves))
                       if counts[phase_for_ply(i)] < quotas[phase_for_ply(i)]]
            rng_seed = f'{SEED}:{game_id}:confirm-position'
            rng = random.Random(int.from_bytes(hashlib.sha256(rng_seed.encode()).digest()[:8], 'big'))
            rng.shuffle(indices)
            for ply in indices:
                board = game.board()
                for move in moves[:ply]:
                    board.push(move)
                if (board.is_game_over(claim_draw=True) or board.legal_moves.count() < 2
                        or board.fen() in seen_fens):
                    continue
                modified = make_modified(board, moves[ply], rng)
                if modified is None:
                    continue
                mod_board = board_from_opening(modified)
                if mod_board.fen() in seen_fens or mod_board.fen() == board.fen():
                    continue
                chosen.append({
                    'id': checksum(f'{game_id}:{ply}')[:20], 'game_id': game_id,
                    'phase': phase_for_ply(ply), 'ply': ply,
                    'normal': [m.uci() for m in board.move_stack], 'modified': modified,
                })
                counts[phase_for_ply(ply)] += 1
                seen_fens.update((board.fen(), mod_board.fen()))
                if len(chosen) % 250 == 0:
                    print(f'Collected {len(chosen):,}/{count:,} source games; phases={dict(counts)}; '
                          f'PGNs scanned={scanned:,}', flush=True)
                break
            if len(chosen) == count:
                break
            if scanned % 25000 == 0:
                print(f'PGNs scanned={scanned:,}; collected={len(chosen):,}', flush=True)
    if len(chosen) != count:
        raise RuntimeError(f'Only selected {len(chosen):,}/{count:,} after scanning '
                           f'{scanned:,}; retry with --max-scanned 10000000 if not yet frozen.')

    doc = {
        'schema': 1, 'month': '2026.10', 'seed': SEED,
        'source_path': source, 'source_mode': mode,
        'source_bytes': Path(pgn).stat().st_size if pgn else None,
        'scanned_games': scanned, 'scoring_protocol': SCORING_VERSION,
        'excluded_original_sha256': ORIGINAL_SHA, 'excluded_expanded_dev_sha256': DEV_SHA,
        'excluded_source_games': len(excluded_games), 'selection': 'hash-based 20% confirm split',
        'preregistered_analysis': PRE_REGISTERED,
        'dev': [], 'confirm': chosen,
    }
    doc['sha256'] = checksum(doc)
    verify_manifest(doc)
    # Sanity-check exclusions again before freezing on disk.
    if any(x['game_id'] in excluded_games for x in chosen):
        raise AssertionError('Confirmation source game overlap')
    if any(board_from_opening(x[c]).fen() in excluded_fens
           for x in chosen for c in ('normal', 'modified')):
        raise AssertionError('Confirmation position overlap')
    save_json(path, doc)
    print('Confirmation manifest frozen:', path, flush=True)
    print('Manifest SHA256:', doc['sha256'], flush=True)
    print('Source games per phase:', dict(counts), flush=True)
    return doc


def validate_frozen(manifest=CONFIRM_MANIFEST, original=DEFAULT_MANIFEST, dev=DEFAULT_EXPANDED):
    """Check there is no source-game or exact-FEN overlap with earlier experiments."""
    old_games, old_fens = source_exclusions(original, dev)
    manifest = Path(manifest)
    if not manifest.is_file():
        raise FileNotFoundError('Prepare the independent confirmation dataset first: ' + str(manifest))
    doc = verify_manifest(json.loads(manifest.read_text(encoding='utf-8')))
    if doc.get('scoring_protocol') != SCORING_VERSION or doc.get('preregistered_analysis') != PRE_REGISTERED:
        raise ValueError('Confirmation scoring method or prespecified analysis has changed.')
    if doc['dev'] or len(doc['confirm']) != N_GAMES:
        raise ValueError('Expected 3,000 confirmation source games, and no development games.')
    games = {x['game_id'] for x in doc['confirm']}
    if len(games) != N_GAMES or (games & old_games):
        raise ValueError('Duplicate or overlapping confirmation source games.')
    fens = {board_from_opening(x[c]).fen() for x in doc['confirm'] for c in ('normal', 'modified')}
    if len(fens) != 2 * N_GAMES or fens & old_fens:
        raise ValueError('Duplicate or overlapping confirmation FENs.')
    if {phase: sum(x['phase'] == phase for x in doc['confirm'])
            for phase in ('opening', 'middlegame', 'endgame')} != targets(N_GAMES):
        raise ValueError('Confirmation phase quotas changed.')
    return doc


def validate_binaries(engine=DEFAULT_ENGINE):
    engine = Path(engine)
    if not engine.is_file():
        raise FileNotFoundError('Stockfish executable not found: ' + str(engine))
    if sha256(engine) != ENGINE_SHA:
        raise ValueError('Stockfish SHA256 differs from the development evaluation; '
                         'use the same engine binary (engines\\stockfish.exe).')
    specs = []
    for name, relative, expected in CHECKPOINTS:
        path = ROOT / 'checkpoints' / relative
        if not path.is_file():
            raise FileNotFoundError('Checkpoint not found: ' + str(path))
        if sha256(path) != expected:
            raise ValueError(f'Checkpoint {name} SHA256 changed; do not silently mix versions.')
        specs.append(f'{name}={path}')
    return specs


def source_game_effects(rows, left, right, metric, condition='combined'):
    """One difference per independent source game, preserving paired conditions."""
    paired = defaultdict(dict)
    for r in rows:
        paired[(r['game_id'], r['condition'])][r['model']] = r
    games = sorted(set(r['game_id'] for r in rows))
    out = []
    modes = ('normal', 'modified') if condition == 'combined' else (condition,)
    for gid in games:
        values = []
        for mode in modes:
            group = paired[(gid, mode)]
            if left not in group or right not in group:
                raise ValueError(f'Missing paired decisions for source game {gid}.')
            values.append(float(group[left][metric]) - float(group[right][metric]))
        out.append(float(np.mean(values)))
    return np.asarray(out, dtype=float)


def paired_interval(differences, seed=6412030, repeats=5000):
    """Cluster bootstrap over independent source games, for a fixed comparison."""
    if differences.ndim != 1 or not len(differences):
        raise ValueError('Empty paired differences.')
    rng = np.random.default_rng(seed)
    # Avoid large transient memory allocation and keep the bootstrap reproducible.
    samples = []
    for offset in range(0, repeats, 250):
        n = min(250, repeats - offset)
        draws = rng.integers(0, len(differences), size=(n, len(differences)))
        samples.extend(differences[draws].mean(axis=1).tolist())
    low, high = np.percentile(samples, [2.5, 97.5])
    return {'difference': float(np.mean(differences)),
            'ci95': [float(low), float(high)], 'n_games': len(differences)}


def analyze_confirmation(csv_file=CONFIRM_OUTPUT, manifest=CONFIRM_MANIFEST):
    """Validate completeness before revealing any confirmation statistics."""
    doc = validate_frozen(manifest)
    csv_file = Path(csv_file)
    meta_file = csv_file.with_suffix('.manifest.json')
    if not csv_file.is_file() or not meta_file.is_file():
        raise FileNotFoundError('The complete confirmation evaluation does not exist yet.')
    meta = json.loads(meta_file.read_text(encoding='utf-8'))
    if (meta.get('manifest_sha256') != doc['sha256'] or meta.get('partition') != 'confirm'
            or meta.get('nodes_per_search') != NODES or meta.get('scoring_protocol') != SCORING_VERSION
            or meta.get('stockfish_sha256') != ENGINE_SHA
            or meta.get('checkpoints') != PRE_REGISTERED['fixed_checkpoint_sha256']):
        raise ValueError('Evaluation settings differ from the prespecified protocol.')
    with csv_file.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('Unexpected CSV columns.')
        rows = list(reader)
    expected = {(x['id'], cond, name) for x in doc['confirm']
                for cond in ('normal', 'modified') for name, _, _ in CHECKPOINTS}
    actual = [(r['id'], r['condition'], r['model']) for r in rows]
    if len(rows) != 30000 or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f'Confirmation incomplete or duplicated ({len(rows):,}/30,000 rows). '
                         'Rerun the same eval command before analyzing.')
    per_model = {}
    for name, _, _ in CHECKPOINTS:
        group = [r for r in rows if r['model'] == name]
        cpl = np.asarray([float(r['cpl_capped_1000']) for r in group])
        per_model[name] = {
            'n': len(group), 'mean_capped_centipawn_loss': float(cpl.mean()),
            'top1': float(np.mean([int(r['top1']) for r in group])),
            'top3': float(np.mean([int(r['top3']) for r in group])),
            'severe_200_fraction': float((cpl >= 200).mean()),
            'severe_500_fraction': float((cpl >= 500).mean()),
            'mean_normalized_entropy': float(np.mean([float(r['normalized_entropy']) for r in group])),
            'mean_move_probability': float(np.mean([float(r['max_probability']) for r in group])),
        }
    def compare(a, b, metric, condition='combined', seed=6412030):
        return paired_interval(source_game_effects(rows, a, b, metric, condition), seed)
    primary = compare('latest600k', 'v0', 'cpl_capped_1000')
    primary['passes_prespecified_two_sided_95pct_criterion'] = primary['ci95'][1] < 0
    extras = {}
    for a, b in [('pool600k','latest600k'),('early17k','v0'),('ppo100k','v0')]:
        for metric in ('cpl_capped_1000', 'top1', 'top3'):
            extras[f'{a}-minus-{b}:{metric}'] = compare(a, b, metric)
    for mode in ('normal', 'modified'):
        extras[f'latest600k-minus-v0:{mode}:cpl_capped_1000'] = compare(
            'latest600k','v0','cpl_capped_1000',mode)
    result = {'status':'complete','manifest_sha256':doc['sha256'],
              'source_games':N_GAMES,'total_assessments':len(rows),
              'prespecified': PRE_REGISTERED, 'primary': primary,
              'models':per_model, 'secondary_exploratory':extras,
              'notes':['The only confirmatory primary test is latest600k vs v0 in capped-1000 cp loss.',
                       'All confidence intervals are unadjusted percentile cluster bootstrap intervals.',
                       'Modified positions are synthetic, not guaranteed more difficult.',
                       'Stockfish fixed-budget move scores are proxies; mate-score mapping can be discontinuous.']}
    result_file = csv_file.with_name(csv_file.stem + '_confirmation_report.json')
    save_json(result_file, result)
    print('\nCONFIRMATION COMPLETE: 30,000 verified rows across 3,000 independent source games')
    print('Model       Best%    Top3%     Capped-CP    >=200CP')
    for name, _, _ in CHECKPOINTS:
        g=per_model[name]
        print(f'{name:<12}{100*g["top1"]:6.2f}   {100*g["top3"]:6.2f}     '
              f'{g["mean_capped_centipawn_loss"]:8.2f}     {100*g["severe_200_fraction"]:6.2f}%')
    ci = primary['ci95']
    print(f'\nPREDECLARED PRIMARY: latest600k minus v0 = {primary["difference"]:+.3f} capped cp; '
          f'95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    print('Primary criterion met:' , primary['passes_prespecified_two_sided_95pct_criterion'])
    print('Confirmation report:',result_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Freeze a new 3,000-game held-out confirmation sample')
    prep.add_argument('--stream-october', action='store_true')
    prep.add_argument('--pgn', help='Local official October 2026 PGN or PGN.zst, alternative to streaming')
    prep.add_argument('--max-scanned', type=int, default=5000000)
    run = commands.add_parser('eval', help='Run locked 100K-node V2 scoring on untouched confirmation')
    run.add_argument('--stockfish', default=str(DEFAULT_ENGINE))
    run.add_argument('--device', choices=('cpu','cuda'))
    pre = commands.add_parser('preflight', help='Check manifests, checkpoint hashes, engine; no eval')
    pre.add_argument('--stockfish', default=str(DEFAULT_ENGINE))
    analyze = commands.add_parser('report', help='Summarize only after ALL 30,000 decisions are complete')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare_confirmation(stream_october=args.stream_october, pgn=args.pgn,
                             max_scanned=args.max_scanned)
    elif args.command == 'preflight':
        doc=validate_frozen()
        specs=validate_binaries(args.stockfish)
        print('Preflight passed. Confirm games:',len(doc['confirm']),
              '; fixed nodes per Stockfish search:',NODES)
        print('Locked checkpoints:',', '.join(s.split('=')[0] for s in specs))
        print('Confirmation manifest SHA256:',doc['sha256'])
    elif args.command == 'eval':
        doc=validate_frozen()
        specs=validate_binaries(args.stockfish)
        print('Confirmatory run on',len(doc['confirm']),'source games (6,000 positions);'
              ' 5 locked networks, 30,000 decisions.',flush=True)
        evaluate_v2(CONFIRM_MANIFEST, 'confirm', specs, CONFIRM_OUTPUT,
                    args.stockfish, nodes=NODES, device=args.device)
        analyze_confirmation()
    elif args.command == 'report':
        analyze_confirmation()

if __name__ == '__main__':
    main()
