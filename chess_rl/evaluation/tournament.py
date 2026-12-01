"""Frozen final EE641 tournament: one-pass policy vs Maia and other checkpoints.

Install alongside existing chess_rl modules. Training code and checkpoint files are read-only.
Run via tournament-eval.cmd. Nothing in this file updates model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn
import torch

from chess_rl.evaluation import maia as mb

from chess_rl.evaluation import maia_confirmation as mc
from chess_rl.data import openings as ho
from chess_rl.data.lichess import read_raw_games, read_headers, selection_reason
from chess_rl.training.ppo import ROOT, CHECKPOINTS, V0, board_from_opening, read_historical, one_move, sha256
from chess_rl.evaluation.statistics import (describe_match, paired_model_difference,
    primary_report, head_to_head_comparison)

SEED = 64120261124
N_EVAL = 512
N_SMOKE = 2
MAX_PLIES = 400
BOOTSTRAP_SEED = 64120261125
DATA = ROOT / 'data' / 'processed' / 'final_tournament_openings_2026.json'
OUT = ROOT / 'outputs' / 'final_tournament_refactored'
MANIFEST = OUT / 'manifest.json'
GAMES = OUT / 'games.jsonl'
SMOKE = OUT / 'smoke_games.jsonl'
SMOKE_PASS = OUT / 'smoke_pass.json'
MODELS = {
    'v0': (V0, '407ae27f7033f1070da7e8fe45dc9146cf89a1bad4dde60fc2f562accd30593e'),
    'early17k': (CHECKPOINTS / 'ppo_scale_latest' / 's0010.pt', '3e9dc8d009cab2f257733e7c1ba2a6dea325fe1cb92fab77028add3da7120d94'),
    'ppo100k': (CHECKPOINTS / 'ppo_batch_continue' / 's0124.pt', '72b4fcb6efdda3ae065859642c73f075b02744821764dc482f04954a55a0f5a9'),
    'latest600k': (CHECKPOINTS / 'ppo_batch_continue' / 's1100.pt', 'b40bbc9267c162551f852fd1df6f03f2b9e613fbfd49e8095ec5f1aa4ead1126'),
    'pool600k': (CHECKPOINTS / 'ppo_historical_v100' / 's1149.pt', 'bdd6a727924d7a4a7c581800f99738def1663a6c16247f5679b37a0bf7489f2c'),
}
HEAD_MATCHUPS = [('latest600k','ppo100k'), ('latest600k','pool600k'),
                 ('latest600k','early17k'), ('latest600k','v0')]
PROTOCOL = 'ee641-final-tournament-v1-20261124'


def digest_doc(doc):
    return hashlib.sha256(json.dumps({k:v for k,v in doc.items() if k != 'sha256'},
                    sort_keys=True, separators=(',',':')).encode()).hexdigest()


def atomic_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def exclusions():
    """All known prior manifests must exist; reject changed/invalid source manifests."""
    from chess_rl.evaluation.positions import DEFAULT_MANIFEST, verify_manifest
    from chess_rl.evaluation.stockfish import DEFAULT_EXPANDED
    from chess_rl.evaluation.stockfish_confirmation import CONFIRM_MANIFEST
    paths = [ho.MANIFEST, mb.DATA, mc.FROZEN_OPENINGS,
             Path(DEFAULT_MANIFEST), Path(DEFAULT_EXPANDED), Path(CONFIRM_MANIFEST)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Cannot establish exclusion history. Missing prior manifests:\n  '
                                + '\n  '.join(missing))
    old = [read_json(p) for p in paths]
    ho.validate_manifest(old[0]); mb.verify_openings(old[1]); mc.validate_openings(old[2])
    for doc in old[3:]:
        verify_manifest(doc)
    excluded_fens = set()
    excluded_sequences = set()
    october_prefixes = set()
    excluded_games = set()
    for j, doc in enumerate(old):
        if j == 0:
            openings = doc['train'] + doc['eval']
        elif j in (1,2):
            openings = doc['openings']
            # The older Maia manifests did not retain source IDs. Match their
            # original opening prefixes against October game paths instead.
            october_prefixes.update(tuple(x) for x in openings)
        else:
            entries = doc.get('dev',[]) + doc.get('confirm',[])
            excluded_games.update(str(x['game_id']) for x in entries)
            openings = [x[condition] for x in entries for condition in ('normal','modified')]
        for sequence in openings:
            excluded_sequences.add(tuple(sequence))
            excluded_fens.add(board_from_opening(sequence).fen())
    return {
        'prior_manifests': {p.name: sha256(p) for p in paths},
        'excluded_fens': excluded_fens, 'excluded_sequences': excluded_sequences,
        'excluded_games': excluded_games, 'october_prefixes': october_prefixes,
        # Older Maia opening manifests don't retain source game identifiers.
        # For those, prefix-based rejection excludes any recognizable original
        # game path (and may over-exclude unrelated games sharing a prefix).
        'unknown_source_ids_in': [mb.DATA.name, mc.FROZEN_OPENINGS.name, ho.MANIFEST.name],
    }


def verify_openings(doc):
    if (doc.get('schema') != 1 or doc.get('protocol') != PROTOCOL or
            doc.get('seed') != SEED or len(doc.get('openings',[])) != N_EVAL + N_SMOKE or
            doc.get('eval_indices') != [0,N_EVAL] or
            doc.get('smoke_indices') != [N_EVAL,N_EVAL+N_SMOKE] or
            doc.get('sha256') != digest_doc(doc)):
        raise RuntimeError('Frozen tournament opening manifest is invalid or changed.')
    exclusion = exclusions()
    if doc['prior_manifests'] != exclusion['prior_manifests']:
        raise RuntimeError('An earlier exclusion manifest changed after dataset freeze.')
    used_fens, used_moves, used_ids = set(), set(), set()
    for row in doc['openings']:
        sequence = row['uci']
        fen = board_from_opening(sequence).fen()
        if (fen != row['fen'] or tuple(sequence) in used_moves or fen in used_fens or
                row['source_game_id'] in used_ids or
                row['source_game_id'] in exclusion['excluded_games'] or
                fen in exclusion['excluded_fens'] or
                tuple(sequence) in exclusion['excluded_sequences'] or
                board_from_opening(sequence).is_game_over(claim_draw=True)):
            raise RuntimeError('Duplicate/terminal/overlapping frozen opening: '+str(row))
        used_fens.add(fen); used_moves.add(tuple(sequence)); used_ids.add(row['source_game_id'])
    return doc


def prepare(source=None, max_scanned=2000000):
    if DATA.is_file():
        doc = verify_openings(read_json(DATA))
        print(f'Existing {N_EVAL} tournament and {N_SMOKE} smoke openings verified: {DATA}')
        return doc
    exclusion = exclusions()
    seen = set(exclusion['excluded_fens'])
    seen_ids = set(exclusion['excluded_games'])
    chosen = []
    scanned = 0
    # Match the October streaming methodology used for independent Maia confirmation.
    from chess_rl.evaluation.maia_confirmation import october_stream
    print('Streaming October 2026 rated standard games, selecting fresh paired starts...')
    with october_stream(source) as stream:
        for raw in read_raw_games(stream):
            scanned += 1
            if scanned > max_scanned:
                break
            header = read_headers(raw)
            if selection_reason(header) != 'accepted':
                continue
            date = header.get('UTCDate', header.get('Date', ''))
            if not date.startswith('2026.10.'):
                continue
            game_id = str(header.get('Site') or hashlib.sha256(raw.encode()).hexdigest())
            if game_id in seen_ids:
                continue
            game = chess.pgn.read_game(io.StringIO(raw))
            if game is None or game.errors:
                continue
            # Exclude any source game displaying a recognizable old Maia start as
            # a prefix; game IDs weren't saved by those older manifests.
            prefix = []
            shared_old_prefix = False
            for node in game.mainline():
                prefix.append(node.move.uci())
                if tuple(prefix) in exclusion['october_prefixes']:
                    shared_old_prefix = True
                    break
                if len(prefix) >= 30:
                    break
            if shared_old_prefix:
                continue
            sequence = ho.opening_from_game(game, game_id, SEED)
            if sequence is None:
                continue
            position = board_from_opening(sequence)
            fen = position.fen()
            if fen in seen or tuple(sequence) in exclusion['excluded_sequences']:
                continue
            chosen.append({'uci': sequence, 'fen': fen,
                           'source_game_id': game_id, 'source_date': date})
            seen.add(fen); seen_ids.add(game_id)
            if len(chosen) >= N_EVAL + N_SMOKE:
                break
            if scanned % 10000 == 0:
                print(f'  scanned {scanned:,}, unique new openings {len(chosen)}', flush=True)
    if len(chosen) != N_EVAL + N_SMOKE:
        raise RuntimeError(f'Only {len(chosen)} fresh starts found after scanning {scanned:,} games. '
                           'No manifest written. Use a larger --max-scanned or local October PGN.')
    random.Random(SEED).shuffle(chosen)
    doc = {
        'schema': 1, 'protocol': PROTOCOL, 'seed': SEED,
        'source': str(Path(source).resolve()) if source else mc.OCTOBER_URL,
        'selection': 'first 514 acceptable new October sources, seed-shuffled',
        'scanned_source_games': scanned, 'prior_manifests': exclusion['prior_manifests'],
        'exclusion_counts': {'recorded_source_ids': len(exclusion['excluded_games']),
                             'prior_start_fens': len(exclusion['excluded_fens'])},
        'disclosure': 'Older Maia opening sets lack game IDs; exact FENs and detectable opening '
                      'prefixes were excluded, but whole-game disjointness cannot be proven for those sets.',
        'openings': chosen, 'eval_indices':[0,N_EVAL],
        'smoke_indices': [N_EVAL, N_EVAL+N_SMOKE],
    }
    doc['sha256'] = digest_doc(doc)
    verify_openings(doc)
    atomic_json(DATA, doc)
    print('FROZEN:', DATA, 'sha256', doc['sha256'])
    return doc


def verify_model_hashes():
    for name,(path,expected) in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing {name}: {path}')
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f'{name} changed: expected {expected}, got {actual}')
    return {name: expected for name,(_,expected) in MODELS.items()}


def config():
    doc = verify_openings(read_json(DATA))
    hashes = verify_model_hashes()
    lc0 = mb.find_lc0()
    weights = mb.available_weights((1900,))
    lc0_hash = sha256(lc0)
    # A full source checksum prevents a hot-fixed evaluator from mixing results.
    # The refactored package has different paths and bytes. Hash all active
    # Python modules, not just the eight modules in the historical run.
    sources = sorted((ROOT / 'chess_rl').rglob('*.py'))
    for p in sources:
        if not p.exists():
            raise FileNotFoundError('Missing source for reproducibility: '+str(p))
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,
                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        'protocol': PROTOCOL, 'dataset_sha256': doc['sha256'],
        'previous_manifests': doc['prior_manifests'],
        'checkpoints': hashes,
        'maia_1900_sha256': weights['1900']['sha256'],
        'maia_backend_override': os.environ.get('MAIA_LC0_BACKEND','').strip(),
        'lc0_policyhead_sha256': lc0_hash,
        'maia_algorithm': 'lc0-policyhead, go nodes 1, no MCTS',
        'candidate_algorithm': 'one_move(sample=False), one network pass, no search',
        'max_additional_plies': MAX_PLIES, 'source_hashes': {str(p.relative_to(ROOT)):sha256(p) for p in sources},
        'git_head': commit, 'seed': SEED,
        'primary': 'latest600k-minus-ppo100k versus Maia1900, opening-paired bootstrap',
        'primary_bootstrap_seed': BOOTSTRAP_SEED, 'primary_bootstrap_draws':20000,
        'stageA_games': 5 * N_EVAL * 2, 'stageB_games': 4 * 256 * 2,
        'hardware': {'platform':platform.platform(), 'python':sys.version.split()[0],
                     'torch':torch.__version__, 'cuda_available':torch.cuda.is_available(),
                     'cuda_device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     'chess': getattr(chess,'__version__','unknown')},
    }


def preflight(create=True):
    if not DATA.is_file():
        raise FileNotFoundError('Run tournament-eval.cmd prepare first: '+str(DATA))
    settings = config()
    if MANIFEST.exists():
        saved = read_json(MANIFEST)
        # Machine identity isn't gameplay-critical, but source and protocol identity is.
        if saved != settings:
            raise RuntimeError('Tournament config differs from frozen manifest. NO data were modified. '
                               'Inspect checkpoint/engine/code/Git/environment changes.')
    elif create:
        if GAMES.exists() or SMOKE.exists():
            raise RuntimeError('Found game logs without frozen evaluation manifest. Refusing mixing.')
        atomic_json(MANIFEST, settings)
    print('Preflight passed: 5 locked models, 512+2 disjoint openings, '
          'Maia 1900 policyhead, 400 additional plies.')
    print('Stage A: 5120 games; Stage B: 2048 games; primary: latest600k - ppo100k')
    print('Dataset SHA:',settings['dataset_sha256'])
    print('Checkpoint hashes:',settings['checkpoints'])
    print('Maia binary SHA:',settings['lc0_policyhead_sha256'])
    if not torch.cuda.is_available():
        print('NOTE: CUDA unavailable; match runs will use CPU.')
    return settings



def freeze_stage_lock(stage, values, records=None):
    """Pin per-opponent settings independently for optional later baselines."""
    target=OUT/'locks'/(stage+'.json')
    if target.exists():
        if read_json(target)!=values:
            raise RuntimeError('Locked opponent configuration changed for '+stage)
    else:
        if records and any(row['experiment']==stage for row in records.values()):
            raise RuntimeError('Old '+stage+' games exist without a stage lock.')
        atomic_json(target,values)
    return target


def model_card(name, model):
    """Record actual parameter count and modules instead of assuming architecture."""
    try:
        channels=int(model.channels) if hasattr(model,'channels') else None
        blocks=int(model.blocks) if hasattr(model,'blocks') else None
    except (TypeError, ValueError):
        channels=blocks=None
    row={'sha256':MODELS[name][1], 'trainable_parameters':sum(p.numel() for p in model.parameters()),
         'total_parameters':sum(p.numel() for p in model.parameters()),
         'reported_channels':channels,'reported_blocks':blocks,
         'input_history_channels':61,'policy_action_dimension':4672}
    location=OUT/'model_cards'/f'{name}.json'
    if location.exists():
        if read_json(location)!=row:raise RuntimeError('Model parameter audit changed: '+name)
    else:atomic_json(location,row)


def maia_options(engine):
    """Document the full UCI option keys/defaults, without relying on engine repr."""
    return {str(key): {'type':opt.type,'default':str(opt.default),
                       'min':opt.min,'max':opt.max}
            for key,opt in sorted(engine.options.items())}

def key(record):
    return (record['experiment'], record['candidate'], record['opponent'],
            int(record['opening_id']), record['candidate_color'])


def load_records(path, settings, openings, smoke=False):
    existing = {}
    if not path.exists():
        return existing
    start,end = (N_EVAL,N_EVAL+N_SMOKE) if smoke else (0,N_EVAL)
    with path.open('rb') as f:
        for line_number, raw in enumerate(f,1):
            if not raw.endswith(b'\n'):
                raise RuntimeError(f'Partial last record at line {line_number}: {path}. '
                                   'Repair only after backing up, not silently.')
            row = json.loads(raw)
            identity = key(row)
            if identity in existing:
                raise RuntimeError('Duplicate persisted game: '+str(identity))
            oid = identity[3]
            if not start <= oid < end:
                raise RuntimeError('Opening ID outside allowed smoke/eval partition.')
            if (row.get('dataset_sha256') != settings['dataset_sha256'] or
                row.get('protocol') != PROTOCOL or
                row.get('configuration_sha256') != digest_doc(settings) or
                row.get('candidate_model_sha256') != settings['checkpoints'].get(identity[1].replace('_value1','')) or
                row.get('opponent_model_sha256') != settings['checkpoints'].get(identity[2]) or
                row.get('opening_uci') != openings['openings'][oid]['uci'] or
                row.get('candidate_color') not in ('white','black') or
                row.get('truncated') not in (True,False) or
                (row['score'] is None) != row['truncated'] or
                (row['score'] not in (0.,.5,1.,None))):
                raise RuntimeError('Invalid saved game: '+str(identity))
            if identity[0] == 'headtohead':
                if (identity[1],identity[2]) not in HEAD_MATCHUPS or oid >=256 and not smoke:
                    raise RuntimeError('Unrecognized head-to-head pairing.')
            elif identity[0] in ('maia1900','maia1500','maia1100'):
                if identity[1] not in MODELS or identity[2] != identity[0]:
                    raise RuntimeError('Unrecognized Maia pairing.')
            elif identity[0] == 'stockfish_ladder':
                if (identity[1] not in ('v0','ppo100k','latest600k') or
                    identity[2] not in ('stockfish_1400','stockfish_1600',
                    'stockfish_1800','stockfish_2000','stockfish_2200') or
                    (oid >= 50 and not smoke)):
                    raise RuntimeError('Invalid Stockfish ladder game identity.')
            elif identity[0] == 'value_lookahead':
                if (identity[1] not in ('v0_value1','latest600k_value1') or
                    identity[2] != 'maia1900' or (oid >= 128 and not smoke)):
                    raise RuntimeError('Invalid value-lookahead game identity.')
            else:
                raise RuntimeError('Unrecognized experiment in log: '+str(identity))
            existing[identity] = row
    return existing


def append_record(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(row, sort_keys=True, separators=(',',':'))+'\n'
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())


def game_play(opening, candidate_color, model_move, opponent_move, max_plies=MAX_PLIES):
    """Play from real history; return the exact additional move list and termination."""
    board = board_from_opening(opening)
    color = chess.WHITE if candidate_color == 'white' else chess.BLACK
    extra=[]
    t0=time.perf_counter()
    for ply in range(max_plies+1):
        outcome=board.outcome(claim_draw=True)
        if outcome is not None:
            score=.5 if outcome.winner is None else float(outcome.winner==color)
            return {'score':score, 'truncated':False,
                    'winner': None if outcome.winner is None else ('white' if outcome.winner else 'black'),
                    'termination':outcome.termination.name,'plies':ply,'moves_uci':extra,
                    'wall_seconds':round(time.perf_counter()-t0,4)}
        if ply==max_plies:
            return {'score':None, 'truncated':True,'winner':None,'termination':'MAX_PLIES',
                    'plies':ply,'moves_uci':extra,'wall_seconds':round(time.perf_counter()-t0,4)}
        move=model_move(board) if board.turn==color else opponent_move(board)
        if move is None or move not in board.legal_moves:
            raise RuntimeError(f'Invalid move at ply {ply}: {move} on {board.fen()}')
        board.push(move); extra.append(move.uci())
    raise AssertionError('Unreachable')


def maia_move(engine, board, game_token):
    # Lc0's algorithm is selected by the policyhead filename, not the UCI nodes count.
    result = engine.play(board, chess.engine.Limit(nodes=1), game=game_token,
                         info=chess.engine.INFO_BASIC)
    if result.move is None or result.move not in board.legal_moves:
        raise RuntimeError('Maia returned no legal move.')
    return result.move


def row_for(settings, opening_doc, experiment, candidate, opponent, oid, color, outcome):
    return {'dataset_sha256': settings['dataset_sha256'],
            'protocol': PROTOCOL, 'configuration_sha256': digest_doc(settings),
            'candidate_model_sha256': settings['checkpoints'].get(candidate.replace('_value1','')),
            'opponent_model_sha256': settings['checkpoints'].get(opponent),
            'experiment':experiment,'candidate':candidate,'opponent':opponent,
            'opening_id':oid,'candidate_color':color,
            'opening_uci':opening_doc['openings'][oid]['uci'],
            'opening_fen':opening_doc['openings'][oid]['fen'],
            'source_game_id':opening_doc['openings'][oid]['source_game_id'], **outcome}


def smoke():
    settings=preflight()
    doc=verify_openings(read_json(DATA))
    rows=load_records(SMOKE,settings,doc,smoke=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lc0=mb.find_lc0(); weights=mb.available_weights((1900,))
    engine=mb.launch_engine(lc0,Path(weights['1900']['path']))
    try:
        freeze_stage_lock('maia1900', {'weights_sha256':weights['1900']['sha256'],
          'lc0_sha256':sha256(lc0),'backend_override':settings['maia_backend_override'],
          'algorithm':'policyhead','go_nodes':1,'uci_options':maia_options(engine)})
        for model_name in ('v0','ppo100k'):
            model=read_historical(MODELS[model_name][0],device); model.eval(); model_card(model_name,model)
            for oid in range(N_EVAL,N_EVAL+N_SMOKE):
                for color in ('white','black'):
                    k=('maia1900',model_name,'maia1900',oid,color)
                    if k in rows: continue
                    token=object()
                    outcome=game_play(doc['openings'][oid]['uci'],color,
                         lambda board:one_move(model,board,device,sample=False)[0],
                         lambda board:maia_move(engine,board,token),max_plies=60)
                    row=row_for(settings,doc,*k[:3],oid,color,outcome)
                    append_record(SMOKE,row);rows[k]=row
            del model
        # Smoke direct model-vs-model on separate openings.
        a=read_historical(MODELS['latest600k'][0],device);a.eval(); model_card('latest600k',a)
        b=read_historical(MODELS['ppo100k'][0],device);b.eval(); model_card('ppo100k',b)
        for oid in range(N_EVAL,N_EVAL+N_SMOKE):
            for color in ('white','black'):
                k=('headtohead','latest600k','ppo100k',oid,color)
                if k in rows: continue
                outcome=game_play(doc['openings'][oid]['uci'],color,
                    lambda board:one_move(a,board,device,sample=False)[0],
                    lambda board:one_move(b,board,device,sample=False)[0],max_plies=60)
                row=row_for(settings,doc,*k[:3],oid,color,outcome)
                append_record(SMOKE,row);rows[k]=row
        del a,b
    finally:
        engine.quit()
    if len(rows)!=12:
        raise RuntimeError(f'Expected 12 smoke games, saw {len(rows)}.')
    atomic_json(SMOKE_PASS,{'dataset_sha256':settings['dataset_sha256'],'manifest_sha256':sha256(MANIFEST),
                            'games':len(rows),'note':'60-ply smoke caps, separate held-out starts'})
    print('SMOKE PASSED: 12 games on 2 non-evaluation openings, including both colors.')


def require_smoke(settings):
    if not SMOKE_PASS.exists():
        raise RuntimeError('Run tournament-eval.cmd smoke before the main tournament.')
    report=read_json(SMOKE_PASS)
    if (report.get('dataset_sha256')!=settings['dataset_sha256'] or
        report.get('manifest_sha256')!=sha256(MANIFEST) or report.get('games')!=12):
        raise RuntimeError('Smoke proof is not valid for this experiment.')


def require_completed_schedule(records, stage):
    if stage=='maia1900':
        expected={('maia1900',name,'maia1900',oid,color)
                  for name in MODELS for oid in range(N_EVAL) for color in ('white','black')}
    elif stage=='headtohead':
        expected={('headtohead',a,b,oid,color)
                  for a,b in HEAD_MATCHUPS for oid in range(256) for color in ('white','black')}
    else:raise ValueError(stage)
    missing=expected-set(records)
    if missing:
        raise RuntimeError(f'Finish {stage} first: {len(missing)} scheduled games not saved.')


def run_maia(rating=1900):
    settings=preflight();require_smoke(settings)
    doc=verify_openings(read_json(DATA));records=load_records(GAMES,settings,doc)
    if rating!=1900:
        require_completed_schedule(records,'maia1900')
        require_completed_schedule(records,'headtohead')
    if rating not in (1900,1500,1100):raise ValueError('Invalid Maia rating')
    label='maia'+str(rating)
    pairs=512 if rating==1900 else 256 if rating==1500 else 128
    weights=mb.available_weights((rating,))
    engine=mb.launch_engine(mb.find_lc0(),Path(weights[str(rating)]['path']))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        freeze_stage_lock(label, {'weights_sha256':weights[str(rating)]['sha256'],
          'lc0_sha256':sha256(mb.find_lc0()),'backend_override':settings['maia_backend_override'],
          'algorithm':'policyhead','go_nodes':1,'uci_options':maia_options(engine)},records)
        for model_name,(path,_) in MODELS.items():
            remaining=[(oid,color) for oid in range(pairs) for color in ('white','black')
                       if (label,model_name,label,oid,color) not in records]
            if not remaining:continue
            model=read_historical(path,device);model.eval(); model_card(model_name,model)
            print(f'{model_name} against Maia {rating}: {len(remaining)} games remaining',flush=True)
            for number,(oid,color) in enumerate(remaining,1):
                k=(label,model_name,label,oid,color)
                token=object()
                outcome=game_play(doc['openings'][oid]['uci'],color,
                    lambda board:one_move(model,board,device,sample=False)[0],
                    lambda board:maia_move(engine,board,token))
                row=row_for(settings,doc,*k[:3],oid,color,outcome)
                append_record(GAMES,row);records[k]=row
                if number%32==0 or number==len(remaining):
                    print(f'  {model_name}: {number}/{len(remaining)} new games saved',flush=True)
            del model
            report(experiment=label,quiet=True)
    finally:
        engine.quit()
    report(experiment=label)


def run_headtohead():
    settings=preflight();require_smoke(settings)
    doc=verify_openings(read_json(DATA));records=load_records(GAMES,settings,doc)
    require_completed_schedule(records,'maia1900')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for a,b in HEAD_MATCHUPS:
        remaining=[(oid,color) for oid in range(256) for color in ('white','black')
                   if ('headtohead',a,b,oid,color) not in records]
        if not remaining:continue
        model_a=read_historical(MODELS[a][0],device);model_a.eval(); model_card(a,model_a)
        model_b=read_historical(MODELS[b][0],device);model_b.eval(); model_card(b,model_b)
        print(f'{a} versus {b}: {len(remaining)} games remaining',flush=True)
        for number,(oid,color) in enumerate(remaining,1):
            k=('headtohead',a,b,oid,color)
            outcome=game_play(doc['openings'][oid]['uci'],color,
                lambda board:one_move(model_a,board,device,sample=False)[0],
                lambda board:one_move(model_b,board,device,sample=False)[0])
            row=row_for(settings,doc,*k[:3],oid,color,outcome)
            append_record(GAMES,row);records[k]=row
            if number%32==0 or number==len(remaining):
                print(f'  {a} vs {b}: {number}/{len(remaining)} new games saved',flush=True)
        del model_a,model_b
        report(experiment='headtohead',quiet=True)
    report(experiment='headtohead')


def result_to_pgn(row):
    game=chess.pgn.Game()
    candidate_white=row['candidate_color']=='white'
    game.headers['Event']='EE641 '+row['experiment']
    game.headers['White']=row['candidate'] if candidate_white else row['opponent']
    game.headers['Black']=row['opponent'] if candidate_white else row['candidate']
    game.headers['Site']='Local tournament'
    game.headers['Result']='*' if row['truncated'] else (
        '1/2-1/2' if row['score']==.5 else
        ('1-0' if candidate_white == (row['score']==1.) else '0-1'))
    game.headers['OpeningID']=str(row['opening_id'])
    game.headers['SourceGame']=row['source_game_id']
    game.headers['Termination']=row['termination']
    parent=game;board=chess.Board()
    for move in row['opening_uci']+row['moves_uci']:
        m=chess.Move.from_uci(move)
        if m not in board.legal_moves:raise RuntimeError('Illegal move while reconstructing PGN')
        parent=parent.add_variation(m);board.push(m)
    outcome=board.outcome(claim_draw=True)
    if row['truncated'] and outcome is not None:
        raise RuntimeError('Truncated game has chess-rule terminal board: '+str(key(row)))
    if not row['truncated']:
        if outcome is None:raise RuntimeError('Saved completed game is not terminal: '+str(key(row)))
        fen_result=board.result(claim_draw=True)
        if fen_result!=game.headers['Result']:
            raise RuntimeError('PGN result does not match board: '+str(key(row)))
    return game


def export_pgn(records):
    path=OUT/'games.pgn';tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        exporter=chess.pgn.FileExporter(f)
        for row in sorted(records.values(),key=key):
            result_to_pgn(row).accept(exporter)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return path


def report(experiment=None,quiet=False):
    settings=preflight(create=False)
    if not MANIFEST.exists():raise FileNotFoundError('Frozen manifest missing')
    doc=verify_openings(read_json(DATA)); records=load_records(GAMES,settings,doc)
    stages={
      'maia1900': [('maia1900',name,'maia1900',512) for name in MODELS],
      'headtohead':[('headtohead',a,b,256) for a,b in HEAD_MATCHUPS],
      'maia1500':[('maia1500',name,'maia1500',256) for name in MODELS],
      'maia1100':[('maia1100',name,'maia1100',128) for name in MODELS],
    }
    selection=[experiment] if experiment else list(stages)
    for stage in selection:
        if stage not in stages:continue
        group=stages[stage]
        summary=[describe_match(records,e,a,b,n,seed=BOOTSTRAP_SEED+j)
                 for j,(e,a,b,n) in enumerate(group)]
        expected=sum(n*2 for _,_,_,n in group)
        played=sum(row['recorded_games'] for row in summary)
        contents={'stage':stage,'scheduled':expected,'recorded':played,
                  'complete':played==expected,'models_or_matchups':summary,
                  'note':'Truncated games are not scored as draws; intervals resample two-color openings.'}
        if stage=='maia1900':
            contents['primary']=primary_report(records,512,full_schedule_complete=played==expected)
            contents['secondary_exploratory']={
                a+'-minus-'+b:paired_model_difference(records,a,b,'maia1900','maia1900',512,
                    BOOTSTRAP_SEED+j+100) for j,(a,b) in enumerate((
                    ('latest600k','v0'),('early17k','v0'),('pool600k','latest600k'),
                    ('ppo100k','v0')))}
            atomic_json(OUT/'primary_predeclared_test.json',contents['primary'])
        if stage=='headtohead':
            contents['comparisons_exploratory']=[head_to_head_comparison(records,a,b,256,
                    BOOTSTRAP_SEED+j+200) for j,(a,b) in enumerate(HEAD_MATCHUPS)]
        atomic_json(OUT/(stage+'_summary.json'),contents)
        if not quiet:
            print(f'{stage}: {played}/{expected} games saved.')
            for r in summary:
                print(f'  {r["candidate"]} vs {r["opponent"]}: '
                      f'W{r["wins"]} D{r["draws"]} L{r["losses"]} '
                      f'T{r["truncated"]}, score={r["paired_opening_score"]}, '
                      f'complete pairs={r["fully_completed_pairs"]}')
            if stage=='maia1900':
                print('PRIMARY:',contents['primary']['status'],
                      contents['primary']['difference'],contents['primary']['ci95'])
    if not quiet:
        report_lines=['# EE641 Final Tournament: Frozen Results', '',
            f'Protocol: `{PROTOCOL}`. Fixed dataset SHA-256: `{settings["dataset_sha256"]}`.',
            '', 'The primary test is **latest600k minus ppo100k** in two-color',
            'opening-paired match score against Maia1900. This is competitive',
            'win/draw/loss performance, not Stockfish centipawn quality.', '',
            '## Tournament schedule', '']
        for stage in ('maia1900','headtohead','maia1500','maia1100'):
            f=OUT/(stage+'_summary.json')
            if not f.exists():continue
            summary=read_json(f)
            report_lines.append(f'- **{stage}:** {summary["recorded"]}/{summary["scheduled"]} recorded games')
        primary_path=OUT/'primary_predeclared_test.json'
        if primary_path.exists():
            pp=read_json(primary_path)
            report_lines+=['', '## Prespecified primary test',
                f'- Decision: **{pp["status"]}**',
                f'- Observed paired score difference: {pp["difference"]}',
                f'- 95% opening-cluster bootstrap interval: {pp["ci95"]}',
                f'- Complete four-game opening clusters: {pp["complete_four_game_clusters"]}/512',
                f'- Unusable opening clusters: {pp["excluded_clusters"]}',
                '- Incomplete matches were never scored as draws.']
        report_lines+=['', '## Interpretation and limitations',
            'Only one Maia1900 comparison is confirmatory; all other contrasts are exploratory.',
            'Maia 1900 denotes a move-imitation model, not an earned human Elo.',
            'Source ID overlap was excluded where IDs were retained; older Maia manifests',
            'lack source IDs, so whole-game separation from those sets cannot be guaranteed.',
            'A non-significant result is **inconclusive** rather than equivalence.',
            'Training remained search-free. Stockfish and value lookahead are evaluation-only.',
            'Previous Stockfish and puzzle experiments measure different quantities.', '']
        atomic_text=OUT/'README_RESULTS.md'
        atomic_text.parent.mkdir(parents=True,exist_ok=True)
        temp=atomic_text.with_suffix('.tmp')
        temp.write_text('\n'.join(report_lines),encoding='utf-8')
        os.replace(temp,atomic_text)
        from chess_rl.evaluation.tournament_plots import plot_results
        plot_results(OUT)
        if records:
            print('Exporting complete, replayable PGN...')
            export_pgn(records)
        print('Results directory:',OUT)
    return records


def configure_independent_run(check_models=True):
    """Use a separate manifest/output namespace and freshly pinned model hashes."""
    global DATA, OUT, MANIFEST, GAMES, SMOKE, SMOKE_PASS, MODELS
    DATA = ROOT / 'data' / 'processed' / 'final_tournament_independent.json'
    OUT = ROOT / 'outputs' / 'final_tournament_independent_refactored'
    MANIFEST = OUT / 'manifest.json'
    GAMES = OUT / 'games.jsonl'
    SMOKE = OUT / 'smoke_games.jsonl'
    SMOKE_PASS = OUT / 'smoke_pass.json'
    if check_models:
        missing = [str(path) for path, _ in MODELS.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError('Missing newly trained checkpoints: ' + ', '.join(missing))
        MODELS = {name: (path, sha256(path)) for name, (path, _) in MODELS.items()}
    print('INDEPENDENT reproduction. Output:', OUT)


def main():
    parser=argparse.ArgumentParser(description='EE641 frozen, search-free final tournament')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--source',default=None)
    p.add_argument('--max-scanned',type=int,default=2000000)
    for cmd in ('preflight','smoke','maia1900','headtohead','maia1500','maia1100','report'):
        sub.add_parser(cmd)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.source,args.max_scanned)
    elif args.command=='preflight':preflight()
    elif args.command=='smoke':smoke()
    elif args.command=='maia1900':run_maia(1900)
    elif args.command=='headtohead':run_headtohead()
    elif args.command=='maia1500':run_maia(1500)
    elif args.command=='maia1100':run_maia(1100)
    elif args.command=='report':report()

if __name__=='__main__':
    main()
