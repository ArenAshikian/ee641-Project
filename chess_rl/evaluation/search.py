"""Evaluation-only search baselines. Never used in training or PPO rewards."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import chess
import chess.engine
import numpy as np
import torch

from chess_rl.encoding import encode_board, action_for_move
from chess_rl.evaluation import tournament as ft
from chess_rl.training.ppo import read_historical, one_move, sha256
from chess_rl.evaluation.statistics import pair_scores, paired_bootstrap

SF_SHA256 = '45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0'
STOCKFISH = ft.ROOT / 'engines' / 'stockfish.exe'
SKILL_LEVELS = (1400, 1600, 1800, 2000, 2200)
SKILL_MODELS = ('v0', 'ppo100k', 'latest600k')
SKILL_OPENINGS = 50
STOCKFISH_MOVE_TIME = 0.1  # seconds per move, fixed before the ladder
VALUE_MODELS = ('v0','latest600k')
VALUE_OPENINGS = 128


def stockfish_check():
    if not STOCKFISH.is_file():
        raise FileNotFoundError('Stockfish not found: '+str(STOCKFISH))
    h=sha256(STOCKFISH)
    if h!=SF_SHA256:
        raise RuntimeError('Stockfish executable changed since the confirmed position evaluation.')
    engine=chess.engine.SimpleEngine.popen_uci(str(STOCKFISH),timeout=120)
    try:
        options=engine.options
        if not {'UCI_LimitStrength','UCI_Elo'}.issubset(options):
            raise RuntimeError('This Stockfish does not support UCI_Elo and UCI_LimitStrength.')
        elo=options['UCI_Elo']
        if elo.min is None or elo.max is None or min(SKILL_LEVELS)<elo.min or max(SKILL_LEVELS)>elo.max:
            raise RuntimeError(f'Requested Elo values outside engine UCI_Elo support: {elo.min}-{elo.max}')
        engine.configure({'UCI_LimitStrength':True,'UCI_Elo':SKILL_LEVELS[0]})
        return engine
    except BaseException:
        engine.quit();raise


@torch.no_grad()
def lookahead_move(model, board, device):
    """Depth-1 successor evaluation; child value is from new side-to-move perspective."""
    legal=sorted(board.legal_moves, key=lambda m:m.uci())
    if not legal:raise ValueError('Cannot search on a terminal board.')
    x=torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    logits,_=model(x)
    root_logits=logits.reshape(-1)
    root_side=board.turn
    best_move=None
    best_value=-float('inf')
    best_policy=-float('inf')
    calls=1
    for move in legal:
        board.push(move)
        try:
            outcome=board.outcome(claim_draw=True)
            if outcome is not None:
                if outcome.winner is None:value=0.
                else:value=1. if outcome.winner==root_side else -1.
            else:
                x=torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
                _,child_value=model(x)
                value=-float(child_value.item())
                calls+=1
        finally:
            board.pop()
        p=float(root_logits[action_for_move(board,move)].item())
        # Exact value ties -> root policy preference -> alphabetically earlier UCI.
        if (value>best_value+1e-12 or
             (abs(value-best_value)<=1e-12 and p>best_policy+1e-12)):
            best_move,best_value,best_policy=move,value,p
    return best_move,calls


def stockfish_ladder():
    settings=ft.preflight();ft.require_smoke(settings)
    doc=ft.verify_openings(ft.read_json(ft.DATA))
    saved=ft.load_records(ft.GAMES,settings,doc)
    ft.require_completed_schedule(saved,'maia1900')
    ft.require_completed_schedule(saved,'headtohead')
    engine=stockfish_check()
    ft.freeze_stage_lock('stockfish_ladder', {
        'engine_sha256':SF_SHA256,'limit_strength':True,
        'ratings':list(SKILL_LEVELS),'move_time_seconds':STOCKFISH_MOVE_TIME,
        'opponent':'Stockfish UCI limited strength; no training labels',
        'openings':SKILL_OPENINGS, 'uci_options':ft.maia_options(engine)}, saved)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        for rating in SKILL_LEVELS:
            engine.configure({'UCI_LimitStrength':True,'UCI_Elo':rating})
            for model_name in SKILL_MODELS:
                remaining=[(i,color) for i in range(SKILL_OPENINGS) for color in ('white','black')
                     if ('stockfish_ladder',model_name,f'stockfish_{rating}',i,color) not in saved]
                if not remaining: continue
                model=read_historical(ft.MODELS[model_name][0],device);model.eval(); ft.model_card(model_name,model); ft.model_card(model_name,model)
                print(f'{model_name} vs limited Stockfish {rating}: {len(remaining)} games remaining',flush=True)
                for number,(oid,color) in enumerate(remaining,1):
                    token=object()
                    def sf_move(board):
                        result=engine.play(board,chess.engine.Limit(time=STOCKFISH_MOVE_TIME),game=token)
                        if result.move is None or result.move not in board.legal_moves:
                            raise RuntimeError('Stockfish returned illegal/null move')
                        return result.move
                    k=('stockfish_ladder',model_name,f'stockfish_{rating}',oid,color)
                    outcome=ft.game_play(doc['openings'][oid]['uci'],color,
                        lambda b:one_move(model,b,device,sample=False)[0],sf_move)
                    row=ft.row_for(settings,doc,*k[:3],oid,color,outcome)
                    row['opponent_engine_sha256']=SF_SHA256
                    row['limit_strength']=True
                    row['uci_elo']=rating
                    row['move_time_seconds']=STOCKFISH_MOVE_TIME
                    ft.append_record(ft.GAMES,row);saved[k]=row
                    if number%20==0: print('  recorded',number,flush=True)
                del model
    finally:
        engine.quit()
    baseline_report()


def value_lookahead():
    settings=ft.preflight();ft.require_smoke(settings)
    doc=ft.verify_openings(ft.read_json(ft.DATA))
    saved=ft.load_records(ft.GAMES,settings,doc)
    # Precommitted Stage-A no-search games must exist as a matching reference.
    for model_name in VALUE_MODELS:
        for oid in range(VALUE_OPENINGS):
            for color in ('white','black'):
                if ('maia1900',model_name,'maia1900',oid,color) not in saved:
                    raise RuntimeError('Finish Maia1900 before the search ablation: missing '+str((model_name,oid,color)))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights=ft.mb.available_weights((1900,))
    engine=ft.mb.launch_engine(ft.mb.find_lc0(),Path(weights['1900']['path']))
    ft.freeze_stage_lock('value_lookahead', {
        'engine_sha256':sha256(ft.mb.find_lc0()),
        'maia_weights_sha256':weights['1900']['sha256'],
        'opponent_algorithm':'policyhead no tree search','go_nodes':1,
        'algorithm':'one-ply successor value selection, terminal adjudication, root-policy tie-break',
        'openings':VALUE_OPENINGS,'models':list(VALUE_MODELS)}, saved)
    try:
        for model_name in VALUE_MODELS:
            candidate=model_name+'_value1'
            remaining=[(oid,color) for oid in range(VALUE_OPENINGS) for color in ('white','black')
                if ('value_lookahead',candidate,'maia1900',oid,color) not in saved]
            if not remaining:continue
            model=read_historical(ft.MODELS[model_name][0],device);model.eval(); ft.model_card(model_name,model)
            print(f'Depth-1 {model_name} vs Maia 1900: {len(remaining)} games',flush=True)
            for num,(oid,color) in enumerate(remaining,1):
                calls=[0,0]
                def our_move(board):
                    choice,passes=lookahead_move(model,board,device)
                    calls[0]+=passes;calls[1]+=1
                    return choice
                token=object()
                k=('value_lookahead',candidate,'maia1900',oid,color)
                outcome=ft.game_play(doc['openings'][oid]['uci'],color,our_move,
                    lambda b:ft.maia_move(engine,b,token))
                row=ft.row_for(settings,doc,*k[:3],oid,color,outcome)
                row['model_nn_forward_calls']=calls[0]
                row['model_decisions']=calls[1]
                ft.append_record(ft.GAMES,row);saved[k]=row
                if num%32==0:print('  recorded',num,flush=True)
            del model
    finally:
        engine.quit()
    baseline_report()


def baseline_report():
    settings=ft.preflight(create=False)
    doc=ft.verify_openings(ft.read_json(ft.DATA))
    saved=ft.load_records(ft.GAMES,settings,doc)
    from chess_rl.evaluation.statistics import describe_match
    ladder=[]
    for rating in SKILL_LEVELS:
        for model_name in SKILL_MODELS:
            ladder.append(describe_match(saved,'stockfish_ladder',model_name,
                           f'stockfish_{rating}',SKILL_OPENINGS))
    value=[]
    for model_name in VALUE_MODELS:
        candidate=model_name+'_value1'
        result=describe_match(saved,'value_lookahead',candidate,'maia1900',VALUE_OPENINGS)
        a=pair_scores(saved,candidate,'maia1900','value_lookahead')
        b=pair_scores(saved,model_name,'maia1900','maia1900')
        ids=sorted(set(a)&set(b))
        diff=[a[i]-b[i] for i in ids if i<VALUE_OPENINGS]
        result['search_minus_no_search']={'complete_source_openings':len(diff),
            'difference':float(np.mean(diff)) if diff else None,
            'ci95_exploratory':paired_bootstrap(diff),
            'note':'Same frozen weights, same starting openings; different inference budget.'}
        rows=[r for r in saved.values() if r['experiment']=='value_lookahead' and r['candidate']==candidate]
        calls=sum(r.get('model_nn_forward_calls',0) for r in rows)
        decisions=sum(r.get('model_decisions',0) for r in rows)
        result['forward_passes_per_decision']=calls/decisions if decisions else None
        value.append(result)
    ft.atomic_json(ft.OUT/'search_baselines_summary.json',{
        'note':'Secondary evaluation-only experiments, not part of PPO training.',
        'stockfish_hash':SF_SHA256,'stockfish_move_time_seconds':STOCKFISH_MOVE_TIME,
        'stockfish_uci_elos':list(SKILL_LEVELS),'stockfish_ladder':ladder,'value_depth1':value,
    })
    print('Search baselines summary:',ft.OUT/'search_baselines_summary.json')


def main():
    parser=argparse.ArgumentParser(description='Evaluation-only search baselines')
    parser.add_argument('command',choices=('stockfish-ladder','value-lookahead','report'))
    args=parser.parse_args()
    if args.command=='stockfish-ladder':stockfish_ladder()
    elif args.command=='value-lookahead':value_lookahead()
    else:baseline_report()

if __name__=='__main__':main()
