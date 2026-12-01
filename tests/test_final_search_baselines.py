"""Integration sanity tests. Requires the project python-chess + torch dependencies."""
import pytest
chess=pytest.importorskip('chess')
torch=pytest.importorskip('torch')

from chess_rl.evaluation.tournament import game_play, result_to_pgn
from chess_rl.evaluation.search import lookahead_move


class ZeroValueModel(torch.nn.Module):
    def forward(self,x):
        return (torch.zeros((x.shape[0],4672),device=x.device),
                torch.zeros((x.shape[0],1),device=x.device))


def test_forced_mate_is_scored_from_right_perspective():
    opening=['e2e4','e7e5','d1h5','b8c6','f1c4','g8f6']
    result=game_play(opening,'white',lambda b:chess.Move.from_uci('h5f7'),
                     lambda b:None, max_plies=4)
    assert result['score']==1. and result['winner']=='white'
    assert result['termination']=='CHECKMATE' and not result['truncated']


def test_max_plies_never_scores_as_draw():
    result=game_play([],'white',lambda b:None,lambda b:None,max_plies=0)
    assert result['truncated'] and result['score'] is None
    assert result['termination']=='MAX_PLIES'


def test_illegal_move_fails_loudly():
    with pytest.raises(RuntimeError,match='Invalid move'):
        game_play([],'white',lambda b:chess.Move.from_uci('e2e5'),
                  lambda b:None,max_plies=2)


def test_threefold_history_is_preserved():
    repeated=['g1f3','g8f6','f3g1','f6g8']*2
    result=game_play(repeated,'white',lambda b:None,lambda b:None,max_plies=4)
    assert result['score']==.5 and not result['truncated']
    assert result['termination'] in ('THREEFOLD_REPETITION','FIVEFOLD_REPETITION')


def test_value_lookahead_prefers_immediate_checkmate():
    board=chess.Board()
    for u in ['e2e4','e7e5','d1h5','b8c6','f1c4','g8f6']:
        board.push_uci(u)
    move,calls=lookahead_move(ZeroValueModel(),board,torch.device('cpu'))
    assert move.uci()=='h5f7'
    assert calls >= 2


def test_full_pgn_reconstruction_and_result():
    opening=['e2e4','e7e5','d1h5','b8c6','f1c4','g8f6']
    outcome=game_play(opening,'white',lambda b:chess.Move.from_uci('h5f7'),lambda b:None)
    row={'experiment':'headtohead','candidate':'latest600k','opponent':'v0',
         'opening_id':1,'candidate_color':'white','opening_uci':opening,
         'source_game_id':'synthetic_test_game',**outcome}
    game=result_to_pgn(row)
    assert game.headers['Result']=='1-0'
    assert game.end().board().is_checkmate()
