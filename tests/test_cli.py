"""Dependency-light tests of the consolidated command surface."""
import json
from pathlib import Path
import pytest
from chess_rl.__main__ import invocation, main, TRAIN, EVAL


def test_main_training_routes():
    assert invocation(['train','supervised','--positions','100000']) == (
        'chess_rl.training.supervised','--positions','100000')
    assert invocation(['train','initial','--iterations','10']) == (
        'chess_rl.training.ppo','--mode','train','--iterations','10')
    assert invocation(['train','latest','train','--independent-run','--steps','1100']) == (
        'chess_rl.training.latest','train','--independent-run','--steps','1100')


def test_evaluation_and_inference_routes():
    assert invocation(['evaluate','tournament','--independent-run','prepare']) == (
        'chess_rl.evaluation.tournament','--independent-run','prepare')
    assert invocation(['infer','--checkpoint','model.pt']) == (
        'chess_rl.inference','infer','--checkpoint','model.pt')
    assert invocation(['plot','puzzle','--csv','p.csv','--outdir','out']) == (
        'chess_rl.evaluation.plots','puzzle','--csv','p.csv','--outdir','out')


def test_legacy_aliases():
    assert invocation(['tournament','preflight']) == invocation(['evaluate','tournament','preflight'])
    assert invocation(['reproduce-latest','--independent-run','--steps','1100']) == invocation(
        ['train','latest','train','--independent-run','--steps','1100'])
    assert invocation(['lichess-s49','selftest']) == ('chess_rl.lichess_bot','--s49','selftest')


def test_presets_resolve_without_running_training():
    root=Path(__file__).resolve().parents[1]
    for path in sorted((root/'configs').glob('*.json')):
        assert invocation(json.loads(path.read_text())['command'])
        assert main(['preset',str(path),'--dry-run']) == 0


def test_all_group_routes_have_files():
    root=Path(__file__).resolve().parents[1]/'chess_rl'
    for module,*_ in [*TRAIN.values(),*EVAL.values()]:
        assert (root/Path(*module.split('.')).with_suffix('.py')).is_file()
    with pytest.raises(ValueError): invocation(['train','unknown'])
