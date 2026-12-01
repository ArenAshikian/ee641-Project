"""One command interface for model, training, evaluation and analysis."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

TRAIN = {
    'supervised': ('training.supervised',),
    'initial': ('training.ppo', '--mode', 'train'),
    'pilot': ('training.ppo', '--mode', 'pilot'),
    'warmup': ('training.warmup',),
    'scale': ('training.scale',),
    'latest': ('training.latest',),
    'historical': ('training.historical',),
    'benchmark': ('training.benchmark',),
}
EVAL = {
    'puzzles': ('evaluation.puzzles',), 'puzzle-sweep': ('evaluation.puzzle_sweep',),
    'positions': ('evaluation.positions',), 'stockfish': ('evaluation.stockfish',),
    'stockfish-confirm': ('evaluation.stockfish_confirmation',),
    'maia': ('evaluation.maia',), 'maia-confirm': ('evaluation.maia_confirmation',),
    'maia-download': ('evaluation.maia', '--mode', 'download'),
    'initial-ppo': ('training.ppo', '--mode', 'eval'),
    'tournament': ('evaluation.tournament',), 'search': ('evaluation.search',),
}
SCRIPTS = {'figures': 'scripts.generate_figures', 'training-plots': 'scripts.training_plots',
           'puzzle-view': 'scripts.puzzle_view'}
# Old command aliases for the main protocols, not historical pilot programs.
ALIASES = {
    'train-v0': ['train','supervised'], 'train-supervised': ['train','supervised'],
    'ppo-train': ['train','initial'], 'ppo-pilot': ['train','pilot'],
    'ppo-long': ['train','warmup'], 'ppo-scale': ['train','scale'],
    'ppo-continue': ['train','latest'], 'ppo-historical': ['train','historical'],
    'ppo-batch-bench': ['train','benchmark'], 'ppo-eval': ['evaluate','initial-ppo'],
    'maia': ['evaluate','maia'], 'maia-download': ['evaluate','maia-download'],
    'maia-confirm': ['evaluate','maia-confirm'], 'puzzle': ['evaluate','puzzles'],
    'puzzle-sweep': ['evaluate','puzzle-sweep'], 'position': ['evaluate','positions'],
    'position-v2': ['evaluate','stockfish'], 'position-confirm': ['evaluate','stockfish-confirm'],
    'tournament': ['evaluate','tournament'], 'search-baseline': ['evaluate','search'],
    'puzzle-plots': ['plot','puzzle'], 'position-plots': ['plot','position'],
    'lichess-s49': ['lichess','--s49'],
    'reproduce-latest': ['train','latest','train'],
    'reproduce-tournament': ['evaluate','tournament'],
}


def invocation(args):
    """Resolve CLI aliases without importing Torch or running any work."""
    first, *rest = args
    if first in ALIASES:
        args = ALIASES[first] + rest
        first, *rest = args
    if first in ('train','evaluate'):
        if not rest or rest[0] in ('-h','--help'):
            return None
        action,*tail = rest
        routes = TRAIN if first == 'train' else EVAL
        if action not in routes:
            raise ValueError(f'Unknown {first} action {action!r}.')
        module,*fixed = routes[action]
        return ('chess_rl.'+module, *fixed, *tail)
    if first in ('model','demo','infer'):
        return ('chess_rl.inference',first,*rest)
    if first == 'lichess': return ('chess_rl.lichess_bot',*rest)
    if first == 'plot': return ('chess_rl.evaluation.plots',*rest)
    if first == 'tests': return ('pytest','-q',*(rest or ['tests']))
    if first in SCRIPTS: return (SCRIPTS[first],*rest)
    raise ValueError(f'Unknown command {first!r}. Run --help.')


def run_config(args):
    """Run an explicit preset of existing stage arguments; no new PPO semantics."""
    p=argparse.ArgumentParser(prog='run.cmd preset')
    p.add_argument('config',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(args)
    doc=json.loads(a.config.read_text(encoding='utf-8'))
    command=doc.get('command')
    if (not isinstance(command,list) or len(command)<2 or command[0] not in ('train','evaluate')
            or not all(isinstance(x,str) for x in command)):
        p.error('Preset must contain a train/evaluate command as a list of strings.')
    print('Preset:', ' '.join(command),flush=True)
    if a.dry_run:
        invocation(command)
        return 0
    return main(command)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ('-h','--help','help'):
        print('EE641 | run.cmd COMMAND [arguments] | python -m chess_rl COMMAND [arguments]')
        print('train:     '+', '.join(TRAIN))
        print('evaluate:  '+', '.join(EVAL))
        print('other:     model, infer, demo, lichess, plot, figures, training-plots, puzzle-view, tests, preset')
        print('Use train STAGE --help or evaluate BENCHMARK --help for options. See README.md.')
        return 0
    if args[0]=='preset': return run_config(args[1:])
    try: resolved=invocation(args)
    except ValueError as e:
        print(e,file=sys.stderr);return 2
    if resolved is None:
        print('Stages: '+', '.join(TRAIN if args[0]=='train' else EVAL));return 0
    module,*rest=resolved
    # Tournament and search must share the same imported module state, particularly
    # when a separate independent-run output/manifest namespace is selected.
    if module in ('chess_rl.evaluation.tournament','chess_rl.evaluation.search'):
        independent='--independent-run' in rest
        rest=[x for x in rest if x!='--independent-run']
        if independent:
            from chess_rl.evaluation import tournament as ft
            if not rest or rest[0] not in ('--help','-h'):
                ft.configure_independent_run(check_models=not rest or rest[0]!='prepare')
        if module.endswith('.tournament') and rest and rest[0] in ('stockfish-ladder','value-lookahead','baseline-report'):
            module='chess_rl.evaluation.search'
            if rest[0]=='baseline-report': rest[0]='report'
        target=importlib.import_module(module)
        previous=sys.argv
        try:
            sys.argv=[module,*rest]
            target.main()
        finally: sys.argv=previous
        return 0
    return subprocess.call([sys.executable,'-m',module,*rest])

if __name__=='__main__':
    raise SystemExit(main())
