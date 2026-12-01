"""Render actual frozen evaluation puzzles as a local HTML gallery, no model required."""
import argparse
import html
import json
from pathlib import Path
import chess
import chess.svg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/processed/puzzle_generalization.json"))
    p.add_argument("--partition", choices=("dev", "confirm"), default="dev")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--output", type=Path, default=Path("outputs/puzzles.html"))
    a = p.parse_args()
    rows = json.loads(a.manifest.read_text(encoding="utf-8"))[a.partition]
    cards = []
    for row in rows[:a.limit]:
        board = chess.Board(row["fen"])
        board.push_uci(row["moves"][0])
        solver = board.turn
        diagram = chess.svg.board(board=board, orientation=solver, size=310)
        solution = board.variation_san([chess.Move.from_uci(m) for m in row["moves"][1:]])
        cards.append(f'<article><h2>{html.escape(row["id"])} | {row["rating"]}</h2>{diagram}<p>{"White" if solver else "Black"} to move</p><p>{html.escape(", ".join(row["themes"]))}</p><details><summary>Show reference solution</summary>{html.escape(solution)}</details><p><a href="https://lichess.org/training/{html.escape(row["id"], quote=True)}">Lichess puzzle</a></p></article>')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text('<!doctype html><meta charset="utf-8"><title>EE641 tactical evaluation</title><style>body{font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}article{border:1px solid #bbb;padding:14px;border-radius:8px}h2{font-size:18px}</style><h1>Frozen tactical evaluation puzzles</h1><p>Reference solutions hidden by default. Evaluation data only; do not use for training.</p><main>'+''.join(cards)+'</main>',encoding="utf-8")
    print(a.output.resolve())


if __name__ == "__main__":
    main()
