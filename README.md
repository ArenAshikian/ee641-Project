# Search-Free Chess Through Self-Play Reinforcement Learning

**USC EE 641 — A Computational Introduction to Deep Learning, Fall 2026**  
Aren Ashikian and Henry Spycher

A neural chess agent initialized by supervised human-move prediction and improved with Proximal Policy Optimization (PPO). The deployed agent chooses each move with **one neural forward pass and a legal-action mask**. Neither Stockfish, minimax, MCTS, nor an opening book is used to select training or deployment moves. External opponents and search are used only in evaluation experiments.

**Quick navigation:** [Setup](#3-setup-and-quick-start) · [Data and checkpoints](#4-data-and-original-artifacts) · [Train](#6-train-from-scratch-independent-reproduction) · [Inference](#7-inference-no-engine-needed) · [Puzzles](#8-tactical-puzzle-evaluation-and-board-visualization) · [Stockfish](#9-stockfish-position-evaluation) · [Tournament](#10-competitive-tournament-and-search-baselines) · [Figures](#11-recreate-figures-and-inspect-results-without-checkpoints)

## 1. Results at a glance

The completed offline evaluation contains 13,020 games (no truncations), 60,000 Stockfish model-position assessments, and 45,900 development-puzzle assessments. Both training branches reached 600,128 cumulative PPO games; this includes their shared 11,840-game history.

| Checkpoint | Maia 1100 | Maia 1500 | Maia 1900 | Stockfish confirmation loss (cp) | Dev puzzle first-move accuracy |
|---|---:|---:|---:|---:|---:|
| Supervised V0 | 69.53% | 55.37% | 40.28% | 76.27 | 48.67% |
| Early PPO 17K | 66.80% | 57.23% | 46.92% | 74.42 | 57.00% |
| PPO 100K | 76.95% | 61.62% | 49.12% | 72.31 | 52.67% |
| Latest 600K | 76.56% | 60.45% | 51.51% | 72.04 | 48.33% |
| Historical pool 600K | 73.63% | 59.67% | 49.46% | 74.58 | 50.67% |

Scores include draws as half points. Maia labels are **not** human Elo estimates. Stockfish loss is capped at 1,000 centipawns; lower is better. The final 600K policy improved 11.23 percentage points over V0 against Maia 1900. The prespecified 600K-minus-100K comparison was inconclusive (+2.39 pp; 95% paired CI [−1.17, +6.01]). The independent Stockfish confirmation narrowly met its prespecified criterion (−4.23 cp; 95% CI [−8.36, −0.06]); alternative bootstrap summaries are marginal, so the estimated improvement is small. Historical opponent sampling showed no reliable advantage. Depth-1 value lookahead reduced the 600K model's matched Maia score by 18.36 pp; this is evidence about this specific search procedure, not about all search algorithms.

![Final Maia competitive scores](results/figures/png/01_maia_profile.png)

The early tactical peak is exploratory: 153 checkpoints were screened on the same 300 puzzles. Full-line accuracy in this benchmark is teacher-forced: all required solver moves must match the reference line when each is evaluated at its correct reference position. It is not an unrestricted puzzle-solving search. The 300 confirmation puzzles are frozen but were not evaluated in the supplied results.

## 2. Repository map

```text
chess_rl/
  network.py, encoding.py, environment.py, checkpoints.py   # core model and rules
  inference.py, lichess_bot.py                             # one-pass inference and deployment
  __main__.py                                               # unified CLI
  data/         lichess.py, shards.py, openings.py          # PGN parsing, sampling, data formats
  training/     supervised.py, ppo.py, objective.py         # V0, PPO, GAE and losses
                warmup.py, scale.py, latest.py, historical.py  # published stage schedules
                rollouts.py, benchmark.py                   # batched games and throughput
  evaluation/   maia.py, maia_confirmation.py                 # fixed neural opponents
                positions.py, stockfish.py, stockfish_confirmation.py # move-quality protocols
                puzzles.py, puzzle_sweep.py                  # tactical tests
                tournament.py, search.py, statistics.py      # final comparisons and intervals
                plots.py, tournament_plots.py                # benchmark reports
configs/        executable JSON presets for the published training budgets
scripts/        figure reproduction, training plots and puzzle gallery
tests/          unit and integration-style tests
results/        read-only published results and figures
data/processed/ frozen evaluation-only manifests
```

`run.cmd` and `python -m chess_rl` are the supported entry points. Training data, weights, binaries and writable experiment artifacts stay in ignored local folders (`data/lichess/`, `checkpoints/`, `outputs/`, `raw/`, `engines/`, `benchmarks/`).

The refactor consolidates identical-purpose utilities while keeping the distinct warm-up, serial scale and batched continuation stages. Merging those schedules into an unverified generic trainer could change RNG consumption, opponent selection, optimizer state, and milestone identities. The two earlier and final statistical protocols intentionally retain different bootstrap functions in one module; their original precision and sample conventions are preserved.

The separate **Original Source Archive** contains the pre-refactor source and every original test, including retired supervised pilot trainers, standalone GPU match scripts, temperature/policy diagnostics, milestone and championship evaluations. Preserve it in a separate Git tag or research-history branch before replacing `main`; do not put that ZIP, trained models or training data in the submission. The original local repository remains the reference for exact resumption of old experiments. The code in this organized package is a new layout, not the exact source hash of the original locked tournament. Published results remain unchanged in `results/`.

## 3. Setup and quick start

The recorded final run used Windows, Python 3.11.9, PyTorch 2.11.0+cu130, chess 1.11.2, and an NVIDIA RTX 3090 (24 GB VRAM). Python 3.11 is recommended. Full V0 requires CUDA; other experiments have CPU paths but are computationally expensive. Install Git and Python. See [PyTorch installation](https://pytorch.org/get-started/locally/) to choose a CUDA-compatible build for your hardware before installing the other requirements. Do not assume a default pip installation provides CUDA.

Windows CMD, from the repository root:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
REM Install the appropriate CUDA-enabled torch build first for GPU training.
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
run.cmd tests
run.cmd model
run.cmd --help
```

`tests` uses pytest so both unittest classes and pytest-style functions are discovered. `model` performs a small model shape/legality check without pretrained weights. `run.cmd COMMAND ...` invokes `python -m chess_rl COMMAND ...` with the local virtual environment. On Linux/macOS, create/activate a Python 3.11 virtual environment, install the requirements and use `python -m chess_rl COMMAND ...`; training requires CUDA and the supplied Lc0/Stockfish setup is Windows-oriented. Full cross-platform integration has not been validated.

Use `run.cmd train STAGE --help` or `run.cmd evaluate BENCHMARK --help` to inspect arguments. The corresponding Python modules are listed in the repository map. Commands do not install/download weights unless explicitly indicated. The original scripts may still print older launcher names; the commands in this README supersede them.

## 4. Data and original artifacts

The public Lichess [database](https://database.lichess.org/) supplies the data. Download September 2026 standard rated games for supervised training and PPO starting positions. The trainers expect compressed PGN directly (no extraction):

```text
data/lichess/lichess_db_standard_rated_2026-09.pgn.zst
```

October 2026 evaluations can stream the official archive or use a local `data/lichess/lichess_db_standard_rated_2026-10.pgn.zst`. Downloaded puzzle data uses `data/lichess/lichess_db_puzzle.csv.zst`. These archives, compact `.npz` shards, and PPO training-start data are NOT committed. The 20M supervised run processed 18,000,205 training positions and 1,999,795 validation positions; metadata is in `results/training/v0_20000000_data_stats.json`. Filters and game-level partitioning are implemented in `chess_rl/data/lichess.py`; the main selection is rated blitz/rapid standard games with both human players rated 1800–2200, valid results and eligible termination. Whole games are partitioned by SHA-256 of their game identity (approximately 10% validation). `chess_rl/training/supervised.py` streams the PGN into compact shards and uses human move labels plus the game outcome, not PGN engine annotations.

For exact original evaluations/resumption, request the original checkpoints and the **unaltered** `data/processed/ppo_scale_human_openings.json` separately. This latter file contains 8,192 training starts plus 256 validation starts and is deliberately excluded from Git. The local research-assets archive (not part of GitHub submission) contains this file and original records in `raw/`; extract it locally and do not commit it. The seven included evaluation manifests contain only frozen evaluation positions, not training samples. They preserve exact bytes for experimental hash checks. If course staff require all dataset artifacts out of Git, distribute these evaluation manifests separately at the same paths instead.

| Original checkpoint | Expected path |
|---|---|
| V0 | `checkpoints/v0_supervised.pt` |
| V10–V100, every 10 iterations | `checkpoints/ppo_v0010.pt` … `checkpoints/ppo_v0100.pt` |
| Early 17K | `checkpoints/ppo_scale_latest/s0010.pt` |
| S49 (36,928 games) | `checkpoints/ppo_scale_latest/s0049.pt` |
| PPO 100K | `checkpoints/ppo_batch_continue/s0124.pt` |
| Latest 600K | `checkpoints/ppo_batch_continue/s1100.pt` |
| Historical 600K | `checkpoints/ppo_historical_v100/s1149.pt` |

Original checkpoint SHA-256 values are recorded in `results/tournaments/manifest.json` and source code. Full puzzle sweep requires all 153 original archived checkpoints (not just these five); continuing historical training needs the entire relevant archive and matching optimizer state, not only `latest.pt`. Do not move or rename checkpoint files when resuming. For exact historical resumption, use the original source and environment, not this refactor. Downloaded engine weights and executable paths are described below. There is no public checkpoint download link in this repository.

## 5. Model and training methodology

The representation is 61 × 8 × 8, with board history and rule metadata. The 10-block, 128-channel residual CNN has 3,167,578 trainable parameters; its policy produces 4,672 logits (64 source squares × 73 move types) and its value head produces a scalar in [−1, 1]. `python-chess` supplies legal moves and terminal rules. The inference path evaluates a position once and takes the legal argmax. PPO samples from the masked categorical policy. GAE is computed over consecutive decisions of the learner (opponent moves intervene); only its decisions contribute gradients. Terminal rewards are +1/0/−1; truncated games bootstrap rather than being automatically called draws.

| Setting | Supervised V0 | PPO main branches |
|---|---|---|
| Architecture | 10 residual blocks, 128 channels | same |
| Data | 20M human positions, 12 sampled per game (maximum) | frozen human opening starts, self-play |
| Epochs / batch | 3 / 128 | 2 optimization epochs / 64 minibatch |
| Optimizer | AdamW, cosine schedule | AdamW |
| Learning rate | 3e-4, minimum 3e-5 | 1e-5 |
| Loss | policy cross-entropy + 0.25 × value MSE | clipped policy and value loss, entropy regularizer |
| PPO constants | — | gamma=1, lambda=0.95, clip=0.1, value weight=0.5, entropy weight=0.01, grad norm=0.5 |
| Seeds | 7 | initial/long: 7; scale: 641528; continuation: 6412028 |
| Rollouts | — | 512 games/step, 240-ply cap, batched 32 games in final continuations |

The historical branch samples 25% current frozen learner, 50% recent archived models, and 25% older archives. Its seed schedule matches 641528 for the first 49 steps and 6412028 thereafter. `chess_rl/training/scale.py` used serial rollout collection through S49; `chess_rl/training/latest.py` then continued latest-only in batches. The historical branch was batched from V100. This implementation difference and one trajectory per branch limit causal claims about opponent diversity.

## 6. Train from scratch (independent reproduction)

Use a separate fresh checkout, not the original local experiment directory. Acquire the September training archive and create `data/processed/` if absent. Do not copy historical result logs into `outputs/`. Commands are sequential; they are substantial GPU jobs, not a short demo.

```bat
run.cmd train supervised
run.cmd train initial --iterations 10 --games 32 --seed 7
run.cmd train warmup --target 100 --games 128 --seed 7
run.cmd train scale --mode prepare
run.cmd train scale --mode latest --iterations 49 --skip-auto-eval
run.cmd train latest train --independent-run --steps 1100
run.cmd train historical train --steps 1149
```

V10 corresponds to 320 games, V100 to 11,840, S49 to 36,928. Latest continuation step 124 reaches 100,416 and step 1100 reaches 600,128. Historical step 173 reaches 100,416 and step 1149 reaches 600,128. Run `run.cmd train latest --help` or `run.cmd train historical --help` for other archived milestones. Use the same configuration to resume. To run the original schedule with the original artifacts in a separate workspace, use `run.cmd train latest train --steps 1100` with the exact original S49 and frozen starts, instead of the independent-run entry point. Default S49 validation pins a specific SHA; `train latest train --independent-run` intentionally derives a new hash from a freshly trained parent and retains configuration consistency checks on resume. Newly trained checkpoints will not be bit-identical. The independent entry points are provided for portability and have not been full-run validated.

For convenient exact presets, run `run.cmd preset configs/supervised.json`, `run.cmd preset configs/ppo_latest.json`, or `run.cmd preset configs/ppo_historical.json` at the corresponding stage. Use `--dry-run` to inspect the command before launching. Presets dispatch the existing arguments, not a new training algorithm. `run.cmd train supervised --positions 100000` is a smaller V0 experiment, not the original 100K pilot; use an isolated workspace because the permanent V0 checkpoint filename is shared. Earlier pilot/entropy-matching/championship/milestone programs are preserved in the Original Source Archive and original repo, not the main package.

## 7. Inference (no engine needed)

```bat
run.cmd infer --checkpoint checkpoints/ppo_batch_continue/s1100.pt --moves e2e4 e7e5 g1f3
```

The command prints the board and selected SAN/UCI move. `--fen "..."` accepts a starting FEN; `--moves` replays legal UCI history from that start. Full history is preferable to an isolated FEN when repetition/history planes matter. Puzzle FENs provide only partial history, another evaluation limitation. Use `--device cpu` if needed. The untrained shape demo (`run.cmd model`) requires no weights, but meaningful inference requires a checkpoint supplied separately.

## 8. Tactical puzzle evaluation and board visualization

The frozen manifest has 300 development and 300 confirmation puzzles, rating-balanced across three bands; seed 6412026. Each entry includes a FEN, first opponent setup move, reference UCI solution, rating, themes, and source ID. The opponent setup move must be applied before the solver's turn. The gallery is independent of checkpoints:

```bat
run.cmd puzzle-view --partition dev --limit 20 --output outputs/puzzles.html
```

Open `outputs/puzzles.html` in a browser. Solutions are hidden by default. Do not use confirmation positions to select models or tune training. To freeze a new puzzle sample in a new workspace (not required with the original manifest):

```bat
run.cmd evaluate puzzles download
run.cmd evaluate puzzles prepare --dev 300 --confirm 300 --max-rows 500000
```

Run a small read-only evaluation, then the full selected-checkpoint comparison. The Windows `set` below collects the five model paths and is reused in Section 9; for another shell pass the five `--checkpoint label=path` arguments directly.

```bat
set "MODELS=--checkpoint v0=checkpoints/v0_supervised.pt --checkpoint early17k=checkpoints/ppo_scale_latest/s0010.pt --checkpoint ppo100k=checkpoints/ppo_batch_continue/s0124.pt --checkpoint latest600k=checkpoints/ppo_batch_continue/s1100.pt --checkpoint pool600k=checkpoints/ppo_historical_v100/s1149.pt"
run.cmd evaluate puzzles eval --partition dev --limit 9 --output outputs/puzzle_smoke_new.csv %MODELS%
run.cmd evaluate puzzles eval --partition dev --output outputs/puzzle_dev_new.csv %MODELS%
run.cmd plot puzzle --csv outputs/puzzle_dev_new.csv --outdir outputs/puzzle_charts
```

Full original checkpoint sweep (requires all saved models):

```bat
run.cmd evaluate puzzle-sweep list
run.cmd evaluate puzzle-sweep eval --partition dev
run.cmd evaluate puzzle-sweep report --partition dev --plots
```

Optional independent tactical confirmation on the five selected checkpoints (not yet run in the original results):

```bat
run.cmd evaluate puzzles eval --partition confirm --output outputs/puzzle_confirm_selected.csv %MODELS%
```

The published sweep has 45,900 rows and 153 model summaries. The raw per-step CSV includes actual solver FENs, predicted/reference moves, entropy and probabilities. The gallery and plotting scripts are read-only; no puzzle labels feed PPO training.

## 9. Stockfish position evaluation

Install Stockfish separately at `engines/stockfish.exe`. Use the exact recorded binary for the original confirmation: SHA-256 `45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0`. On a new platform/engine version, treat results as an independent evaluation, not the original locked test.

The original small position benchmark (300 dev + 300 confirm source games) provided the exclusion history. V2 uses 3,000 development source games, each providing one natural position and one two-ply modified position. The later confirmation uses 3,000 disjoint source games with the same quotas. Phase is based on ply ranges; synthetic modifications do not necessarily increase difficulty. Reference move and candidate move are evaluated at equal node budgets, one thread, cleared hash. The primary metric is mean capped centipawn loss; the reference engine is not ground truth. Source-game clusters preserve both conditions for inference. Seeds: original 6412026, V2 6412027, confirmation 6412029; V3 primary cluster bootstrap seed 6412030, 5,000 draws. The original manifests are already supplied; do not regenerate them for an exact reproduction.

```bat
REM Set MODELS as shown in Section 8.
run.cmd evaluate stockfish eval --limit 5 --nodes 2000 --stockfish engines/stockfish.exe --output outputs/stockfish_smoke_new.csv %MODELS%
run.cmd evaluate stockfish eval --nodes 100000 --stockfish engines/stockfish.exe --output outputs/stockfish_v2_3000games.csv %MODELS%
run.cmd evaluate stockfish-confirm preflight
run.cmd evaluate stockfish-confirm eval
run.cmd evaluate stockfish-confirm report
```

The V3 evaluator checks the exact original checkpoints, engine, development manifest and confirmation protocol; it does not accept newly trained weights as an original confirmation. For a fresh independent model comparison, use `run.cmd evaluate stockfish eval` with the new checkpoint paths on the fixed development positions and prespecify a new confirmation protocol before evaluating a fresh held-out set. For historical preparation only in a separate workspace: `run.cmd evaluate positions prepare --stream-october --dev 300 --confirm 300`, then `run.cmd evaluate stockfish prepare --stream-october --dev 3000`, then `run.cmd evaluate stockfish-confirm prepare --stream-october`. These commands require official October data and preserve exclusion identities. The confirmation report's only primary hypothesis is latest600k minus V0 in mean capped loss. Other contrasts are exploratory.

## 10. Competitive tournament and search baselines

**Important:** the refactored evaluator writes `outputs/final_tournament_refactored/` (or `outputs/final_tournament_independent_refactored/` for `--independent-run`). It hashes all active source modules; the historical records and original source lock are preserved in `results/` and the separate local archives. Never copy the old locked `manifest.json` or `games.jsonl` into the new output directory. For exact historical resumption, use the original code and original Git/environment identity. A rerun of the same numerical protocol is not a bit-identical resumption.


Download Maia neural weights (`run.cmd evaluate maia-download`, for 1100/1500/1900). Install a compatible Lc0 v0.32+ Windows executable and DLLs at `benchmarks/lc0/lc0.exe` or set `LC0_PATH` to the executable. The benchmark selects `lc0-policyhead.exe` and verifies `policyhead` mode, using `go nodes 1` without MCTS. Set `MAIA_LC0_BACKEND` only if needed for the environment, and keep it constant for resumed runs. Stockfish ladder requires `engines/stockfish.exe` and the appropriate UCI options. The external weights and executables are not part of the repository.

For the original five frozen checkpoints, restore the original PPO training-start manifest (Section 4); `prepare` validates earlier exclusion manifests and all opening identities. Do not copy original archived `manifest.json`, locks or games into a new `outputs/` directory. The saved tournament config includes source hashes, Python/PyTorch, platform, backend, GPU and Git HEAD: a new checkout or different environment will correctly refuse to append to the old run. A fresh output directory creates a new run manifest without overwriting the published results. Original exact resumption requires matching all those settings.

```bat
run.cmd evaluate tournament prepare
run.cmd evaluate tournament preflight
run.cmd evaluate tournament smoke
run.cmd evaluate tournament maia1900
run.cmd evaluate tournament headtohead
run.cmd evaluate tournament maia1500
run.cmd evaluate tournament maia1100
run.cmd evaluate search stockfish-ladder
run.cmd evaluate search value-lookahead
run.cmd evaluate search report
run.cmd evaluate tournament report
```

For newly trained checkpoints use the explicitly independent tournament entry point instead: `run.cmd evaluate tournament --independent-run prepare`, followed by `preflight`, `smoke`, `maia1900`, `headtohead`, `maia1500`, `maia1100`, `stockfish-ladder`, `value-lookahead`, `baseline-report`, `report`, each with the same `run.cmd evaluate tournament --independent-run` prefix. This generates separate outputs and a separate opening manifest against the earlier exclusion history; it pins newly trained weights rather than passing them off as the original. The original numerical algorithms are retained with reorganized imports; the refactored source receives new hashes. The new route has not been engine-tested in this cleanup environment. Its new opening set is not claimed to be disjoint from the previous final tournament; it is a separate rerun of the protocol, not a new prespecified confirmation of the published findings.

| Stage | Games | Design |
|---|---:|---|
| Maia 1900 | 5,120 | 512 paired openings × 2 colors × 5 models |
| Head-to-head | 2,048 | 256 paired openings × 2 colors × 4 matchups |
| Maia 1500 | 2,560 | 256 paired openings × 2 colors × 5 models |
| Maia 1100 | 1,280 | 128 paired openings × 2 colors × 5 models |
| Stockfish ladder | 1,500 | 50 pairs × 2 colors × 3 models × 5 UCI_Elo settings, 100ms/move |
| Depth-1 value lookahead | 512 | 128 pairs × 2 colors × 2 models, matched Maia 1900 greedy subset |
| **Total** | **13,020** | excludes 12 smoke games |

The opening selection seed is 64120261124; primary bootstrap seed 64120261125, 20,000 resamples of opening clusters. The primary test is the difference in paired Maia 1900 score of latest600k and PPO 100K. Unfinished games do not count as draws. Logs record exact UCI continuations and metadata, and can resume under the matching configuration. The first stage uses 400 additional plies as a cap. Source-game IDs were excluded where available; older opening manifests lack IDs, and the final starts all came from October 1. See `results/tournaments/manifest.json`, `locks/`, `model_cards/`, `primary_predeclared_test.json`, and each summary for the actual configuration. The Stockfish ladder levels are configured engine difficulty, not calibrated human ratings. The depth-1 baseline evaluates successor values with terminal outcomes and correct side-to-move perspective; it is not used by the deployed policy.

## 11. Recreate figures and inspect results without checkpoints

The published results are separated from `outputs/` to prevent accidental mixing with a rerun. `results/figures/` contains the full statistical figure pack and training diagnostic plots. The original raw records are supplied in the companion local research-assets archive, extracted to `raw/`. Its training-start data must not be published. No models or engines are needed to regenerate the figures.

```bat
run.cmd figures --input raw --output outputs/figures
run.cmd training-plots --input results/training --output outputs/training_figures
```

The first command reads all 13,020 raw games, both 30,000-row Stockfish tables and the 45,900-row puzzle table; it produces PNG/SVG, a combined PDF, plotted-data CSVs and `figure_index.md`. It preserves the primary intervals and uses 10,000 bootstrap draws with seed 64120261130 for newly calculated exploratory intervals. The second generates supervised accuracy/loss and PPO training diagnostics, including policy/value loss, entropy, KL, clipping, explained variance, self-play score, truncation and throughput estimates. A 25-step trailing mean is explicitly identified. Self-play score against changing opponents is not independent strength. The early scale CSV counts only games after V100, so 11,840 is added for the cumulative x-axis.

Use `results/puzzles/puzzle_sweep_dev_checkpoint_metrics.csv` for the full checkpoint curve, `results/stockfish/stockfish_v2_confirmation_3000games_confirmation_report.json` for the prespecified move-loss test, `results/tournaments/final_stats.csv` and `search_baselines_summary.json` for competitive comparisons, and `results/training/` for the original training logs. `results/historical/` holds compact earlier experimental summaries. The raw archive includes full PGN replay and individual predictions. To run old historical plot commands, use the respective original modules with explicit raw CSV input; the main figure generator does not require the original locked tournament environment.

## 12. Optional online play

Use a dedicated Lichess BOT account; never upgrade a normal personal account. Create a valid API token with `bot:play`. Set it in the current terminal, never in source or Git. The default is casual standard 3+2 and one game at a time.

```bat
run.cmd lichess selftest
set "LICHESS_BOT_TOKEN=YOUR_TOKEN"
run.cmd lichess check
run.cmd lichess play
```

Set `LICHESS_ALLOW_RATED=1` only if desired. Optionally set `LICHESS_ALLOWED_CHALLENGER` to restrict incoming challenges. `run.cmd lichess play --s49` selects the earlier model for historical demonstrations; `lichess` selects the final 600K. The local final checkpoint passed its original self-test, but the supplied run did not authenticate because the token was absent. The shared bot implementation does not train or modify weights; controlled live-opponent training is not established by this project.

## 13. Scientific limitations and reproducibility checklist

- The original runs used a single training trajectory per branch, with different early rollout implementations. Paired evaluation CIs measure evaluation variability, not training-seed uncertainty.
- The tactical development peak was selected after examining many checkpoints. Independent confirmation and multiple-seed ablations remain future work.
- Stockfish scores, agreement, and confidence measure different properties. A narrowly negative CI is marginal evidence, not a proof of a general causal mechanism. Temperature scaling cannot change greedy argmax rankings. Policy probabilities are not inherently calibrated probabilities of agreement with Stockfish.
- Held-out source games and modified positions support generalization within tested conditions, not proof that no board position was memorized.
- `chess_rl/training/supervised.py` and the original training/evaluation modules are retained. Fresh reproduction may differ across hardware, libraries and training randomness. Record configuration and versions; never disable original hash checks or mix results. The grouped CLI, module merges and independent-run routes are cleanup additions, not newly validated training runs.
- Before Gradescope submission, run `run.cmd tests` from a clean clone, `run.cmd model`, and (with separately provided weights) a local inference and evaluation smoke test. Check that only intended source, compact metrics and evaluation manifests are tracked. Never commit `.pt`, raw training archives, shards, training-start manifests, engine binaries or credentials. Submission instructions: [EE 641 Gradescope guide](https://ee641.usc-ece.com/project/submit-gradescope.html).

### Refactor validation

- Static Python parsing and internal import-path/symbol checks succeeded.
- The dependency-light suite (`python -m chess_rl tests tests/test_cli.py tests/test_objective_core.py tests/test_final_tournament.py`) passed 13 tests, covering CLI routing, presets, PPO math/gradients and paired tournament inference.
- Recomputed the complete primary test and all 19 Maia/direct-match summaries from the 13,020 original game rows; results match the published JSON exactly, including each match's specified bootstrap seed. All 220 published result files and seven evaluation manifests are unchanged byte-for-byte.
- Compared all function bodies in merged PPO objectives, detailed update metrics, batched rollouts, final tournament statistics and the extracted game-third sampling helpers against the pre-refactor source; they match structurally.
- The full test suite still requires local verification: python-chess and zstandard were not installed in the refactor environment, and package installation was unavailable. No network inference, GPU training, engine match, or Lichess connection was rerun as part of this refactor.

The original project implementation and results were developed with AI assistance as documented in the status report; experimental numbers are from our own runs. Cleanup additions organize and document that work, and do not constitute a new model or claim of stronger experimental performance.
