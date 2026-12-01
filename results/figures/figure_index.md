# EE 641 statistical figure pack

37 figures, each as a 300-dpi PNG and vector SVG, plus a combined PDF and plotted-data CSV files.

## Statistical conventions and data coverage
- 13,020 raw tournament games; all Maia stages include complete opening pairs.
- Two Stockfish CSVs: 30,000 assessments each, 6,000 positions/model from 3,000 source games/dataset; development/confirmation source IDs disjoint.
- Puzzle sweep: 45,900 assessments from 153 checkpoints on the same 300 development puzzles. The selected early peak is exploratory.
- Existing published experiment intervals preserved. Newly computed intervals use 10,000 percentile bootstrap resamples with fixed seed 64120261130 at opening, source-game or puzzle level as appropriate. Exploratory intervals unadjusted for multiplicity. Evaluation intervals do not quantify variation across training seeds.
- Only the two prespecified primary tests are confirmatory. Stockfish is a reference, not ground truth; Maia labels and UCI_Elo settings are not calibrated human ratings.
- Training diagnostics are produced separately by training_plots.py. Puzzle entropy is evaluation entropy. No live-game graph.

## Figure index
### 01_maia_profile — Competitive strength across Maia opponents
Score = (wins + 0.5 × draws) / games. Maia labels are not human ratings. All three Maia stages have raw records.
Source: Maia 1100/1500/1900 summaries

### 02_maia_scores_ci — Maia scores with opening-paired uncertainty
95% opening-cluster bootstrap intervals: 256 pairs (1500), 512 pairs (1900). 
Source: Maia 1500/1900 summaries

### 03_maia_primary — Maia 1900: paired checkpoint differences
512 opening clusters. Primary 600K−100K comparison inconclusive; other intervals exploratory and unadjusted.
Source: maia1900_summary.json; primary_predeclared_test.json

### 04_maia_wdl — Maia 1900: win, draw and loss composition
1,024 games per model; all 512 two-color opening pairs complete.
Source: maia1900_summary.json

### 05_maia_color — Maia 1900: performance by side
512 games per side per model. Descriptive; does not establish a color-specific learning mechanism.
Source: maia1900_summary.json

### 06_headtohead — Latest 600K: direct checkpoint matches
512 games per opponent. 95% intervals are exploratory and unadjusted.
Source: headtohead_summary.json

### 07_stockfish_ladder — Limited-strength Stockfish ladder
100 games per model/difficulty, 100 ms per engine move. 95% opening-bootstrap intervals; not a calibrated human rating.
Source: search_baselines_summary.json

### 08_search_matched — Depth-1 value lookahead versus greedy policy
Matched 128 opening pairs per method and model against Maia 1900. Greedy intervals recomputed from raw games.
Source: games.jsonl; search_baselines_summary.json

### 09_search_effect — Depth-1 lookahead reduces match score
95% paired opening bootstrap intervals. This is a test of a specific value rule, not search in general.
Source: search_baselines_summary.json

### 10_search_compute — Neural evaluation cost of lookahead
Successor positions may be evaluated in batches. These counts do not imply an equivalent wall-time ratio.
Source: search_baselines_summary.json; greedy protocol

### 11_game_length — Maia 1900: game length distributions
Box = interquartile range; whiskers = 1.5 IQR, outliers hidden. 1,024 games/model.
Source: games.jsonl

### 12_termination — Maia 1900: game termination reasons
Descriptive outcome distribution. No truncated games in this evaluation.
Source: games.jsonl

### 13_stockfish_loss — Stockfish mean capped move loss
6,000 positions/model/dataset; loss capped at 1,000 cp. Counts and means are descriptive.
Source: V2 and V3 Stockfish CSVs

### 14_severe_errors_500 — Severe move errors across datasets
6,000 positions/model/dataset; loss capped at 1,000 cp. Counts and means are descriptive.
Source: V2 and V3 Stockfish CSVs

### 15_severe_errors_200 — Costly move errors across datasets
6,000 positions/model/dataset; loss capped at 1,000 cp. Counts and means are descriptive.
Source: V2 and V3 Stockfish CSVs

### 16_stockfish_paired — Stockfish paired loss differences versus V0
3,000 source-game clusters per dataset. Only Latest 600K−V0 confirmation is prespecified; others exploratory.
Source: V2 summary; V3 confirmation report

### 17_stockfish_primary — Small loss reduction replicates; interval is borderline
Alternate interval uses the same confirmation data, not a third dataset. Prespecified interval narrowly excludes zero.
Source: V2 summary; V3 confirmation report and summary

### 18_loss_tail — Confirmation: distribution of costly mistakes
Empirical exceedance rates on 6,000 positions per model.
Source: V3 confirmation CSV

### 19_stockfish_agreement — Best-move and top-three agreement remain nearly flat
Stockfish is a fixed-budget reference, not a perfect oracle. Agreement is not equivalent to game strength.
Source: V2 and V3 Stockfish CSVs

### 20_generalization — Natural and modified positions
3,000 paired source games. Exploratory. Modified positions are not necessarily harder or truly novel.
Source: V3 confirmation report; CSV for paired interaction

### 21_phase_effects — Move-quality change by game phase
1,000 source games per phase per dataset. Exploratory 95% paired cluster intervals; phase defined by ply ranges.
Source: V2 and V3 Stockfish CSVs

### 22_confidence — Policy confidence rises without matching agreement gains
Selected-move probability is an action probability, not a calibrated chance of chess correctness.
Source: V3 confirmation CSV

### 23_reliability — Reference agreement by probability bin
Descriptive bins with at least 30 observations. Not a calibration curve for true chess correctness.
Source: V3 confirmation CSV

### 24_high_confidence — High-probability choices become more common
Subsets differ between models; not a controlled calibration test.
Source: V3 confirmation CSV

### 25_move_changes — What happens when PPO selects a different move?
Better/worse defined by capped reference loss versus V0, conditional on a changed move. Equal includes cap ties.
Source: V3 confirmation CSV

### 26_puzzle_first — Tactical learning: first-move accuracy
153 archived checkpoints × 300 shared development puzzles. Branch segments drawn separately; peak selection is exploratory.
Source: puzzle_sweep_dev_checkpoint_metrics.csv

### 27_puzzle_full — Tactical learning: complete solution
153 archived checkpoints × 300 shared development puzzles. Branch segments drawn separately; peak selection is exploratory.
Source: puzzle_sweep_dev_checkpoint_metrics.csv

### 28_puzzle_entropy — Tactical learning: policy entropy
153 archived checkpoints × 300 shared development puzzles. Branch segments drawn separately; peak selection is exploratory.
Source: puzzle_sweep_dev_checkpoint_metrics.csv

### 29_puzzle_difficulty — Tactical accuracy by puzzle rating band
100 development puzzles per band. Puzzle ratings are not player Elo. Selected checkpoints; exploratory.
Source: puzzle_sweep_dev_checkpoint_metrics.csv

### 30_puzzle_selected — Selected checkpoint puzzle accuracy
300 development puzzles/model; 95% puzzle bootstrap intervals. No adjustment for selecting the early peak.
Source: puzzle_sweep_dev.csv

### 31_puzzle_paired — Paired tactical accuracy changes versus V0
Same 300 dev puzzles. Exploratory unadjusted paired intervals; the early peak was selected on these puzzles.
Source: puzzle_sweep_dev.csv

### 32_cross_metric — Tactical and competitive performance diverge
Five selected checkpoints; descriptive, not a correlation test or a composite ranking.
Source: Puzzle development metrics; Maia 1900 summary

### 33_training_budget — Competitive gains slow with added training budget
Selected latest-only checkpoints; no interpolated or unsampled training milestones. 
Source: Maia summaries; puzzle checkpoint metadata

### 34_pool_game_comparison — Historical pool versus latest-only at 600K
Positive favors pool. Paired opening intervals; exploratory. All Maia stages included.
Source: games.jsonl; headtohead_summary.json

### 35_pool_loss_comparison — Historical pool versus latest-only: move quality
Negative favors pool; 3,000 paired source games per dataset, exploratory unadjusted intervals.
Source: V2 summary; V3 confirmation report

### 36_maia1500_differences — Maia 1500: paired checkpoint differences
256 paired opening clusters; exploratory, unadjusted 95% intervals.
Source: games.jsonl

### 37_puzzle_themes — Tactical themes: where accuracy changes
Selected common tactical themes with at least 20 puzzles; themes overlap, so comparisons are exploratory.
Source: puzzle_sweep_dev.csv

## Reproduce
Use the original raw/ directory from the companion archive. Run `python -m scripts.generate_figures --input raw --output outputs/figures` with numpy, pandas and matplotlib installed. No checkpoints or engines needed.