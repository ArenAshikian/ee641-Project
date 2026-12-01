"""Plot training diagnostics from the published iteration/epoch CSV files."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('results/training'))
    p.add_argument('--output', type=Path, default=Path('outputs/training_figures'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    v0 = pd.read_csv(args.input / 'v0_supervised_metrics.csv')
    serial = pd.read_csv(args.input / 'ppo_scale_latest_metrics.csv')
    serial['cumulative_games'] += 11840  # original V100 history omitted by this CSV
    latest = pd.concat([serial, pd.read_csv(args.input / 'ppo_batch_continue_metrics.csv')], ignore_index=True)
    pool = pd.read_csv(args.input / 'ppo_historical_v100_metrics.csv')
    for data in (latest, pool):
        data['game_score'] = (data.wins + .5 * data.draws) / (data.games - data.truncated)
        data['plies_per_second'] = data.mean_plies * data.games / data.elapsed_seconds
        data['truncation_rate'] = data.truncated / data.games
    def finish(fig, ax, slug, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
        fig.savefig(args.output / (slug + '.png'), dpi=200)
        plt.close(fig)
    for slug, cols, ylabel in [('supervised_accuracy', ('train_accuracy', 'val_accuracy'), 'Accuracy (%)'), ('supervised_loss', ('train_loss', 'val_loss'), 'Objective loss')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for col in cols:
            ax.plot(v0.epoch, v0[col] * (100 if 'accuracy' in slug else 1), 'o-', label=col.replace('_', ' '))
        ax.set_xticks(v0.epoch)
        finish(fig, ax, slug, slug.replace('_',' ').title(), 'Epoch', ylabel)
    metrics = [('policy_loss','PPO policy loss'), ('value_loss','PPO value loss'), ('entropy','Training policy entropy (nats)'), ('approx_kl_positive','Positive approximate KL'), ('clip_fraction','Clipped policy fraction'), ('rollout_value_explained_variance','Rollout value explained variance'), ('rollout_value_mse','Rollout value MSE'), ('game_score','Score vs changing training opponents'), ('truncation_rate','Training truncation fraction'), ('plies_per_second','Estimated rollout/training plies per elapsed second')]
    for col, label in metrics:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        for data, name in [(latest, 'Latest only'), (pool, 'Historical pool')]:
            x=data.cumulative_games; y=data[col]
            ax.plot(x,y,alpha=.15)
            ax.plot(x,y.rolling(25,min_periods=1).mean(),label=name+' (25-step trailing mean)')
        finish(fig,ax,col,label,'Cumulative PPO games',label)
    print('Training figures:', args.output.resolve())


if __name__ == '__main__':
    main()
