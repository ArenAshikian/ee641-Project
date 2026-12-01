"""Report-only figures and summary table. No chess games are played here."""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER=['v0','early17k','ppo100k','latest600k','pool600k']
GAME_COUNTS=[0,16960,100416,600128,600128]


def plot_results(root):
    from chess_rl.evaluation import tournament as ft
    root=Path(root);figures=root/'figures';figures.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label in ('maia1900','maia1500','maia1100','headtohead'):
        path=root/(label+'_summary.json')
        if not path.exists():continue
        doc=ft.read_json(path)
        for item in doc['models_or_matchups']:
            rows.append({'experiment':label,'candidate':item['candidate'],
                  'opponent':item['opponent'],'completed_games':item['completed_games'],
                  'wins':item['wins'],'draws':item['draws'],'losses':item['losses'],
                  'truncated':item['truncated'],
                  'paired_score':item['paired_opening_score'],
                  'complete_pairs':item['fully_completed_pairs'],
                  'ci95':item['ci95_opening_bootstrap']})
        if label=='maia1900':
            items={x['candidate']:x for x in doc['models_or_matchups']}
            if all(name in items for name in ORDER) and all(items[name]['paired_opening_score'] is not None for name in ORDER):
                score=[items[name]['paired_opening_score'] for name in ORDER]
                low=[items[name]['ci95_opening_bootstrap'][0] if items[name]['ci95_opening_bootstrap'] else score[i]
                     for i,name in enumerate(ORDER)]
                hi=[items[name]['ci95_opening_bootstrap'][1] if items[name]['ci95_opening_bootstrap'] else score[i]
                    for i,name in enumerate(ORDER)]
                fig,ax=plt.subplots(figsize=(10,5))
                ax.errorbar(range(5),score,yerr=[[s-l for s,l in zip(score,low)],
                    [h-s for s,h in zip(score,hi)]],fmt='o',capsize=4)
                ax.set_xticks(range(5),ORDER,rotation=15)
                ax.set_ylabel('Score vs Maia 1900 (win=1, draw=0.5)')
                ax.set_title('Search-free checkpoints vs Maia 1900 (paired openings)')
                fig.tight_layout();fig.savefig(figures/'maia1900_scores.png',dpi=170);plt.close(fig)
                fig,ax=plt.subplots(figsize=(10,5))
                ax.plot(GAME_COUNTS[:4],score[:4],marker='o',label='Latest-only progression')
                ax.scatter([GAME_COUNTS[4]],[score[4]],marker='s',label='Historical pool 600K')
                ax.set_xlabel('Cumulative PPO self-play games')
                ax.set_ylabel('Paired match score vs Maia 1900')
                ax.set_title('Competitive performance by training budget')
                ax.legend();fig.tight_layout()
                fig.savefig(figures/'training_budget_scores.png',dpi=170);plt.close(fig)
            primary=doc.get('primary',{})
            if primary.get('ci95') is not None:
                fig,ax=plt.subplots(figsize=(7,3))
                diff=primary['difference'];lo,hi=primary['ci95']
                ax.errorbar([diff],[0],xerr=[[diff-lo],[hi-diff]],fmt='o',capsize=5)
                ax.axvline(0,linestyle='--')
                ax.set_yticks([]);ax.set_xlabel('Latest600K − PPO100K paired match score')
                ax.set_title('Prespecified Maia1900 comparison: '+primary['status'])
                fig.tight_layout();fig.savefig(figures/'primary_difference.png',dpi=170);plt.close(fig)
    if rows:
        path=root/'final_stats.csv'
        fields=['experiment','candidate','opponent','completed_games','wins','draws','losses',
                'truncated','paired_score','complete_pairs','ci95_low','ci95_high']
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for row in rows:
                ci=row.pop('ci95')
                row['ci95_low']=ci[0] if ci else ''
                row['ci95_high']=ci[1] if ci else ''
                writer.writerow(row)
    print('Figures and final_stats.csv generated:',root)
