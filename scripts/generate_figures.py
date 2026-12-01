from pathlib import Path
import argparse,json,zipfile,re
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('raw'));p.add_argument('--output',type=Path,default=Path('outputs/figures'));a=p.parse_args();I,O=a.input,a.output
for sub in ['png','svg','data']:(O/sub).mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':11,'axes.titlesize':15,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42})
M=['v0','early17k','ppo100k','latest600k','pool600k'];L=['V0','PPO 17K','PPO 100K','Latest 600K','Pool 600K'];lab=dict(zip(M,L));X=np.arange(5);K=['v0','scale_latest_s0010','latest_s0124','latest_s1100','pool_s1149']
T=I/'final_tournament_2026';J=lambda n:json.loads((T/n).read_text(encoding='utf-8'));g=pd.read_json(T/'games.jsonl',lines=True)
assert len(g)==13020 and not g.truncated.any() and not g.duplicated(['experiment','candidate','opponent','opening_id','candidate_color']).any()
maia={r:{v['candidate']:v for v in J(f'maia{r}_summary.json')['models_or_matchups']} for r in [1100,1500,1900]};head=J('headtohead_summary.json');search=J('search_baselines_summary.json');primary=J('primary_predeclared_test.json')
sf={k:pd.read_csv(I/f) for k,f in [('Development','stockfish_v2_3000games.csv'),('Confirmation','stockfish_v2_confirmation_3000games.csv')]};dev,conf=sf.values()
for d in sf.values():assert len(d)==30000 and d[['game_id','condition']].drop_duplicates().shape[0]==6000 and d.game_id.nunique()==3000 and not d.duplicated(['game_id','condition','model']).any()
assert not set(dev.game_id)&set(conf.game_id)
sfd=json.load(open(I/'stockfish_v2_3000games_summary.json'));sfc=json.load(open(I/'stockfish_v2_confirmation_3000games_confirmation_report.json'));alt=json.load(open(I/'stockfish_v2_confirmation_3000games_summary.json'))
pm=pd.read_csv(I/'puzzle_sweep_dev_checkpoint_metrics.csv');pu=pd.read_csv(I/'puzzle_sweep_dev.csv',usecols=['puzzle_id','model','rating_band','themes','first_correct','full_line_correct','first_normalized_entropy','first_max_probability']);assert len(pu)==45900 and len(pm)==153 and pu.puzzle_id.nunique()==300 and not pu.duplicated(['puzzle_id','model']).any()
entries=[];pdf=PdfPages(O/'EE641_Statistical_Figures.pdf',metadata={'Title':'EE 641 | Statistical figures'})
def ci(v,B=10000):
 v=np.asarray(v,float);rng=np.random.default_rng(64120261130);b=[]
 for i in range(0,B,256):b.extend(v[rng.integers(0,len(v),(min(256,B-i),len(v)))].mean(axis=1))
 return np.quantile(b,[.025,.975])
def fig():return plt.subplots(figsize=(9.6,5.8))
def save(f,ax,slug,title,note,source,data=None):
 name=f'{len(entries)+1:02d}_{slug}';ax.set_title(title,loc='left',fontweight='bold',pad=14);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True);f.text(.065,.025,note+'\nSource: '+source,fontsize=8.3,va='bottom',wrap=True);f.tight_layout(rect=(.02,.15,.99,.96),pad=1.35);f.savefig(O/'png'/f'{name}.png',dpi=300,facecolor='white');f.savefig(O/'svg'/f'{name}.svg',facecolor='white');pdf.savefig(f,facecolor='white');plt.close(f)
 if data is not None:pd.DataFrame(data).to_csv(O/'data'/f'{name}.csv',index=False)
 entries.append((name,title,note,source));print(name,flush=True)
def forest(items,slug,title,xlabel,note,src):
 f,ax=fig();y=np.arange(len(items));v=np.array([r[1:] for r in items]);ax.errorbar(v[:,0],y,xerr=np.maximum(0,np.vstack([v[:,0]-v[:,1],v[:,2]-v[:,0]])),fmt='o',capsize=4);ax.axvline(0,ls='--',alpha=.5);ax.set_yticks(y,[r[0] for r in items]);ax.invert_yaxis();ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.15);save(f,ax,slug,title,note,src,[dict(comparison=k,effect=v,ci_low=l,ci_high=h) for k,v,l,h in items])
def err(ax,x,y,t,**kw):
 y=np.array(y);t=np.array(t);ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-t[:,0],t[:,1]-y])),capsize=3,**kw)
def axis(ax,ylabel,labels=L):ax.set_xticks(np.arange(len(labels)),labels);ax.set_ylabel(ylabel)
# competitive evaluation
f,ax=fig();table=[]
for m in M:
 vals=[]
 for r in [1100,1500,1900]:
  q=maia[r][m];v=q['paired_opening_score']*100;vals.append(v);t=q['ci95_opening_bootstrap'];table.append(dict(model=m,opponent=r,score_pct=v,n=q['recorded_games'],ci_low=None if t is None else t[0]*100,ci_high=None if t is None else t[1]*100))
 ax.plot([1100,1500,1900],vals,'o-',label=lab[m])
ax.axhline(50,ls='--',alpha=.4);ax.set_xticks([1100,1500,1900]);ax.set_ylabel('Match score (%)');ax.set_xlabel('Maia network label');ax.set_ylim(30,85);ax.legend(ncol=2)
save(f,ax,'maia_profile','Competitive strength across Maia opponents','Score = (wins + 0.5 × draws) / games. Maia labels are not human ratings. All three Maia stages have raw records.','Maia 1100/1500/1900 summaries',table)
f,ax=fig()
for i,r in enumerate([1500,1900]):
 q=maia[r];err(ax,X+(i-.5)*.22,[q[m]['paired_opening_score']*100 for m in M],np.array([q[m]['ci95_opening_bootstrap'] for m in M])*100,fmt='o',label=f'Maia {r}')
axis(ax,'Match score (%)');ax.axhline(50,ls='--',alpha=.5);ax.legend();ax.set_ylim(30,72);save(f,ax,'maia_scores_ci','Maia scores with opening-paired uncertainty','95% opening-cluster bootstrap intervals: 256 pairs (1500), 512 pairs (1900). ','Maia 1500/1900 summaries',table)
items=[]
for q in J('maia1900_summary.json')['secondary_exploratory'].values():items.append((lab[q['left']]+' − '+lab[q['right']],q['difference']*100,*(np.array(q['ci95'])*100)))
items.append(('Latest 600K − PPO 100K (primary)',100*primary['difference'],*(np.array(primary['ci95'])*100)))
forest(items,'maia_primary','Maia 1900: paired checkpoint differences','Match score difference (percentage points)','512 opening clusters. Primary 600K−100K comparison inconclusive; other intervals exploratory and unadjusted.','maia1900_summary.json; primary_predeclared_test.json')
f,ax=fig();bottom=np.zeros(5);table=[]
for k in ['wins','draws','losses']:
 v=np.array([maia[1900][m][k] for m in M])*100/1024;ax.bar(X,v,bottom=bottom,label=k.title());bottom+=v;table.extend([dict(model=m,result=k,percent=y) for m,y in zip(M,v)])
axis(ax,'Share of games (%)');ax.set_ylim(0,100);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.08));save(f,ax,'maia_wdl','Maia 1900: win, draw and loss composition','1,024 games per model; all 512 two-color opening pairs complete.','maia1900_summary.json',table)
f,ax=fig();table=[]
for c in ['white','black']:
 v=[maia[1900][m]['by_candidate_color'][c]['score']*100 for m in M];ax.plot(X,v,'o-',label=c.title());table.extend([dict(model=m,side=c,score_pct=y) for m,y in zip(M,v)])
axis(ax,'Match score (%)');ax.axhline(50,ls='--',alpha=.5);ax.legend();ax.set_ylim(30,60);save(f,ax,'maia_color','Maia 1900: performance by side','512 games per side per model. Descriptive; does not establish a color-specific learning mechanism.','maia1900_summary.json',table)
forest([('vs '+lab[q['opponent']],100*(q['paired_opening_score']-.5),*(100*(np.array(q['ci95_opening_bootstrap'])-.5))) for q in head['models_or_matchups']],'headtohead','Latest 600K: direct checkpoint matches','Match score above or below parity (percentage points)','512 games per opponent. 95% intervals are exploratory and unadjusted.','headtohead_summary.json')
f,ax=fig();table=[]
for m in ['v0','ppo100k','latest600k']:
 q=sorted([r for r in search['stockfish_ladder'] if r['candidate']==m],key=lambda r:int(r['opponent'].split('_')[-1]));xx=[int(r['opponent'].split('_')[-1]) for r in q];yy=np.array([r['paired_opening_score'] for r in q])*100;tt=np.array([r['ci95_opening_bootstrap'] for r in q])*100;err(ax,xx,yy,tt,fmt='o-',label=lab[m]);table.extend([dict(model=m,uci_elo=x,score_pct=y,ci_low=l,ci_high=h) for x,y,(l,h) in zip(xx,yy,tt)])
ax.axhline(50,ls='--',alpha=.5);ax.set_xticks(xx);ax.set_ylabel('Match score (%)');ax.set_xlabel('Stockfish UCI_Elo setting');ax.legend();ax.set_ylim(0,80);save(f,ax,'stockfish_ladder','Limited-strength Stockfish ladder','100 games per model/difficulty, 100 ms per engine move. 95% opening-bootstrap intervals; not a calibrated human rating.','search_baselines_summary.json',table)
look=search['value_depth1'];f,ax=fig();table=[]
for q in look:
 m=q['candidate'].replace('_value1','');d=g[(g.experiment=='value_lookahead')&(g.candidate==q['candidate'])];b=g[(g.experiment=='maia1900')&(g.candidate==m)&g.opening_id.isin(d.opening_id)];assert len(b)==len(d)==256;v=b.groupby('opening_id').score.mean();s=d.groupby('opening_id').score.mean();assert abs(s.mean()-v.mean()-q['search_minus_no_search']['difference'])<1e-9;table.append(dict(model=m,greedy=v.mean()*100,greedy_low=ci(v)[0]*100,greedy_high=ci(v)[1]*100,depth1=s.mean()*100,depth1_low=q['ci95_opening_bootstrap'][0]*100,depth1_high=q['ci95_opening_bootstrap'][1]*100,positions=q['forward_passes_per_decision']))
for i,(k,l) in enumerate([('greedy','Greedy policy'),('depth1','Depth-1 value')]):err(ax,np.arange(2)+(i-.5)*.2,[r[k] for r in table],[[r[k+'_low'],r[k+'_high']] for r in table],fmt='o',label=l)
axis(ax,'Match score (%)',['V0','Latest 600K']);ax.axhline(50,ls='--',alpha=.5);ax.set_ylim(10,65);ax.legend();save(f,ax,'search_matched','Depth-1 value lookahead versus greedy policy','Matched 128 opening pairs per method and model against Maia 1900. Greedy intervals recomputed from raw games.','games.jsonl; search_baselines_summary.json',table)
forest([(lab[q['candidate'].replace('_value1','')],q['search_minus_no_search']['difference']*100,*(np.array(q['search_minus_no_search']['ci95_exploratory'])*100)) for q in look],'search_effect','Depth-1 lookahead reduces match score','Lookahead minus greedy (percentage points)','95% paired opening bootstrap intervals. This is a test of a specific value rule, not search in general.','search_baselines_summary.json')
f,ax=fig();ax.bar(np.arange(2)-.18,[1,1],.36,label='Greedy');ax.bar(np.arange(2)+.18,[q['forward_passes_per_decision'] for q in look],.36,label='Depth-1 value');axis(ax,'Neural positions evaluated per decision',['V0','Latest 600K']);ax.legend();save(f,ax,'search_compute','Neural evaluation cost of lookahead','Successor positions may be evaluated in batches. These counts do not imply an equivalent wall-time ratio.','search_baselines_summary.json; greedy protocol',table)
f,ax=fig();m190=g[g.experiment=='maia1900'];ax.boxplot([m190[m190.candidate==m].plies for m in M],tick_labels=L,showfliers=False);ax.set_ylabel('Additional plies after opening');save(f,ax,'game_length','Maia 1900: game length distributions','Box = interquartile range; whiskers = 1.5 IQR, outliers hidden. 1,024 games/model.','games.jsonl',m190[['candidate','opening_id','candidate_color','plies']])
f,ax=fig();t=pd.crosstab(m190.candidate,m190.termination,normalize='index').reindex(M)*100;bot=np.zeros(5)
for k in t.columns:ax.bar(X,t[k],bottom=bot,label=k.replace('_',' ').title());bot+=t[k].to_numpy()
axis(ax,'Share of games (%)');ax.set_ylim(0,100);ax.legend(ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.08));save(f,ax,'termination','Maia 1900: game termination reasons','Descriptive outcome distribution. No truncated games in this evaluation.','games.jsonl',t.reset_index())
# Stockfish
agg=[]
for ds,d in sf.items():
 for m,k in d.groupby('model'):agg.append(dict(dataset=ds,model=m,n=len(k),loss=k.cpl_capped_1000.mean(),top1=k.top1.mean(),top3=k.top3.mean(),prob=k.max_probability.mean(),entropy=k.normalized_entropy.mean(),severe200=(k.cpl_capped_1000>=200).sum(),severe500=(k.cpl_capped_1000>=500).sum()))
agg=pd.DataFrame(agg);agg.to_csv(O/'data'/'stockfish_model_metrics.csv',index=False)
for col,slug,title,ylabel in [('loss','stockfish_loss','Stockfish mean capped move loss','Mean capped centipawn loss'),('severe500','severe_errors_500','Severe move errors across datasets','Moves losing ≥500 cp'),('severe200','severe_errors_200','Costly move errors across datasets','Moves losing ≥200 cp')]:
 f,ax=fig()
 for i,ds in enumerate(sf):q=agg[agg.dataset==ds].set_index('model').loc[M];ax.bar(X+(i-.5)*.35,q[col],.35,label=ds)
 axis(ax,ylabel);ax.set_ylim(0,ax.get_ylim()[1]*1.18);ax.legend();save(f,ax,slug,title,'6,000 positions/model/dataset; loss capped at 1,000 cp. Counts and means are descriptive.','V2 and V3 Stockfish CSVs',agg)
items=[]
for m in M[1:]:
 k=f'{m}-minus-v0:cpl_capped_1000';q=sfd['paired_combined_by_source_game'][k];items.append((lab[m]+' | Dev',q['difference'],*q['ci95']));q=sfc['primary'] if m=='latest600k' else sfc['secondary_exploratory'].get(k,alt['paired_combined_by_source_game'][k]);items.append((lab[m]+' | Confirm'+(' (primary)' if m=='latest600k' else ''),q['difference'],*q['ci95']))
forest(items,'stockfish_paired','Stockfish paired loss differences versus V0','Capped loss difference (cp; lower is better)','3,000 source-game clusters per dataset. Only Latest 600K−V0 confirmation is prespecified; others exploratory.','V2 summary; V3 confirmation report')
key='latest600k-minus-v0:cpl_capped_1000';q=sfc['primary'];q2=alt['paired_combined_by_source_game'][key];q0=sfd['paired_combined_by_source_game'][key]
forest([('Development',q0['difference'],*q0['ci95']),('Confirmation (prespecified)',q['difference'],*q['ci95']),('Confirmation (alternate bootstrap)',q2['difference'],*q2['ci95'])],'stockfish_primary','Small loss reduction replicates; interval is borderline','Latest 600K − V0 (capped cp)','Alternate interval uses the same confirmation data, not a third dataset. Prespecified interval narrowly excludes zero.','V2 summary; V3 confirmation report and summary')
f,ax=fig();table=[]
for m in M:
 q=conf[conf.model==m].cpl_capped_1000;tt=np.array([25,50,100,200,300,500,750,1000]);v=np.array([(q>=t).mean()*100 for t in tt]);ax.plot(tt,v,'o-',label=lab[m]);table.extend([dict(model=m,threshold=t,percent=y) for t,y in zip(tt,v)])
ax.set_xscale('log');ax.set_xticks([25,50,100,200,500,1000],[25,50,100,200,500,1000]);ax.set_ylabel('Moves losing at least threshold (%)');ax.set_xlabel('Capped loss threshold (cp)');ax.legend();save(f,ax,'loss_tail','Confirmation: distribution of costly mistakes','Empirical exceedance rates on 6,000 positions per model.','V3 confirmation CSV',table)
f,ax=fig()
for ds in sf:
 q=agg[agg.dataset==ds].set_index('model').loc[M];ax.plot(X,q.top1*100,'o-',label=ds+' top-1');ax.plot(X,q.top3*100,'s--',label=ds+' top-3')
axis(ax,'Reference agreement (%)');ax.set_ylim(35,85);ax.legend(ncol=2);save(f,ax,'stockfish_agreement','Best-move and top-three agreement remain nearly flat','Stockfish is a fixed-budget reference, not a perfect oracle. Agreement is not equivalent to game strength.','V2 and V3 Stockfish CSVs',agg)
items=[]
for c in ['normal','modified']:
 q=sfc['secondary_exploratory'][f'latest600k-minus-v0:{c}:cpl_capped_1000'];items.append((c.title(),q['difference'],*q['ci95']))
w=conf.pivot(index=['game_id','condition'],columns='model',values='cpl_capped_1000');delta=(w.latest600k-w.v0).unstack();v=delta.modified-delta.normal;items.append(('Modified − natural effect',v.mean(),*ci(v)))
forest(items,'generalization','Natural and modified positions','Latest 600K − V0 capped loss difference (cp)','3,000 paired source games. Exploratory. Modified positions are not necessarily harder or truly novel.','V3 confirmation report; CSV for paired interaction')
items=[]
for ds,d in sf.items():
 for phase in ['opening','middlegame','endgame']:
  w=d[d.phase==phase].pivot(index=['game_id','condition'],columns='model',values='cpl_capped_1000');v=(w.latest600k-w.v0).groupby(level=0).mean();items.append((phase.title()+' | '+ds,v.mean(),*ci(v)))
forest(items,'phase_effects','Move-quality change by game phase','Latest 600K − V0 capped loss difference (cp)','1,000 source games per phase per dataset. Exploratory 95% paired cluster intervals; phase defined by ply ranges.','V2 and V3 Stockfish CSVs')
f,ax=fig();q=agg[agg.dataset=='Confirmation'].set_index('model').loc[M];ax.plot(X,q.prob*100,'o-',label='Selected-move probability');ax.plot(X,q.top1*100,'s-',label='Stockfish agreement');axis(ax,'Percentage (%)');ax.set_ylim(0,100);ax.legend();save(f,ax,'confidence','Policy confidence rises without matching agreement gains','Selected-move probability is an action probability, not a calibrated chance of chess correctness.','V3 confirmation CSV',q.reset_index())
f,ax=fig();table=[]
for m in M:
 q=conf[conf.model==m].copy();q['bin']=pd.cut(q.max_probability,np.linspace(0,1,11),include_lowest=True);t=q.groupby('bin',observed=True).agg(p=('max_probability','mean'),a=('top1','mean'),n=('top1','size'));t=t[t.n>=30];ax.plot(t.p*100,t.a*100,'o-',label=lab[m]);table.extend([dict(model=m,bin=str(k),prob_pct=r.p*100,agreement_pct=r.a*100,n=r.n) for k,r in t.iterrows()])
ax.plot([0,100],[0,100],'--',alpha=.5,label='Agreement = probability');ax.set_xlim(0,100);ax.set_ylim(0,100);ax.set_xlabel('Mean selected-move probability (%)');ax.set_ylabel('Observed Stockfish agreement (%)');ax.legend(ncol=2,fontsize=9);save(f,ax,'reliability','Reference agreement by probability bin','Descriptive bins with at least 30 observations. Not a calibration curve for true chess correctness.','V3 confirmation CSV',table)
f,ax=fig();table=[]
for m in M:
 q=conf[(conf.model==m)&(conf.max_probability>=.9)];table.append(dict(model=m,n=len(q),share_pct=len(q)/60,agreement_pct=q.top1.mean()*100))
ax.bar(X,[r['share_pct'] for r in table],label='Share of decisions ≥90%');ax.plot(X,[r['agreement_pct'] for r in table],'o-',label='Agreement within ≥90% subset');axis(ax,'Percentage (%)');ax.set_ylim(0,100);ax.legend();save(f,ax,'high_confidence','High-probability choices become more common','Subsets differ between models; not a controlled calibration test.','V3 confirmation CSV',table)
f,ax=fig();table=[];w=conf.pivot(index=['game_id','condition'],columns='model',values=['move','cpl_capped_1000'])
for m in M[1:]:
 c=w['move'][m]!=w['move']['v0'];v=(w['cpl_capped_1000'][m]-w['cpl_capped_1000']['v0'])[c];table.append(dict(model=m,better=(v<0).sum(),equal=(v==0).sum(),worse=(v>0).sum(),unchanged=(~c).sum()))
bot=np.zeros(4)
for k in ['better','equal','worse','unchanged']:
 v=np.array([r[k] for r in table]);ax.bar(np.arange(4),v,bottom=bot,label=k.title());bot+=v
axis(ax,'Positions',L[1:]);ax.set_ylim(0,7200);ax.legend(ncol=4,fontsize=9,loc='upper center');save(f,ax,'move_changes','What happens when PPO selects a different move?','Better/worse defined by capped reference loss versus V0, conditional on a changed move. Equal includes cap ties.','V3 confirmation CSV',table)
# puzzles
branches={'pilot':'Shared PPO pilot','scale_latest':'Early latest-only','scale_pool':'Early historical (separate run)','latest':'Long latest-only','pool':'Long historical'}
for col,slug,title,ylabel,mult in [('first_move_accuracy','puzzle_first','Tactical learning: first-move accuracy','First-move accuracy (%)',100),('full_line_accuracy','puzzle_full','Tactical learning: complete solution','Full-line accuracy (%)',100),('mean_normalized_entropy','puzzle_entropy','Tactical learning: policy entropy','Mean normalized entropy',1)]:
 f,ax=fig()
 for b,name in branches.items():q=pm[pm.branch==b].sort_values('ppo_games');ax.plot(q.ppo_games,q[col]*mult,'o-',ms=3,lw=1,label=name)
 ax.axhline(pm[pm.branch=='v0'][col].iloc[0]*mult,ls='--',alpha=.55,label='V0 baseline');ax.set_xscale('symlog',linthresh=1000);ax.set_xticks([0,1000,10000,100000,600000],['0','1K','10K','100K','600K']);ax.set_xlabel('Cumulative PPO games (symlog scale)');ax.set_ylabel(ylabel);ax.legend(ncol=2,fontsize=9);save(f,ax,slug,title,'153 archived checkpoints × 300 shared development puzzles. Branch segments drawn separately; peak selection is exploratory.','puzzle_sweep_dev_checkpoint_metrics.csv',pm[['model','branch','ppo_games',col]])
f,ax=fig();q=pm.set_index('model').loc[K];table=[]
for i,(c,l) in enumerate([('under1400_accuracy','<1400'),('1400to1999_accuracy','1400–1999'),('2000plus_accuracy','≥2000')]):ax.bar(X+(i-1)*.24,q[c]*100,.24,label=l);table.extend([dict(model=m,band=l,accuracy_pct=v*100) for m,v in zip(M,q[c])])
axis(ax,'First-move accuracy (%)');ax.set_ylim(0,100);ax.legend();save(f,ax,'puzzle_difficulty','Tactical accuracy by puzzle rating band','100 development puzzles per band. Puzzle ratings are not player Elo. Selected checkpoints; exploratory.','puzzle_sweep_dev_checkpoint_metrics.csv',table)
f,ax=fig();table=[];items=[]
for i,(c,l) in enumerate([('first_correct','First move'),('full_line_correct','Full line')]):
 w=pu[pu.model.isin(K)].pivot(index='puzzle_id',columns='model',values=c);yy=[];tt=[]
 for m,k in zip(M,K):
  v=w[k]*100;yy.append(v.mean());tt.append(ci(v));table.append(dict(model=m,metric=c,accuracy_pct=yy[-1],ci_low=tt[-1][0],ci_high=tt[-1][1]));
  if k!='v0':d=v-w.v0*100;items.append((lab[m]+' | '+l,d.mean(),*ci(d)))
 err(ax,X+(i-.5)*.2,yy,tt,fmt='o',label=l)
axis(ax,'Exact solution accuracy (%)');ax.legend();ax.set_ylim(15,70);save(f,ax,'puzzle_selected','Selected checkpoint puzzle accuracy','300 development puzzles/model; 95% puzzle bootstrap intervals. No adjustment for selecting the early peak.','puzzle_sweep_dev.csv',table)
forest(items,'puzzle_paired','Paired tactical accuracy changes versus V0','Accuracy difference (percentage points)','Same 300 dev puzzles. Exploratory unadjusted paired intervals; the early peak was selected on these puzzles.','puzzle_sweep_dev.csv')
f,ax=fig();table=[]
for m,k in zip(M,K):
 a=pm.set_index('model').loc[k,'first_move_accuracy']*100;y=maia[1900][m]['paired_opening_score']*100;ax.scatter(a,y,s=65,label=lab[m]);table.append(dict(model=m,puzzle_first_pct=a,maia1900_pct=y))
ax.set_xlabel('Development puzzle first-move accuracy (%)');ax.set_ylabel('Maia 1900 score (%)');ax.legend();ax.set_xlim(45,60);ax.set_ylim(35,56);save(f,ax,'cross_metric','Tactical and competitive performance diverge','Five selected checkpoints; descriptive, not a correlation test or a composite ranking.','Puzzle development metrics; Maia 1900 summary',table)
# Actual training-budget curve, not an equally spaced checkpoint category axis.
f,ax=fig();table=[]
for r in [1100,1500,1900]:
 budgets=[int(pm.set_index('model').loc[k,'ppo_games']) for k in K[:4]];yy=[maia[r][m]['paired_opening_score']*100 for m in M[:4]];ax.plot(budgets,yy,'o-',label=f'Maia {r}');table.extend([dict(model=m,ppo_games=b,opponent=r,score_pct=y) for m,b,y in zip(M[:4],budgets,yy)])
ax.axhline(50,ls='--',alpha=.4);ax.set_xlabel('Cumulative PPO games');ax.set_xticks([0,100000,200000,300000,400000,500000,600000],['0','100K','200K','300K','400K','500K','600K']);ax.set_ylabel('Match score (%)');ax.legend();ax.set_ylim(30,85);save(f,ax,'training_budget','Competitive gains slow with added training budget','Selected latest-only checkpoints; no interpolated or unsampled training milestones. ','Maia summaries; puzzle checkpoint metadata',table)
# Matched comparisons at 600K: pool minus latest on each external opponent and in move quality.
items=[]
for r in [1100,1500,1900]:
 w=g[(g.experiment==f'maia{r}')&g.candidate.isin(['latest600k','pool600k'])].groupby(['opening_id','candidate']).score.mean().unstack();v=(w.pool600k-w.latest600k)*100;items.append((f'Maia {r}: Pool − Latest',v.mean(),*ci(v)))
q=next(r for r in head['models_or_matchups'] if r['opponent']=='pool600k');items.append(('Direct: Pool score − parity',100*(.5-q['paired_opening_score']),100*(.5-q['ci95_opening_bootstrap'][1]),100*(.5-q['ci95_opening_bootstrap'][0])))
forest(items,'pool_game_comparison','Historical pool versus latest-only at 600K','Score difference (percentage points)','Positive favors pool. Paired opening intervals; exploratory. All Maia stages included.','games.jsonl; headtohead_summary.json')
key='pool600k-minus-latest600k:cpl_capped_1000';q=sfd['paired_combined_by_source_game'][key];r=sfc['secondary_exploratory'][key];forest([('Development',q['difference'],*q['ci95']),('Confirmation',r['difference'],*r['ci95'])],'pool_loss_comparison','Historical pool versus latest-only: move quality','Pool − Latest capped cp loss','Negative favors pool; 3,000 paired source games per dataset, exploratory unadjusted intervals.','V2 summary; V3 confirmation report')
items=[]
for m in M[1:]:
 w=g[(g.experiment=='maia1500')&g.candidate.isin(['v0',m])].groupby(['opening_id','candidate']).score.mean().unstack();v=(w[m]-w.v0)*100;items.append((lab[m]+' − V0',v.mean(),*ci(v)))
forest(items,'maia1500_differences','Maia 1500: paired checkpoint differences','Match score difference (percentage points)','256 paired opening clusters; exploratory, unadjusted 95% intervals.','games.jsonl')
# Tactical themes: transparent fixed list, minimum subgroup count.
q=pu[pu.model.isin(K)].copy();q['theme']=q.themes.str.split();q=q.explode('theme');t=q[q.model=='v0'].theme.value_counts();allowed=['fork','pin','skewer','discoveredAttack','deflection','attraction','hangingPiece','mateIn1','mateIn2','mateIn3','advancedPawn','promotion','sacrifice','trappedPiece','backRankMate','interference','xRayAttack','doubleCheck'];themes=sorted([k for k in allowed if t.get(k,0)>=20],key=lambda k:-t[k])[:10]
if themes:
 f,ax=fig();table=[];yy=np.arange(len(themes))
 for i,(m,k) in enumerate([('v0','v0'),('early17k','scale_latest_s0010'),('latest600k','latest_s1100')]):
  tab=q[q.model==k].groupby('theme').first_correct.agg(['mean','size']).loc[themes];ax.barh(yy+(i-1)*.24,tab['mean']*100,.24,label=lab[m]);table.extend([dict(model=m,theme=theme,n=int(r['size']),accuracy_pct=r['mean']*100) for theme,r in tab.iterrows()])
 ax.set_yticks(yy,[f'{k} (n={t[k]})' for k in themes]);ax.invert_yaxis();ax.set_xlabel('First-move accuracy (%)');ax.legend();ax.set_xlim(0,115);save(f,ax,'puzzle_themes','Tactical themes: where accuracy changes','Selected common tactical themes with at least 20 puzzles; themes overlap, so comparisons are exploratory.','puzzle_sweep_dev.csv',table)
pdf.close()
readme=['# EE 641 statistical figure pack','',f'{len(entries)} figures, each as a 300-dpi PNG and vector SVG, plus a combined PDF and plotted-data CSV files.','','## Statistical conventions and data coverage','- 13,020 raw tournament games; all Maia stages include complete opening pairs.','- Two Stockfish CSVs: 30,000 assessments each, 6,000 positions/model from 3,000 source games/dataset; development/confirmation source IDs disjoint.','- Puzzle sweep: 45,900 assessments from 153 checkpoints on the same 300 development puzzles. The selected early peak is exploratory.','- Existing published experiment intervals preserved. Newly computed intervals use 10,000 percentile bootstrap resamples with fixed seed 64120261130 at opening, source-game or puzzle level as appropriate. Exploratory intervals unadjusted for multiplicity. Evaluation intervals do not quantify variation across training seeds.','- Only the two prespecified primary tests are confirmatory. Stockfish is a reference, not ground truth; Maia labels and UCI_Elo settings are not calibrated human ratings.','- Training diagnostics are produced separately by training_plots.py. Puzzle entropy is evaluation entropy. No live-game graph.','','## Figure index']
for n,t,note,src in entries:readme += [f'### {n} — {t}',note,'Source: '+src,'']
readme+=['## Reproduce','Use the original raw/ directory from the companion archive. Run `python -m scripts.generate_figures --input raw --output outputs/figures` with numpy, pandas and matplotlib installed. No checkpoints or engines needed.']
(O/'figure_index.md').write_text('\n'.join(readme),encoding='utf-8');print(len(entries),'figures complete')
