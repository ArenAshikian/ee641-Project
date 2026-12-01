"""Unit tests for the frozen primary outcome; no engine installation required."""
from chess_rl.evaluation.statistics import (pair_scores,paired_bootstrap,primary_report,
    paired_model_difference,head_to_head_comparison)


def row(exp,name,opp,i,color,score):
    return {'experiment':exp,'candidate':name,'opponent':opp,'opening_id':i,
            'candidate_color':color,'truncated':score is None,'score':score}


def saved(*records):
    return {(r['experiment'],r['candidate'],r['opponent'],r['opening_id'],r['candidate_color']):r
            for r in records}


def test_pairs_do_not_treat_colors_as_independent():
    rows=saved(row('maia1900','latest600k','maia1900',0,'white',1.),
               row('maia1900','latest600k','maia1900',0,'black',0.),
               row('maia1900','latest600k','maia1900',1,'white',1.),
               row('maia1900','latest600k','maia1900',1,'black',1.))
    assert pair_scores(rows,'latest600k','maia1900','maia1900')=={0:.5,1:1.}


def test_truncation_excludes_entire_primary_opening_and_bounds():
    records=[]
    for i in range(10):
        for color in ('white','black'):
            records.append(row('maia1900','latest600k','maia1900',i,color,1.))
            records.append(row('maia1900','ppo100k','maia1900',i,color,
                               None if i==0 and color=='black' else 0.))
    out=primary_report(saved(*records),10,True)
    assert out['complete_four_game_clusters']==9
    assert out['excluded_clusters']==1
    assert out['unusable_cluster_fraction']==.1
    assert out['status']=='INCONCLUSIVE_EXCESS_TRUNCATION'
    assert out['all_clusters_worst_best_bounds']==[.8,1.]


def test_predeclared_primary_requires_full_schedule():
    records=[]
    for i in range(10):
        for color in ('white','black'):
            records.append(row('maia1900','latest600k','maia1900',i,color,1.))
            records.append(row('maia1900','ppo100k','maia1900',i,color,0.))
    result=primary_report(saved(*records),10,False)
    assert result['status']=='NOT_TESTED_INCOMPLETE_SCHEDULE'
    result=primary_report(saved(*records),10,True)
    assert result['status']=='SUPPORTS_EXTENDED_TRAINING_IMPROVEMENT'
    assert result['ci95']==[1.,1.]


def test_row_order_invariance_and_head_to_head_score():
    rows=[]
    for i in range(10):
        for color in ('white','black'):
            rows.extend((row('maia1900','latest600k','maia1900',i,color,.5),
                         row('maia1900','ppo100k','maia1900',i,color,0.),
                         row('headtohead','latest600k','ppo100k',i,color,1.)))
    a=saved(*rows)
    b=saved(*list(reversed(rows)))
    assert primary_report(a,10,True)==primary_report(b,10,True)
    h=head_to_head_comparison(a,'latest600k','ppo100k',10)
    assert h['score']==1.
    assert h['ci95']==[1.,1.]


def test_bootstrap_closest_is_deterministic_and_clustered():
    a=paired_bootstrap([1.,0.,1.,.5,.5,1.],seed=42,draws=800)
    b=paired_bootstrap([1.,0.,1.,.5,.5,1.],seed=42,draws=800)
    assert a==b
    assert a[0] <= (4./6.) <= a[1]
