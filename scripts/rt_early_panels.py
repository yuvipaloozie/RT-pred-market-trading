"""Current RT-03 research extension. Render from the fingerprinted local summary."""
FORECAST = """
import hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
early=json.loads(Path('data/rt_early_study.json').read_bytes())
study_id=early.pop('run_id')
assert hashlib.sha256(json.dumps(early,sort_keys=True).encode()).hexdigest()[:16]==study_id
assert early['source_id']==json.loads(Path('data/dynamic_inputs.json').read_bytes())['run_id']
assert early['baseline_id']==json.loads(Path('data/rt_ml_study.json').read_bytes())['run_id']
early_rows=early['results']
print('Run',study_id)
print(early['coverage'])
blue,green,grey,red='#2563EB','#008849','#667282','#E24920'
main_keys=['S3-NO','t30_s3','early_s3','compact_ridge','t30_ridge','early_ridge']
fig,axes=plt.subplots(1,3,figsize=(11,3.4))
for ax,m,title in zip(axes,['mae','next_move','brier'],['Score error · points','Next-day change · points','YES error · Brier']):
    for j,(label,color) in enumerate([('S3',blue),('Compact Ridge',green)]):
        v=[early_rows[k][m] for k in main_keys[3*j:3*j+3]]
        ax.plot(range(3),v,marker='o',color=color,label=label)
    ax.set_xticks(range(3),['Original','T−30','T−21'])
    ax.set_title(title,fontsize=11)
    ax.grid(axis='y')
    ax.margins(x=.14,y=.18)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2)
fig.tight_layout(rect=(0,.12,1,1))
for key in main_keys:
    r=early_rows[key]
    print(key,'MAE, RMSE, next move, Brier, log loss:',*[round(r[m],5) for m in ('mae','rmse','next_move','brier','log_loss')])
    print('Change vs',r['reference'],'· paired weekly intervals for MAE and Brier',
          np.round(r['mae_test']['ci'],3),np.round(r['brier_test']['ci'],5))
"""

PORTFOLIO = """
variants={'S3-NO':'Current S3','early_s3':'S3 · T−21','t30_s3':'S3 · T−30',
          'compact_ridge':'Compact Ridge','early_ridge':'Ridge · T−21','t30_ridge':'Ridge · T−30',
          'trend_ridge':'Ridge + trends','pca_ridge':'PCA + Ridge','robust_ridge':'Robust Ridge',
          'pooled_mean':'Settled mean','shrink_ridge':'Shrunk Ridge'}
fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
for ax,case,title in zip(axes,['base','depth100'],['Full fills','100 contracts per order']):
    pnl=[early_rows[k]['scenarios'][case]['net_pnl'] for k in variants]
    colors=[blue if k=='S3-NO' else green if v>pnl[0] else '#A9B4C2' for k,v in zip(variants,pnl)]
    ax.barh(range(len(variants)),pnl,color=colors,height=.6)
    for i,value in enumerate(pnl):
        ax.text(value+max(pnl)*.018,i,format(value,',.0f'),ha='left',va='center',fontsize=9)
    ax.set_xlim(0,max(pnl)*1.21)
    ax.set_title(title)
    ax.grid(axis='x')
    ax.set_xlabel('Simulated profit ($)')
axes[0].set_yticks(range(len(variants)),variants.values())
axes[0].invert_yaxis()
fig.tight_layout()
print('Mean absolute overnight change in percentage points across',early['coverage']['paired_quotes'],'matched contracts')
print(pd.DataFrame({v:{'YES probability':100*early_rows[k]['prob_move'],'Gap to price':100*early_rows[k]['edge_move']}
                    for k,v in variants.items()}).T.round(3).to_string())
print('T−14 forecasts. Smaller errors are better. Profit and drawdown use the full trading window.')
print(pd.DataFrame({v:{**{m:early_rows[k][m] for m in ['mae','rmse','brier','late_brier']},
                       **{m:early_rows[k]['scenarios']['base'][m] for m in ['net_pnl','max_dd_pct','sharpe']}}
                    for k,v in variants.items()}).T.round(5).to_string())
"""


CALIBRATE = """
cuts={'S3-NO':'Current S3','t7_rolling':'T−7 · rolling drift','t14_price':'T−14 · price only',
      't14_no_film':'T−14 · price + drift','t14_static':'T−14 · S3, no drift',
      'aligned_S3-NO':'T−14 · S3','aligned_early_s3':'T−14 · S3 + backfill',
      'aligned_compact_ridge':'T−14 · compact','aligned_pca_ridge':'T−14 · PCA'}
fig,axes=plt.subplots(1,3,figsize=(11.5,4),sharey=True)
for j,(ax,title) in enumerate(zip(axes,['YES error · Brier','Profit · full fills','Gap change · pp'])):
    for i,k in enumerate(cuts):
        r=early_rows[k]
        v=[r['brier'],r['scenarios']['base']['net_pnl'],100*r['edge_move']][j]
        color=blue if i==0 else green if k=='aligned_S3-NO' else grey
        ax.scatter(v,i,s=44,color=color)
        ax.annotate([format(v,'.5f'),'$'+format(v,',.0f'),format(v,'.2f')][j],(v,i),
                    xytext=(8,0),textcoords='offset points',va='center',fontsize=9)
    ax.set_title(title,fontsize=11)
    ax.grid(axis='x')
    ax.set_xlim(*[(.1427,.149),(7000,10600),(.9,3.5)][j])
axes[0].set_xticks([.143,.145,.147])
axes[1].set_xticks([7500,8500,9500])
axes[0].set_yticks(range(len(cuts)),cuts.values())
axes[0].invert_yaxis()
fig.tight_layout()
for k in ('aligned_S3-NO','aligned_compact_ridge','aligned_pca_ridge'):
    r=early_rows[k]
    print(cuts[k],'vs',r['reference'])
    for m in ['brier_test','profit_test','edge_move_test']:
        t=r[m]
        print(m,'per film',round(t['delta'],5),'95% interval',np.round(t['ci'],5),
              'p',t['p'],'Holm',t['holm'])
"""

STRESS = """
checks={'S3-NO':'S3','compact_ridge':'Compact','t30_ridge':'T−30 compact',
        'aligned_S3-NO':'S3 · aligned','aligned_compact_ridge':'Compact · aligned',
        'aligned_early_s3':'T−21 S3 · aligned','aligned_pca_ridge':'PCA · aligned'}
locked=early['locked']
print('Locked 2026 replay ·',locked['films'],'films,',locked['first_films'],'at T−14')
rows={}
for k,label in checks.items():
    a=early_rows[k]['scenarios']
    b=locked['results'][k]
    rows[label]=[a['base']['net_pnl'],early['stress'][k]['slip2'],a['depth100']['net_pnl'],
                 a['no_conflict']['net_pnl'],b['base']['net_pnl'],b['depth100']['net_pnl']]
d=pd.DataFrame.from_dict(rows,orient='index',columns=['Full','Worse fills','Cap','Clean dates','2026','2026 cap'])
print(d.round(2).to_string())
fig,axes=plt.subplots(1,3,figsize=(10.5,3.2),sharey=True)
for ax,col in zip(axes,['Worse fills','Cap','2026']):
    v=d[col]-d[col].iloc[0]
    ax.barh(range(1,len(d)),v.iloc[1:],color=[green if x>=0 else red for x in v.iloc[1:]],height=.56)
    ax.axvline(0,color='#141719',lw=1)
    ax.set_title(col+' · S3 $'+format(d[col].iloc[0],',.0f'),fontsize=11)
    ax.set_xlabel('Profit vs S3 ($)')
    ax.grid(axis='x')
axes[0].set_yticks(range(1,len(d)),list(d.index[1:]))
axes[0].invert_yaxis()
fig.tight_layout()
"""

def add_early(panel):
    panel("Can earlier records steady the first forecast?",
          """T−14 means 14 days before the recorded market close. At that first scan, just one of 106 films had a usable production record. None had usable Wikipedia activity. We recovered both T−30 and T−21 snapshots for 38 missing films, bringing the archive to 156 films. All 138 films in the T−14 model pool now have both snapshots. This includes training films outside the trading sample.

We fill missing fields from one earlier snapshot at a time, leaving later scans alone. We score 600 contracts across 106 films, weighting films equally. Six films came before the first fit. The middle plot measures how much the predicted score moves from T−14 to T−13. A smaller move can mean a steadier forecast or a slower reaction to news. Brier measures the squared gap between each YES probability and the actual outcome. Lower is better on all three plots.

T−21 cut the average S3 move from 6.77 to 3.77 points. Its score error fell slightly, yet its contract probabilities got a little worse. Compact Ridge was already steadier without the backfill.""",FORECAST)
    panel("Does less noise help a $10,000 account?",
          """Each replay uses the same protected NO rules over T−14 through T−5. Only the first scan gets the experimental features. Later scans keep each model’s usual predictions. The 100-contract cap limits each order. Neither assumption reconstructs actual order book depth.

Trends measure changes in page size, production text and recent edits between snapshots. Edit windows overlap, and production length stayed flat for 62 of 106 films. PCA compresses 12 inputs into four combinations learned on past films. Robust Ridge reduces the influence of large training errors. Shrunk Ridge pulls estimates toward the settled average using past forecast accuracy.

Compact Ridge alone had the smallest overnight change in the probability gap to price. T−30 Ridge led this group under full fills. Current S3 led under the cap. Green bars beat the blue control in that scenario. Drawdown measures the largest decline from a previous account high.""",PORTFOLIO)
    panel("Should the probability model learn from the same day?",
          """This follow-up came after we saw the feature results. The usual converter learns from settled T−7 examples. At T−14 we tried using earlier films observed at T−14 and the same rolling price change in training and prediction. Later days keep their usual converter. Drift means recent price movement. Price-only and no-film controls remove the film forecast at T−14 only.

Changing drift alone barely moved profit. Matching the training day lifted S3 profit by $1,993, even with the original features. Remove the three biggest favorable film differences from that total and only $294 remains. This subtraction holds later sizes fixed. PCA had the lowest first-day probability error. Those rankings answer different questions.

The last plot follows 582 identical contracts across 105 films. The gap is the model’s YES probability minus the quoted midpoint. We show its average absolute overnight change in percentage points (pp). Switching back to the usual converter at T−13 creates a jump. The gap moved 2.68 points for recalibrated S3 versus 1.37 for current S3. This makes the first-day gain harder to interpret.

We paired films by closing week, including skipped films in profit. Intervals resample weeks 10,000 times. We also flipped the signs of weekly differences 19,999 times and applied Holm’s correction across 21 comparisons per metric. Only changes in forecast or gap movement cleared the 5% threshold. The profit interval for S3 spans a loss of $6 to a gain of $42 per eligible film.""",CALIBRATE)
    panel("What survives tougher execution and a locked model?",
          """Worse fills charge 2¢ more at entry and receive 1¢ less on stop sales. We recalculate size, fees and cash available for later trades. Signals and stop times stay fixed. Clean dates exclude conflicting schedules. A six-hour quote limit left no trades, so these prices cannot establish live fill quality.

The 2026 test starts again at $10,000. We freeze model weights and probability calibration using only outcomes settled before January 1. The replay covers 76 films, including 69 at T−14. Compact Ridge and S3 both improved with same-day calibration. The 2026 sample has already informed this research.

Keep the four paper accounts unchanged. The strongest evidence concerns smoother scores. The most useful next test is to record both probability conversions before new films settle. Historical schedules and review availability remain uncertain.""",STRESS)
