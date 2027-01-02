"""Append the current experiment to RT-03 without rerunning the archived models."""


def append(book, add, theme):
    ns = {}
    def panel(title, note, code):
        add(book,title,note,code,ns)
        book.cells[-1].metadata["ml_comparison"]=True

    panel("Does a larger ensemble beat S3?",
          """This comparison uses the timing-corrected research replay. Live paper accounts keep their pinned calibration. The incumbent blends CatBoost (60%) and Ridge (40%). The larger blend keeps half of that forecast and splits the other half equally between Extra Trees, nine-feature Ridge and kernel Ridge. The smaller blend averages nine-feature trees and Ridge. We fixed the blend weights before comparing returns. Individual learners are diagnostic checks.

Each day from T−14 to T−5 has its own training history. Start at 60 points, fit after ten earlier films settle and refit after six more. The shared calibration rule learns from previously settled T−7 examples. It turns each film forecast and market price into a YES probability. The control removes the film signal and refits that rule. The raw midpoint skips calibration.

The main test is squared probability error (Brier). Average strikes within each day, days within each film, then films equally. Negative differences favor the challenger. Bars cover 95% of 10,000 paired resamples of closing weeks. These intervals cover individual comparisons only. The same films informed earlier research. The 2026 panel is a later slice of that history, not an untouched test set.""",
          theme+"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
study=json.loads(Path('data/rt_ml_study.json').read_bytes())
run=study.pop('run_id')
assert run==hashlib.sha256(json.dumps(study,sort_keys=True).encode()).hexdigest()[:16]
assert study['source_id']==json.loads(Path('data/dynamic_inputs.json').read_bytes())['run_id']
rows=study['results']
labels={'S3-NO':'Current S3','expanded':'Larger blend','compact_ensemble':'Small blend',
        'cat_only':'CatBoost','full_ridge':'Ridge · 26','compact_ridge':'Ridge · 9',
        'extra_trees':'Trees · 26','compact_trees':'Trees · 9','kernel':'Kernel Ridge',
        'no_film':'No film input','midpoint':'Raw midpoint'}
print('Study',run,'·',study['films'],'films ·',study['scans'],'scans ·',study['quotes'],'quotes')
print('First scan by year',study['years'],'· Cold starts',study['cold'])
print('Brier difference per film with 95% intervals. Negative favors the alternative.')
for key in ['expanded','compact_ridge','no_film']:
    diff=rows[key]['paired']
    print(labels[key],round(diff['delta'],6),np.round(diff['ci'],6))
print('MAE is in critic points. The two market controls use the ladder mean for MAE.')
print(pd.DataFrame({v:rows[k]['all'] for k,v in labels.items()}).T.round(5).to_string())
blue,green,grey,red='#2563EB','#00994D','#687386','#E24920'
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,field,title in zip(axes,['paired','late_paired'],['All films','First seen in 2026']):
    ax.axvline(0,color='#99A1AA',lw=1)
    for i,k in enumerate(labels):
        result=rows[k][field]
        color=blue if k=='expanded' else ('#121417' if k=='S3-NO' else grey)
        ax.hlines(i,*np.multiply(1000,result['ci']),color=color,lw=2)
        ax.scatter(result['delta']*1000,i,color=color,s=35,zorder=3)
    ax.set_title(title+' · '+str(result['weeks'])+' weeks')
    ax.set_xlabel('Brier difference × 1,000')
    ax.grid(axis='x')
axes[0].set_yticks(range(len(labels)),labels.values())
axes[0].invert_yaxis()
fig.tight_layout()
""")
    panel("When do the features become useful?",
          """At T−14 only one film had a usable production snapshot. Never fill those gaps with the next day’s data. The smaller set retains title length, sequel status, source availability, production trouble, source prestige and Wikipedia activity. Compare each learner with itself to isolate feature selection.

The market midpoint has lower average loss across all scans. On each film’s first scan, the calibrated forecasts have an advantage. The films and strikes available each day vary, so the lines cannot tell us when to enter.""",
          """
print('Nine inputs:',', '.join(study['compact']))
print('Compact minus full Brier, 95% paired interval')
for k,r in study['feature_comparison'].items():
    print(labels[k],round(r['delta'],6),np.round(r['ci'],6))
print(pd.DataFrame({v:{'First Brier':rows[k]['first']['brier'],
    **{y:m['brier'] for y,m in rows[k]['by_year'].items()}} for k,v in labels.items()}).T.round(5))
days=list(range(14,4,-1))
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
for k,color in [('S3-NO','#121417'),('expanded',blue),('compact_ridge',green),('midpoint',grey)]:
    axes[0].plot(days,[rows[k]['days'][str(i)]['brier'] for i in days],label=labels[k],color=color,marker='.',lw=1.7)
axes[0].set_title('YES probability error · lower is better')
axes[0].legend(fontsize=8,ncol=2)
axes[1].bar(days,[study['counts'][str(i)] for i in days],color='#D2D8DF',label='All films')
axes[1].bar(days,[study['production'][str(i)] for i in days],color=blue,label='Production available')
axes[1].set_title('Film coverage at decision time')
axes[1].legend(loc='lower right',fontsize=8,frameon=True)
for ax in axes:
    ax.set_xticks(days)
    ax.invert_xaxis()
    ax.grid(axis='y')
    ax.set_xlabel('Days before close')
fig.tight_layout()
""")
    panel("Do the forecasts improve paper returns?",
          """Replay S3-NO Protected with $10,000, half Kelly, a shared 3% film cap, two strikes and the same 60% stop trigger. Each model chooses its own trades under those rules. The left chart assumes full fills. The right caps each entry at 100 contracts. Both include fees and daily marks.

The larger ensemble earned less in both cases. Removing film inputs cost $2,325 under full fills, though weekly uncertainty includes zero. Compact Ridge led the full-fill comparison but trailed current S3 with smaller fills. A six-hour quote limit left no trades. The historical review gate is a proxy, and neither test establishes actual available size. Keep the paper accounts unchanged.""",
          """
accounts={k:v for k,v in labels.items() if 'scenarios' in rows[k]}
print('Net profit in dollars by assumption. The schedule filter changes entries only.')
print(pd.DataFrame({v:{case:r['net_pnl'] for case,r in rows[k]['scenarios'].items()}
                    for k,v in accounts.items()}).T.round(2).to_string())
print('Profit change per eligible film ($), including skips. Resample weeks of realized differences, without replaying compounding.')
for key in ['expanded','compact_ridge','no_film']:
    diff=rows[key]['cash_delta']
    print(labels[key],round(diff['delta'],2),np.round(diff['ci'],2))
print('Daily risk and trades under full fills')
print(pd.DataFrame({v:rows[k]['scenarios']['base'] for k,v in accounts.items()}).T[
    ['films','n_trades','max_dd_pct','sharpe','peak_exposure_pct']].round(3).to_string())
fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for ax,key,title in zip(axes,['base','depth100'],['Full fills','Up to 100 contracts']):
    ref=rows['S3-NO']['scenarios'][key]['net_pnl']
    amounts=[rows[k]['scenarios'][key]['net_pnl']-ref for k in accounts]
    ax.barh(range(len(accounts)),amounts,height=.52,color=[green if x>0 else red for x in amounts])
    ax.axvline(0,color='#101419',lw=1)
    ax.set_title(title+' · S3 earned $'+format(ref,',.0f'))
    ax.set_xlabel('Profit difference from S3 ($)')
    ax.grid(axis='x')
axes[0].set_yticks(range(len(accounts)),accounts.values())
axes[0].invert_yaxis()
fig.tight_layout()
""")

    from rt_early_panels import add_early
    add_early(panel)

    from rt_window_panels import add_windows
    add_windows(panel)
