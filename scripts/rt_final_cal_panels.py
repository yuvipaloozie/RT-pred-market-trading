"""RT-03. Controlled attribution on one fixed set of offers."""
CALIBRATION = """
import hashlib, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
audit_cal=json.loads(Path('data/rt_final_calibration.json').read_bytes())
audit_id=audit_cal.pop('run_id')
assert hashlib.sha256(json.dumps(audit_cal,sort_keys=True).encode()).hexdigest()[:16]==audit_id
assert audit_cal['source']==json.loads(Path('data/rt_window_study.json').read_bytes())['run_id']
print('Calibration audit',audit_id)
cases=audit_cal['cases']
steps={'old':'Old calibration','same_rows':'Refresh same rows','fixed_mass':'More strikes, fixed film weights',
       'same_films':'One vote per strike','new':'Add two films'}
blue,green,grey,red='#2563EB','#008849','#677383','#E24920'
fig,axes=plt.subplots(1,2,figsize=(11,3.1),sharey=True)
for ax,metric,title in zip(axes,['net_pnl','brier'],['Net profit on $10,000','Brier error · lower is better']):
    vals=[cases[k][metric] for k in steps]
    for i,v in enumerate(vals):
        col=blue if i==0 else green if i==4 else grey
        ax.scatter(v,i,color=col,s=50)
        label='$'+format(v,',.0f') if metric=='net_pnl' else format(v,'.5f')
        ax.annotate(label,(v,i),xytext=(8,0),textcoords='offset points',va='center',fontsize=9)
    ax.set_title(title,fontsize=11)
    ax.set_xlim((2500,8500) if metric=='net_pnl' else (.1461,.1496))
    ax.set_xticks([3000,5000,7000] if metric=='net_pnl' else [.1465,.1475,.1485])
    ax.grid(axis='x')
axes[0].set_yticks(range(len(steps)),steps.values())
axes[0].invert_yaxis()
fig.tight_layout()
print('Full T−7 archive counts and median fitted coefficients across scans')
print(pd.DataFrame({steps[k]:{'Rows':r['rows'],'Films':r['films'],'Orders':r['entries'],
      **{field:r['median_coefficients'][field] for field in ('constant','market','film','drift')}}
      for k,r in cases.items()}).T.round(3).to_string())
print('95% paired weekly interval for Brier change',np.round(audit_cal['brier_test']['ci'],5))
"""


def append(panel):
    panel("Why did recalibration reduce profit?",
          """Compare the same 9,785 repaired quotes and the same original film forecasts. No new features enter this test. Calibration turns market price, the film forecast’s disagreement with the market and recent price movement into a YES probability. It learns from earlier T−7 examples only after settlement.

The archive grew from 714 to 1,021 T−7 observations. Of the 307 added rows, 297 were extra strikes on existing films. These share a film outcome. First we updated the model and market disagreement on the original rows. Then we added strikes while dividing each film’s previous weight among them. Restoring one vote per strike changed both film weights and the influence of the model penalty. Two additional films completed the archive. The effect of each step depends on its order.

YES probabilities rose by 3.02 percentage points on average across 3,111 offers that passed the price, spread and review proxy checks. That increase is about as large as our 3¢ NO edge requirement. The new replay dropped 74 entries worth $4,067 in the old replay and added 47 worth $1,546. Size changes on 90 matching orders cost another $618. A different entry day counts as a different order.

Profit fell 45% from $6,932 to $3,793. Average probability error fell slightly, with a 95% interval that includes no change. We give each film equal weight when scoring forecasts. The trading account takes only selected strikes. Its lower profit alone cannot tell us whether the forecasts got noisier. The T−21 and T−30 backfills belong to a separate experiment.""", CALIBRATION)
