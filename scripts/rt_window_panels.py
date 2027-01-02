"""RT-03. Display the audited daily grid and entry experiments."""
COVERAGE = """
import hashlib, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
exp=json.loads(Path('data/rt_window_study.json').read_bytes())
wid=exp.pop('run_id')
assert hashlib.sha256(json.dumps(exp,sort_keys=True).encode()).hexdigest()[:16]==wid
assert exp['source_id']==json.loads(Path('data/dynamic_inputs.json').read_bytes())['run_id']
print('Run',wid,'·',exp['rows'],'contract-days ·',exp['scans'],'scored quotes')
coverage=exp['coverage']
"""
COVERAGE_CHART = """
blue,green,grey,red='#2563EB','#008849','#677383','#E24920'
horizons=np.arange(30,-1,-1)
daily=pd.DataFrame([coverage['days'][str(h)] for h in horizons],index=horizons)
fig,axes=plt.subplots(1,3,figsize=(11.5,3.5))
for key,label,color in [('listed_films','Listed',grey),('quoted_films','Quoted',blue)]:
    axes[0].plot(horizons,daily[key],color=color,lw=2,label=label)
axes[0].set_ylim(0,125)
axes[0].legend(loc='lower right')
axes[0].set_title('Films with an open market')
axes[1].plot(horizons,daily.volume,color=green,lw=2)
axes[1].set_yscale('log')
axes[1].set_title('Median daily volume · log scale')
axes[2].plot(horizons,daily.zero_volume_pct,color=red,lw=2)
axes[2].set_ylim(bottom=0)
axes[2].set_title('Quotes with no trading (%)')
for ax in axes:
    ax.set_xticks([30,21,14,5,0])
    ax.set_xlim(30,0)
    ax.set_xlabel('Days to close')
    ax.grid(axis='y')
    ax.axvspan(5,14,color=blue,alpha=.055)
    ax.title.set_fontsize(11)
fig.tight_layout()
"""
COVERAGE_TABLE = """
print(daily.loc[[30,29,21,20,15,14,5],['listed_films','quoted_films','quotes','wiki','production','trained',
          'spread_cents','volume','age_hours']].round(2).to_string())
"""
EQUITY = """
windows=exp['windows']
labels={'14-5':'T−14 to 5','21-5':'T−21 to 5','30-5':'T−30 to 5','30-15':'T−30 to 15'}
colors=[blue,green,grey,red]
dates=pd.to_datetime(exp['dates'])
fig,axes=plt.subplots(2,1,figsize=(10.5,5.1),sharex=True,gridspec_kw={'height_ratios':[2.3,1]})
for (k,label),color in zip(labels.items(),colors):
    nav=np.asarray(windows[k]['nav'])
    axes[0].plot(dates,nav,color=color,lw=1.6,label=label)
    axes[1].plot(dates,100*(nav/np.maximum.accumulate(nav)-1),color=color,lw=1.2)
axes[0].legend(ncol=4,fontsize=9,loc='upper left')
axes[0].set_ylabel('Daily equity ($)')
axes[1].set_ylabel('Drawdown (%)')
for ax in axes:
    ax.grid(axis='y')
    ax.margins(x=.01)
fig.tight_layout()
bridge=exp['bridge']
values=[exp['original'],bridge['marks'],bridge['old_cal'],windows['14-5']['original_features'],windows['14-5']['net_pnl']]
fig,ax=plt.subplots(figsize=(9,2.6))
steps=['Original replay','Repair exit history','Expand quotes + refit film scores','Refit probability conversion','Merge earlier film features']
bars=ax.barh(range(5),values,color=[grey,grey,grey,grey,blue],height=.62)
ax.set_yticks(range(5),steps)
ax.invert_yaxis()
ax.set_xlim(0,max(values)*1.18)
ax.bar_label(bars,labels=['$'+format(x,',.0f') for x in values],padding=5)
ax.set_title('T−14 through T−5 · profit after each change',fontsize=11)
ax.grid(axis='x')
fig.tight_layout()
print('Previous S3 benchmark on the smaller archive: $'+format(exp['original'],',.2f')+' profit')
print(pd.DataFrame({label:{'Old features':r['original_features'],'Merged':r['net_pnl'],
      'Sharpe':r['sharpe'],'Max DD %':r['max_dd_pct'],'Films':r['films'],'Early':r['early_films'],
      'Hold days':r['avg_hold'],'Fees':r['entry_fees']+r['exit_fees']}
      for k,label in labels.items() for r in [windows[k]]}).T.round(2).to_string())
"""
STRESS = """
fig,axes=plt.subplots(1,3,figsize=(11,3.2))
for ax,key,title in zip(axes,['net_pnl','cap','active'],['Full size','100 contracts per order','Cap + 100 traded in prior bar']):
    vals=[windows[k][key] for k in labels]
    bars=ax.bar(range(4),vals,color=colors,width=.64)
    ax.bar_label(bars,labels=[format(v,',.0f') for v in vals],padding=3,fontsize=9)
    ax.set_xticks(range(4),list(labels))
    ax.set_xlabel('Entry window · days to close')
    ax.set_title(title,fontsize=11)
    ax.grid(axis='y')
    ax.margins(y=.2)
axes[0].set_ylabel('Simulated profit ($)')
fig.tight_layout()
print(pd.DataFrame({label:{'Legs':r['n_trades'],'Above volume':r['over_volume'],'No trades in bar':r['zero_volume'],
      'Median size':r['median_size'],'Median vol':r['vol'],'Worse fills':r['worse'],'12h':r['fresh12'],'6h':r['fresh6'],'Clean dates':r['clean']}
      for k,label in labels.items() for r in [windows[k]]}).T.round(2).to_string())
for k,r in windows.items():
    if 'paired' in r:
        t=r['paired']
        print(labels[k], 'vs T−14 to 5 · $ per film',round(t['delta'],2),
              '· 95% interval',np.round(t['ci'],2),'· adjusted p',round(t['holm'],4))
"""

def add_windows(panel):
    panel("When can we see a real quote?",
          """This is the expanded archive for the window study. Sections 7–13 preserve the earlier sample. We added 16,314 daily candles and checked 14,034 overlaps against the original quotes. All 2,248 contracts across 158 films now have some price history. The trading sample contains 119 films. We exclude festivals and one film with unknown festival status. Settled festival films can still enter training.

Each contract has one row a day from 30 days before the recorded close through close. We count only completed two-sided quotes no more than 24 hours old. We keep gaps and unopened strikes visible. After trading closes, the ledger waits for settlement. The median delay was 1.34 hours.

The shaded band marks the original entry window. At T−30 only 78 films had quotes. No T−30 Wikipedia snapshot was complete then, so the film model used title and calendar information. At T−29 it could use T−30 data. At T−20 it could use T−21 data. We select the newest eligible production and Wikipedia records separately. Five later scans for Godzilla x Kong lacked Wikipedia activity.""",
          COVERAGE+COVERAGE_CHART+COVERAGE_TABLE)
    panel("Does entering earlier help S3-NO?",
          """Start each protected account with $10,000. Enter once per film on the first qualifying scan. Keep two strikes at most, half Kelly sizing, the 3% film cap and the 60% stop. Entry prices must fall between 35¢ and 92¢. Each window measures the change in the market’s implied score from its first observed ladder. We retain the existing T−7 calibration and require settlement before training.

The old T−14 result needs context. Replaying the original orders with repaired price histories still earned $7,444. The new archive increased T−14 through T−5 quotes from 6,820 to 9,785. With the expanded offers and refitted film scores, keeping the original calibration history, profit was $6,932. Refitting calibration on the repaired history reduced it to $3,793. Adding the earlier film snapshots brought it to $2,213. This sequence depends on the order of the changes.

With merged inputs, T−21 gained $399 over T−14 and had a deeper drawdown. It entered 61 common films earlier, added nine and skipped three. With the original feature policy, T−14 led. The table shows both on the same repaired quotes. Sharpe uses daily marked equity and includes idle days.""",EQUITY)
    panel("Would those orders have filled?",
          """At T−21 the typical simulated order was 320 contracts. Median volume on its last completed daily candle was 93.5. Of 130 orders, 90 exceeded that candle’s volume. Historical candles show activity and spreads. They cannot establish the size available at the quoted price.

The middle test caps each order at 100 contracts. The right test also requires at least 100 contracts traded in the prior candle and allows later retries. Worse fills cost 2¢ more at entry and receive 1¢ less at stop sales, with the original signals and stop triggers. Clean dates exclude conflicting schedules. A six-hour freshness rule admitted no trades at this daily sampling frequency.

The T−21 advantage averaged $3.35 per eligible film. The 95% interval ranged from −$17.71 to +$25.67. We paired 119 films across 82 closing weeks, included skips as zero and resampled weeks 10,000 times with realized sizes fixed. Adjusted p-values use weekly sign flips and Holm correction for three comparisons. Historical schedules and review availability remain uncertain. Keep all four paper strategies unchanged.""",STRESS)
