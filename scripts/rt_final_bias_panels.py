"""RT-01. Keep the original analysis and append the final archive diagnostic."""

FIRST = """
import hashlib, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
bias=json.loads(Path('data/rt_final_bias.json').read_bytes())
bias_id=bias.pop('run_id')
assert hashlib.sha256(json.dumps(bias,sort_keys=True).encode()).hexdigest()[:16]==bias_id
print('Bias run',bias_id,'· panel',bias['panel_sha256'][:16])
ink,green,grey,red='#2563EB','#008849','#687382','#E24920'
fig,axes=plt.subplots(1,2,figsize=(10.8,3.55),sharey=True)
for ax,key,title in zip(axes,['all_first','eligible'],['First quote per film','First qualifying scan']):
    r=bias[key]
    print(title,'·',r['films'],'films ·',r['strikes'],'strikes ·',r['weeks'],'closing weeks')
    print('YES midpoint and realized win rate (%)',round(r['mid'],2),round(r['yes_paid'],2))
    print('Profitable films',r['profitable'],'· net without top three (¢)',round(r['without_best_three'],2),
          '· one-contract fee case (¢)',round(r['single'],2))
    for i,(field,color) in enumerate([('premium',ink),('before_fee',grey),('net',green)]):
        val=r[field]
        if field+'_test' in r:
            test=r[field+'_test']
            ax.vlines(i,*test['ci'],color=color,lw=2)
            print(field,'95% interval (¢)',np.round(test['ci'],2),'· sign test p',round(test['p'],3))
        ax.scatter(i,val,s=44,color=color)
        ax.annotate(format(val,'+.2f')+'¢',(i,val),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
    ax.axhline(0,color=grey,lw=.85)
    ax.set_xlim(-.35,2.65)
    ax.set_xticks(range(3),['Midpoint gap','After spread','After fees'])
    ax.grid(axis='y')
    ax.set_title(title+' · '+str(r['films'])+' films',fontsize=11)
axes[0].set_ylabel('Cents per contract')
fig.tight_layout()
"""

SPLITS = """
fig,axes=plt.subplots(1,3,figsize=(11.2,3.6))
for ax,key,title in zip(axes,['yes_bins','no_bins','year'],
                       ['All · YES midpoint (¢)','Qualifying · NO cost (¢)','Qualifying · closing year']):
    print(title)
    rows=bias[key]
    labels=[]
    for i,(label,r) in enumerate(rows.items()):
        if key=='yes_bins':
            label=label+'–<'+str(int(label)+20)
        labels.append(label+'  ('+str(r['films'])+')')
        val=r['net']
        t=r['net_test']
        color=green if val>=0 else red
        ax.hlines(i,*t['ci'],color=color,lw=1.8)
        ax.scatter(val,i,color=color,s=36)
        print(label,'net (¢)',round(val,2),'· 95% interval',np.round(t['ci'],2),'· Holm p',round(t['holm'],3))
    ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_ylim(len(labels)-.4,-.6)
    ax.axvline(0,color=grey,lw=.9)
    ax.grid(axis='x')
    ax.set_title(title,fontsize=10)
    ax.set_xlabel('Net NO payoff (¢)')
fig.tight_layout()
"""


def append(panel):
    panel("Does the YES premium survive trading costs?",
          """We repeated the test with the repaired Kalshi history from T−14 through T−5. We take all strikes on each film’s first quoted day. The second sample starts at its first scan with a 35–92¢ NO offer, a spread up to 6¢ and a passing price-shift check. We average qualifying strikes within each film, then give every film equal weight.

A positive midpoint gap means YES cost more than it paid at settlement. A NO buyer crosses the spread, paying $1 minus the YES bid. We deduct the rounded taker fee for a 100-contract purchase and divide by 100. These are hypothetical payoffs per contract held to settlement, before model selection, sizing or stops.

Across 119 films, the average YES midpoint was 51.74¢ and the average payout was 45.05¢. The 6.69¢ gap fell to 2.48¢ after costs. Both samples’ net intervals include zero. The lines show 95% intervals from 10,000 resamples of whole closing weeks.""",
          FIRST)
    panel("Where was the gap largest?",
          """The strongest broad result came from YES midpoints of 60¢ to just under 80¢. Many corresponding NO offers fall below our 35¢ floor. The second chart groups qualifying offers by NO cost. These groups overlap across films because a film can have several strikes. Counts in parentheses show films.

Of 117 qualifying films, 70 had positive net payoffs. Removing the best three cut the mean from 2.91¢ to 1.57¢. The 2025 mean was negative. These differences make the result sensitive to the mix of films and dates.

We flipped the signs of closing weeks 19,999 times and applied Holm’s correction within each chart. The intervals show individual comparisons. These historical slices are exploratory and provide no reason to change the trading rules.""",
          SPLITS)
