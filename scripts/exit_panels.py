"""Exit experiments immediately after the sizing panels in Notebook 6."""
import base64
from pathlib import Path


def add_exits(book, add_analysis):
    env = {}

    def panel(key, heading, note, code):
        add_analysis(book, heading, note, code, env)
        png = book.cells[-1].outputs[-1].data["image/png"]
        Path(f"assets/exit_{key}.png").write_bytes(base64.b64decode(png))

    panel("rules","Does selling before settlement help?",
        """All three accounts start with $10,000. Every replay buys the same strikes on the same dates, at the same prices and on the same sides. S3-2 can buy YES or NO. The other two buy NO. The original sizing rules apply to the account balance available at each entry.

We usually observe one quote per day. A price signal triggers a sale at the next positive bid before close, less fees. A scheduled sale can use the first bid at or after the planned time. Unfilled contracts settle normally. NO bids come from one dollar minus the YES ask.

An EV exit compares the net bid to the S3 probability for the held side, even on A2. One version freezes the entry forecast. The other uses later forecasts as they become available through T−5, then carries the last estimate forward.""",
        """
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0,str(root/'scripts'))
from read_exits import load as load_exits
study = load_exits(root)
print('Exit study',study['run_id'],len(study['rows']),'account replays')
names = ['A2','S3-NO','S3-2']
colors = ['#00A746','#2563EB','#64748B']
rules = {r['id']:r['label'] for r in study['rules']}
runs = pd.DataFrame(study['rows'])
base = runs[runs.scenario=='base']
def table(metric, scenario='base'):
    return runs[runs.scenario==scenario].pivot(index='rule',columns='strategy',values=metric).loc[list(rules),names]
returns = table('return_pct')
print('Total return (%) with capital recycling')
print(returns.rename(index=rules).round(2).to_string())
changes = table('delta').drop('hold')
fig,axes = plt.subplots(1,3,figsize=(10,7),sharey=True,sharex=True)
for k,ax in zip(names,axes):
    v=changes[k].iloc[::-1]
    ax.barh([rules[r] for r in v.index],v,color=np.where(v>=0,colors[0],'#FF5000'),height=.7)
    ax.axvline(0,color=colors[2],lw=.8)
    ax.set(title=k,xlabel='Profit vs hold ($)')
fig.tight_layout()
""")

    panel("stops","How far should the bid fall?",
        """For a 50¢ purchase, a 25¢ stop triggers at 25¢ and a 60% stop triggers at 20¢. The percentage rule adjusts to the price paid. A trailing stop starts at entry and follows the highest observed bid. The film stop tries to sell both strikes when either has fallen 30¢.

The dotted lines show settlement. Drawdown is the biggest fall from a previous high using daily midpoint values. A trigger cannot guarantee a sale price. Count how often a sale gave up a later winner.""",
        """
fig,axes = plt.subplots(2,2,figsize=(10,5.7))
for col,(prefix,x,unit) in enumerate([('stop',[10,15,20,25,30,35],'cents'),('relative',[25,40,50,60],'% of price paid')]):
    for row,(metric,title) in enumerate([('return_pct','Return (%)'),('max_dd_pct','Maximum drawdown (%)')]):
        ax=axes[row,col]
        values=table(metric)
        for k,c in zip(names,colors):
            ax.axhline(values.loc['hold',k],ls=':',lw=1,color=c)
            ax.plot(x,values.loc[[prefix+str(t) for t in x],k],'o-',color=c,label=k)
        ax.set(xticks=x,ylabel=title)
        if row: ax.set_xlabel('Decline from entry ('+unit+')')
axes[0,0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.3))
fig.tight_layout()
focus = ['hold','stop10','stop25','stop30','film30','relative60']
print(base[base.rule.isin(focus)][['strategy','rule','triggered','exit_legs','winners_sold','exit_fees','sharpe','max_dd_pct']].round(2).to_string(index=False))
""")

    panel("cash","What did recycling change?",
        """First keep every original order quantity. Then allow the original sizing rule to use cash released before later entries. Selling a winner can increase a later stake. Realizing a loss can shrink it. The simulator never adds trades or re-enters the same film. Idle cash earns zero.

A dollar-day means one dollar committed for a day. Savings here measure capacity released. Their value to another strategy remains unknown.""",
        """
fixed = table('net_pnl','frozen')
resized = table('net_pnl')-fixed
savings = (1-table('capital_days').div(table('capital_days').loc['hold']))*100
print('Change from hold with frozen orders / incremental resizing / total change ($)')
for k in names:
    for r in ['stop25','stop30','relative60','film30','time1','refresh']:
        print(f'{k:6} {r:11} {fixed.loc[r,k]-fixed.loc["hold",k]:9.2f} {resized.loc[r,k]:9.2f} {changes.loc[r,k]:9.2f}')
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.4))
show=['stop25','stop30','relative60','film30','profit25','time1','refresh']
for a,v,title in [(ax,resized,'P&L from resizing ($)'),(bx,savings,'Capital released (% of hold dollar-days)')]:
    v.loc[show[::-1]].rename(index=rules).plot.barh(ax=a,color=colors,width=.8,legend=False)
    a.axvline(0,color=colors[2],lw=.8)
    a.set_title(title)
ax.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.32))
fig.tight_layout()
""")

    panel("stress","Do the exits still work at worse prices?",
        """Only exit execution changes here. We worsen each sale by 1, 2 or 5 cents with a 1¢ floor, delay execution to the third positive bid or allow one sale of at most 100 contracts per strike. The rest stays open until settlement. The combined stress applies both a 100-contract limit and 2¢ worse prices.

The first group of bars shows the unmodified sale. Zero means holding earned just as much. These are hypothetical liquidity limits. A daily bid does not tell us how many contracts could trade there.""",
        """
scenarios = ['base','slip1','slip2','slip5','delay','depth100','thin']
ticks = ['Base','+1¢','+2¢','+5¢','3rd bid','100','100 + 2¢']
fig,axes=plt.subplots(1,3,figsize=(10,3.6),sharey=True)
for ax,r in zip(axes,['stop25','relative60','film30']):
    frame=runs[runs.rule==r].pivot(index='scenario',columns='strategy',values='delta').loc[scenarios,names]
    frame.index=ticks
    frame.plot.bar(ax=ax,width=.84,color=colors,legend=False,rot=50)
    ax.set_title(rules[r])
    ax.axhline(0,color=colors[2],lw=1)
axes[0].set_ylabel('Profit vs hold ($)')
axes[0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.34))
fig.tight_layout()
print('Return (%) with a 60% decline trigger')
print(runs[runs.rule=='relative60'].pivot(index='scenario',columns='strategy',values='return_pct').loc[scenarios,names].round(2).to_string())
""")

    panel("evidence","How much evidence supports an early sale?",
        """Each point compares a rule with holding the same films. The bars show individual 95% intervals from 10,000 resamples of 28-day entry blocks. The separate sign test adjusts for trying 26 exits on three accounts. No profit improvement cleared that correction.

The date split uses each film’s earliest entry across accounts. Both periods informed this research. Removing the three biggest gains checks concentration without rerunning later sizes. The random timing check knows which orders eventually sold and samples other bids on those same legs. That hindsight makes it a diagnostic only.""",
        """
diag = pd.DataFrame(study['diagnostics'])
print('Entry cohorts split on',study['split_date'],'UTC')
print('Dollar change vs settlement by period and after excluding three biggest gains')
show = ['stop25','stop30','relative50','relative60','film30','refresh']
print(diag[diag.rule.isin(show)][['strategy','rule','early_delta','late_delta','drop_top3_delta','p','p_holm']].round(3).to_string(index=False))
fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharex=True,sharey=True)
for ax,k,c in zip(axes,names,colors):
    sample=diag[diag.strategy==k].set_index('rule').loc[show[::-1]]
    y=np.arange(len(sample))
    lo,hi=np.array(sample.ci95.tolist()).T
    ax.hlines(y,lo,hi,color=c,lw=2)
    ax.scatter(sample.mean_delta,y,color=c,zorder=3)
    ax.axvline(0,color=colors[2],ls=':')
    ax.set_yticks(y,[rules[r] for r in sample.index])
    ax.set(title=k,xlabel='Change per traded film ($)')
fig.tight_layout()
""")
