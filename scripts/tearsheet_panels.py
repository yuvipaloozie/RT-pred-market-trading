"""Compact, offline Notebook 6 exhibits for the shared daily replay."""
import base64
from pathlib import Path


def add_tearsheets(book, add_analysis):
    env = {}

    def panel(key, heading, note, code):
        add_analysis(book, heading, note, code, env)
        image = book.cells[-1].outputs[-1].data["image/png"]
        Path(f"assets/tear_{key}.png").write_bytes(base64.b64decode(image))

    panel("events","Tearsheet 1 · What does one film earn?",
        """Each rule gets $10,000 and one chance per film from 14 to 5 days before close. A2 buys up to two NO contracts nearest 50¢. S3-NO ranks NO contracts by expected return after fees. S3-2 uses the same forecast and lets either YES or NO qualify. Both S3 rules use 15% of the Kelly stake, capped at 3% of equity per film. A2 splits a flat 3%.

Both strikes depend on the same score. Combine them before counting wins. The error bars resample four-week groups of films 10,000 times. A skipped film counts as zero only in the opportunity column.""",
        """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0,str(root/'scripts'))
from read_tearsheets import load
report = load(root)
print('Tearsheets', report['run_id'])
names = ['A2','S3-NO','S3-2']
inks = ['#00A746','#2563EB','#64748B']
events = report['events']
print('Rule     Films   Win %   $/film  $/opportunity   Fees $   Net $  Profit / cost')
fig, ax = plt.subplots(figsize=(9,2.3))
for i,k in enumerate(names):
    e = events[k]
    print(f"{k:7} {e['films']:5} {e['win_pct']:7.1f} {e['mean_film']:8.2f} {e['per_opportunity']:13.2f} {e['fees']:9.2f} {e['net_pnl']:8.2f} {e['roi_pct']:9.1f}%")
    ax.hlines(i,*e['ci95'],color=inks[i],linewidth=3)
    ax.plot(e['mean_film'],i,'o',color=inks[i],ms=8)
ax.axvline(0,color='grey',lw=1)
ax.set(yticks=range(3),yticklabels=names,ylim=(2.45,-.45),xlabel='Average net dollars per traded film and 95% interval')
""")
    panel("calendar","Tearsheet 2 · What happened between settlements?",
        """At each UTC day-end, add available cash to the value of open positions at their last completed bid–ask midpoint. NO is worth one dollar minus the YES midpoint. A quote older than 24 hours carries forward and counts as stale. The bid gives a more cautious estimate before exit fees and assumes enough depth. For comparison, the settlement series carries open positions at cost.

Daily returns include idle days. Volatility and Sharpe use 365.25 days, weekly Sharpe uses 52 weeks and cash earns zero. Drawdown measures the decline from the previous high. The shared calendar starts at the first scan, even when a model waits months to trade.""",
        """
marks = report['marks']
dates = pd.to_datetime(marks['dates'])
print(marks['start'], 'through', marks['end'], '·',len(dates),'days')
print('Rule    CAGR %  Vol %  Sharpe daily/weekly   Sortino Calmar   Drawdown % (cost / mid / bid)  Stale')
fig,(top,lower) = plt.subplots(2,1,figsize=(10,5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for k,color in zip(names,inks):
    path = marks['strategies'][k]
    m = path['metrics']['mid']
    draw = [path['metrics'][mode]['max_dd_pct'] for mode in ('settled','mid','bid')]
    print(f"{k:7} {m['cagr_pct']:6.2f} {m['vol_pct']:6.2f} {m['sharpe']:8.2f} / {m['weekly_sharpe']:.2f} {m['sortino']:10.2f} {m['calmar']:6.2f}   {draw[0]:7.2f} / {draw[1]:5.2f} / {draw[2]:5.2f}      {path['coverage']['stale']}")
    nav = np.array(path['nav'])
    top.plot(dates,nav,color=color,label=k,lw=1.7)
    lower.plot(dates,100*(nav/np.maximum.accumulate(nav)-1),color=color,lw=1.3)
top.legend(ncol=3,frameon=False)
top.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
top.set_ylabel('Daily equity')
lower.set_ylabel('Drawdown (%)')
fig.tight_layout()
""")
    panel("frequency","Tearsheet 3 · Does the edge survive more listings?",
        """Count other film markets first listed in the previous 28 complete days. Above the historical median of seven is busy. This split describes the past and never controls entry. Count each film at the first available scan, including skips. Attribute its eventual profit to that date. The rolling curves therefore show hindsight results for groups of films, and cannot serve as real-time signals.

The left chart counts listings and screened opportunities over 52 weeks. The right chart divides net profit by total dollars risked, including fees. Overlapping windows share most of their films.""",
        """
freq = report['frequency']
print('Rule     $ per opportunity      Busy minus quiet, 95% interval    After time trend, 95% interval')
fig,(left,right) = plt.subplots(1,2,figsize=(10,3.4))
for k,color in zip(names,inks):
    result = freq['strategies'][k]
    curve = pd.DataFrame(result['rolling'])
    time = pd.to_datetime(curve.date)
    if k=='A2':
        left.plot(time,curve.listings,label='New film markets',color='#64748B')
        left.plot(time,curve.opportunities,label='Screened films',color='#2563EB')
    right.plot(time,curve.roi_pct,color=color,label=k)
    def effect(block):
        lo,hi = block['per_opportunity_ci']
        return f"{block['per_opportunity']:+6.2f} [{lo:+7.2f}, {hi:+7.2f}]"
    print(f"{k:7} {result['low']['per_opportunity']:6.2f} to {result['high']['per_opportunity']:6.2f}     {effect(result['delta'])}      {effect(result['adjusted'])}")
left.set_ylabel('Trailing 52 weeks · count')
right.set_ylabel('Trailing 52 weeks · profit / cost (%)')
right.axhline(0,color='grey',lw=.8)
for ax in (left,right):
    ax.legend(frameon=False,fontsize=8)
    ax.tick_params(axis='x',rotation=35)
fig.tight_layout()
print('Busy periods alone · net dollars per opportunity and 95% intervals')
for k in names:
    result = freq['strategies'][k]
    print(k, round(result['high']['per_opportunity'],2), np.round(result['busy_per_opportunity_ci'],2))
""")
    panel("sides","Would the original model buy YES?",
        """S3-2 reconstructs the original live rule. The model combines a 60/40 CatBoost and Ridge film estimate with market prices and price changes. It omits unavailable historical sentiment features. A predicted YES probability of 70% implies a fair price of 70¢ for YES and 30¢ for NO. Subtract the corresponding ask and fee on each side. With a normal spread, both sides of one strike cannot have positive expected value at once.

The better side needs at least 3¢ after fees and an ask of 35–92¢. Rank qualifying strikes by expected profit per dollar spent. Compare this with S3-NO to isolate what changes when YES is allowed. The earlier fixed-date notebook used a different 4% risk cap.""",
        """
c = report['comparison']
print('Side  Orders  Films   Wins   P&L ($)   Estimated / realized cents per contract')
for side in ['yes','no']:
    print(f"{side.upper():4} {c[side+'_legs']:6} {c[side+'_films']:6} {c[side+'_wins']:6} {c[side+'_pnl']:9.2f} {c[side+'_est_cents']:12.2f} / {c[side+'_real_cents']:.2f}")
yes = pd.DataFrame(c['yes_details'])
yes['estimate'] = (yes.prob-yes.price)*yes.qty-yes.fee
sides = yes.groupby('title')[['estimate','pnl']].sum().sort_values('pnl')
fig,ax = plt.subplots(figsize=(9,3))
ax.barh(sides.index,sides.pnl,color=np.where(sides.pnl<0,'#FF5000','#00A746'),label='Realized')
ax.scatter(sides.estimate,sides.index,color='#2563EB',zorder=3,label='Model estimate')
ax.axvline(0,color='grey',lw=.8)
ax.set_xlabel('YES profit after fees ($)')
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1),ncol=2)
print('S3-2 minus S3-NO ($)',round(c['delta_vs_no'],2),'· per opportunity',round(c['delta_per_opportunity'],2),'· 95% interval',np.round(c['ci95'],2))
""")
