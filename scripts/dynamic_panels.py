"""Publish the five daily first-entry portfolios and export the exact notebook figures."""
import base64
from pathlib import Path


def add_dynamic(book, add_analysis):
    env = {}
    first = len(book.cells)
    add_analysis(book, "Strategy key",
        """A strike is a score threshold. NO wins if the film finishes at or below it. A taker pays the quoted price to enter. Every rule requires a 35–92¢ purchase price and a spread of 6¢ or less.

| Rule | Which contract? | Maximum per film |
|---|---|---|
| A1 | Buy NO nearest 50¢ | 3% |
| A2 | Buy the two nearest NO contracts | 3% split equally |
| S3-1 | Pick the best expected return after fees, YES or NO | 3% |
| **S3-2** | Pick up to two, weighted by Kelly size | **3% combined** |
| S3-L | Same ranking with independent sizes | 3% each, 6% combined |

S3-Pure targets the period before reviews appear. Its forecast must exceed the purchase cost including fees by at least 3¢. We use 15% of the Kelly fraction, which sizes a bet from its price and estimated win probability. Two-strike rules take one if only one qualifies. They never add a second strike later.""",
        """
import json, os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
if Path.cwd().name == 'notebooks':
    os.chdir('..')
def load_dynamic(name):
    return json.loads(Path('data',name+'.json').read_text(encoding='utf8'))
dyn = load_dynamic('dynamic')
coverage = load_dynamic('dynamic_inputs')
scores = pd.DataFrame(dyn['results']).set_index('strategy')
books = {s:pd.DataFrame(rows) for s,rows in dyn['trades'].items()}
print(f"Run {dyn['run_id']}    {coverage['scans']} film scans    {dyn['opportunities']} films")
print('Rule    Films   Two strikes  YES / NO   Net profit     Balance    Return   Max fall')
for s,r in scores.iterrows():
    print(f'{s:5} {r.films:6} {r.dual_films:12} {r.yes_count:4} / {r.no_count:2}  {r.net_pnl:11,.2f} {r.ending_equity:11,.2f} {r.return_pct:8.2f}% {r.max_dd_pct:8.2f}%')
""",env)
    add_analysis(book, "Growth and drawdown",
        "Whole contracts include rounded fees. Cash stays committed until settlement. The account charts show settled profit, so they miss temporary moves in open positions. Each strategy gets its own $10,000.",
        """
palette = {'A1':'#6B7280','A2':'#15191E','S3-1':'#2563EB','S3-2':'#00B905','S3-L':'#FF5000'}
start = min(b.entry_ts.min() for b in books.values() if len(b))
end = max(b.label_ts.max() for b in books.values() if len(b))
fig,(a,b) = plt.subplots(2,1,figsize=(10,5.6),height_ratios=[2,1],sharex=True,layout='constrained')
for s,color in palette.items():
    book_s = books[s]
    eq = book_s.groupby('label_ts').equity.last() if len(book_s) else pd.Series(dtype=float)
    eq.loc[start] = dyn['capital']
    eq = eq.sort_index()
    eq.loc[end] = eq.iloc[-1]
    dates = pd.to_datetime(eq.index,unit='s')
    for ax,series in [(a,eq),(b,100*(eq/eq.cummax()-1))]:
        ax.step(dates,series,where='post',label=s,color=color,lw=2.4 if s=='S3-2' else 1.6,
                ls='--' if s in ('A1','S3-1') else '-',zorder=4 if s=='S3-2' else 2)
        ax.grid(axis='y')
a.set_title('Account balance after fees',loc='left')
a.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
a.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1.09))
b.set_title('Drawdown from peak (%)',loc='left')
b.axhline(0,color='#6B7280',lw=.7)
""",env)
    add_analysis(book, "What happened to January through September 2026?",
        """The old export had live KXRT records but no KXRT archive. Its collector stopped on request errors without recording the cause. We paginated Kalshi’s historical markets and retrieved daily bid and ask candles. The Becker archive available for this audit predates most of the gap.

We group films by their last settlement in UTC. A film needs a usable score, an in-window quote and a passing festival screen to reach the replay. It still needs a qualifying signal to trade. The comparison on the right includes the full history and the October archive. New settlements also change subsequent training and sizing.""",
        """
audit = dyn['coverage']
months = pd.DataFrame(audit['months']).set_index('month')
old = pd.DataFrame(audit['before_results']).set_index('strategy')
print(f"Original run {audit['before_run']}    {audit['before_films']} films → {audit['after_films']} films")
print(months.rename(columns={'markets':'contracts','events':'settled','before':'prior','after':'replay','entered':'S3-2'}).to_string())
print('Rule    Prior P&L   New P&L    Change    Prior DD    New DD')
for s,r in scores.iterrows():
    prev = old.loc[s]
    print(f'{s:5} {prev.net_pnl:10,.2f} {r.net_pnl:9,.2f} {r.net_pnl-prev.net_pnl:+9,.2f} {prev.max_dd_pct:10.2f}% {r.max_dd_pct:8.2f}%')
print('Profit change ($) by settlement date')
print('Rule     Jan–Sep 2026   Other dates   Full change')
for s,f in books.items():
    gap = pd.to_datetime(f.label_ts,unit='s',utc=True).dt.strftime('%Y-%m').isin(months.index)
    added = f.loc[gap,'pnl'].sum()
    other = f.loc[~gap,'pnl'].sum()-old.loc[s,'net_pnl']
    print(f'{s:6} {added:+14,.2f} {other:+13,.2f} {added+other:+13,.2f}')
fig,(a,b) = plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
for j,(column,label,c) in enumerate([('events','Settled','#CCD1D9'),('after','In replay','#2563EB'),('entered','S3-2 traded','#00C805')]):
    a.bar([i+(j-1)*.25 for i in range(9)],months[column],width=.24,color=c,label=label)
a.set_xticks(range(9),pd.to_datetime(months.index).strftime('%b'))
a.set_title('Films by settlement month · 2026',loc='left')
for j,(table,label,c) in enumerate([(old,'Before','#ABB1BA'),(scores,'After','#2563EB')]):
    b.bar([i+(j-.5)*.38 for i in range(5)],table.loc[scores.index,'net_pnl'],color=c,width=.36,label=label)
b.set_xticks(range(5),scores.index)
b.set_title('Full sample · profit after fees ($)',loc='left')
b.axhline(0,color='#6B7280',lw=.7)
for ax in (a,b):
    ax.grid(axis='y')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.09),fontsize=9)
""",env)
    add_analysis(book, "When did the first trade happen?",
        "We check each available day from T−14 to T−5. T−14 means 14 days before market close. Missing observations cannot trigger a trade. The bars count films once, even when both strikes fill.",
        """
fig,(a,b) = plt.subplots(1,2,figsize=(10,3.6),width_ratios=(1.45,1),layout='constrained')
days = list(range(14,4,-1))
for j,(s,ledger) in enumerate(books.items()):
    counts = ledger.drop_duplicates('event_id').horizon_days.value_counts() if len(ledger) else {}
    for i,d in enumerate(days):
        n = counts.get(d,0)
        a.add_patch(plt.Rectangle((i-.47,j-.46),.94,.92,color=palette[s],alpha=min(.85,.06+n*.045),lw=0))
        a.text(i,j,str(n) if n else '·',ha='center',va='center',color='white' if n>=13 and s!='S3-2' else '#111827')
a.set(xticks=range(10),xticklabels=days,yticks=range(5),yticklabels=list(books),xlim=(-.5,9.5),ylim=(4.5,-.5),xlabel='Days before close')
a.set_title('Films by first entry day',loc='left')
a.spines[:].set_visible(False)
one = scores.films-scores.dual_films
b.barh(scores.index,one,color='#CCD1D9',label='One strike',height=.62)
b.barh(scores.index,scores.dual_films,left=one,color='#2563EB',label='Two strikes',height=.62)
for j,n in enumerate(scores.films):
    b.text(n+.5,j,str(n),va='center')
b.set_xlim(0,scores.films.max()*1.15)
b.invert_yaxis()
b.set_title('Positions per film',loc='left')
b.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=2,fontsize=9)
""",env)
    add_analysis(book, "What changed with a second strike?",
        "The left panel measures paired profit differences including abstentions. We resample closing weeks 10,000 times. The intervals cover one comparison at a time. Weekly sign-flip tests adjust for five comparisons. Shared capital links results across weeks. The right panel repeats the test at T−7 only and with 1¢ worse fills on the daily entries.",
        """
fig,(a,b) = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
labels = []
for i,x in enumerate(dyn['comparisons']):
    labels.append(x['strategy']+' vs '+x['control'])
    a.hlines(i,*x['ci'],color='#6B7280',lw=2)
    a.scatter(x['mean'],i,color='#008A04' if x['mean']>=0 else '#FF5000',zorder=3,s=45)
    print(f"{labels[-1]:15} {x['mean']:+7.2f} per film   95% interval [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]   adjusted p {x['p_adj']:.3f}")
a.set_yticks(range(len(labels)),labels)
a.invert_yaxis()
a.axvline(0,color='#6B7280',ls='--',lw=.9)
a.set_title('Change in profit per film ($)',loc='left')
for i,(k,label,c) in enumerate([(None,'Daily','#00C805'),('t7','T−7 only','#2563EB'),('slip1','Daily +1¢ cost','#6B7280')]):
    values = [dyn['sensitivity'][s][k]['net_pnl'] if k else scores.loc[s,'net_pnl'] for s in scores.index]
    b.bar([j+.24*(i-1) for j in range(5)],values,color=c,width=.23,label=label)
b.set_xticks(range(5),scores.index)
b.axhline(0,color='#6B7280',lw=.7)
b.set_title('Net profit after fees ($)',loc='left')
b.legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.1))
b.grid(axis='y')
""",env)
    add_analysis(book, "How closely can we reconstruct the live scan?",
        """The original live scanner checks Rotten Tomatoes before entry. No historical scan has a verified review count. We use retrospective festival flags and a shift of less than eight points from the first observed implied score as a proxy. This can admit films with published reviews. Requiring direct verification would leave no trades.

The reconstruction refits the 60% CatBoost and 40% Ridge film forecast on prior settlements, then calibrates market prices with the film forecast and price drift. It omits unverifiable hype and accepts dated revisions only after the cutoff day. We assume the historical closing schedule was known and that all orders filled. The T−7 comparison keeps the shift check. Earlier fixed-date A omitted it.""",
        """
print('Eligible daily observations, before price and edge checks')
print('Days     Films seen    Proxy pass    Cold starts')
for d in days:
    x = coverage['days'].get(str(d),dict(scans=0,proxy_pass=0,cold=0))
    print(f"{d:4} {x['scans']:14} {x['proxy_pass']:13} {x['cold']:14}")
print('Average quote age %.1f hours' % coverage['quote_age_hours']['mean'])
print('Net profit by settlement year ($)')
yearly = pd.DataFrame({s:f.groupby(pd.to_datetime(f.label_ts,unit='s').dt.year).pnl.sum()
                       for s,f in books.items() if len(f)})
print(yearly.round(2).to_string())
""",env)
    names = iter(["equity","coverage","entries","comparisons"])
    for cell in book.cells[first:]:
        for o in cell.get("outputs",[]):
            png = o.get("data",{}).get("image/png")
            if png:
                Path("assets",f"dynamic_{next(names)}.png").write_bytes(base64.b64decode(png))
