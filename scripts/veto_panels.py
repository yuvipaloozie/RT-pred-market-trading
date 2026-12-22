"""The advisory film forecast and the original NO benchmark."""
import json
from pathlib import Path


def add_veto(book, add_analysis):
    env = {}
    data = json.loads(Path("data/veto.json").read_text(encoding="utf8"))
    rows = {r["strategy"]: r for r in data["results"] if r["horizon"] == 7}
    base, gate = rows["A"], rows["V20"]
    add_analysis(book, "How much disagreement warrants a veto?",
        "A buys NO seven days before close and risks up to 3% per film. The model can only skip that trade. For example, if NO costs 52¢ with fees, the 20¢ rule skips when the model values NO below 32¢. Missing forecasts pass. We assume the full order fills at the quoted price. The candles cannot tell us how a series of smaller orders would fill.",
        """
import json, os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
if Path.cwd().name == 'notebooks':
    os.chdir('..')
veto = json.loads(Path('data/veto.json').read_text(encoding='utf8'))
results = pd.DataFrame(veto['results'])
seven = results.query('horizon == 7').set_index('strategy')
print('Run', veto['run_id'], '|', int(seven.loc['A','opportunities']), 'films at seven days')
print('Rule   Trades      Balance    vs A ($)   Drawdown   Wins missed   Losses avoided')
for name,r in seven.iterrows():
    diff = r.net_pnl - seven.loc['A','net_pnl']
    print(f'{name:5} {r.n_trades:7.0f}   ${r.ending_equity:10,.2f} {diff:10,.2f} {r.max_dd_pct:9.2f}% {r.missed_wins:12.0f} {r.avoided_losses:16.0f}')
green,blue,grey,red = '#00C805','#2563EB','#6B7280','#FF5000'
fig,(a,b) = plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
start = min(t['entry_ts'] for t in veto['trades']['7-A'])
for key,label,color in [('A','A',green),('V20','20¢ veto',blue)]:
    trades = veto['trades']['7-'+key]
    dates = pd.to_datetime([start]+[t['label_ts'] for t in trades],unit='s',utc=True)
    a.step(dates,[veto['capital']]+[t['equity'] for t in trades],where='post',label=label,color=color,lw=2)
a.set_title('Balance at settlement',loc='left')
a.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
a.tick_params(axis='x',rotation=30,labelsize=8)
a.legend()
cuts = seven.drop('A')
labels = [str(k)+'¢' for k in veto['thresholds']]
b.bar(labels,cuts.loss_saved,color=green,label='Losses avoided',width=.6)
b.bar(labels,-cuts.profit_missed,color=red,label='Wins missed',width=.6)
b.axhline(0,color=grey,lw=.7)
b.set_title('Skipped trades at A’s original size ($)',loc='left')
b.legend(ncol=2,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.26))
for axis in (a,b):
    axis.grid(axis='y')
""",env)
    resize = gate["net_pnl"]-base["net_pnl"]-gate["loss_saved"]+gate["profit_missed"]
    add_analysis(book, "Does the result hold at other entry dates?",
        f"At seven days the 20¢ rule saved ${gate['loss_saved']:,.2f} and gave up ${gate['profit_missed']:,.2f}. "
        f"Resizing later trades changed profit by {resize:+,.2f} dollars. "
        "Each interval resamples closing weeks and includes films with no trade. The intervals cover one comparison at a time. The weekly sign-flip test adjusts for all 20 comparisons using Holm’s method. These dates share films, so the four tests of each rule overlap.",
        """
tests = pd.DataFrame(veto['comparisons'])
primary = tests.query('horizon == 7').set_index('strategy')
p = primary.loc['V20']
print(f"20¢ vs A over {p.weeks} weeks   {p['mean']:+.2f} dollars per film   95% interval [{p.ci[0]:+.2f}, {p.ci[1]:+.2f}]")
print(f"Adjusted p = {p.p_adj:.3f}   |   Weekly sign test, adjusted p = {p.sign_p_adj:.3f}")
matrix = results.pivot(index='strategy',columns='horizon',values='net_pnl').loc[seven.index,[14,10,7,5]]
print('Net profit after fees ($)')
print(matrix.to_string(float_format=lambda n: f'{n:,.2f}'))
fig,(a,b) = plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
for i,(name,row) in enumerate(primary.iterrows()):
    color = blue if name=='V20' else grey
    a.hlines(i,*row.ci,color=color,lw=2)
    a.scatter(row['mean'],i,color=color,s=36)
a.set_yticks(range(len(labels)),labels)
a.invert_yaxis()
a.axvline(0,color=grey,ls='--',lw=.9)
a.set_title('Seven days · difference per film ($)',loc='left')
for h,color in zip(matrix.columns,[grey,blue,green,red]):
    b.plot(labels,(matrix[h]-matrix.loc['A',h]).iloc[1:],marker='o',color=color,label=f'{h} days')
b.axhline(0,color=grey,lw=.8)
b.set_title('Total profit relative to A ($)',loc='left')
b.legend(ncol=4,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.26))
a.grid(axis='x')
b.grid(axis='y')
""",env)
    add_analysis(book, "Did the model pick the right trades to skip?",
        "A smaller portfolio can lose less just because it trades less. We randomly skip the same number of trades 2,000 times, keeping every cold start. Each replay sizes later trades from its own balance. This compares trade selection at the same count. Timing and total exposure can still differ.",
        """
import sys, random, duckdb
import numpy as np
sys.path.insert(0, str(Path('src').resolve()))
from rt_quant.backtest.phase6 import replay
selection = {d['ticker']:d for d in veto['decisions']['7']}
frame = duckdb.read_parquet('data/pit_store/phase6_7_pure.parquet').df()
pool = [r for r in frame.itertuples() if r.ticker in selection]
assert len(pool) == len(selection)
scored = sorted(t for t,d in selection.items() if d['model'] != 'cold_start')
rejected = {t for t,d in selection.items() if 20 in d['vetoes']}
def balance(skip):
    stats,_ = replay([r for r in pool if r.ticker not in skip], 'NO', veto['capital'], depth=veto['depth'])
    return stats['ending_equity']
actual = balance(rejected)
assert actual == seven.loc['V20','ending_equity'] and balance(set()) == seven.loc['A','ending_equity']
rng = random.Random(617)
draws = np.array([balance(set(rng.sample(scored,len(rejected)))) for _ in range(2000)])
diffs = [balance(rejected | {t}) - balance({t}) for t in selection]
print(f"20¢ veto beat {100*np.mean(draws < actual):.1f}% of random selections. Median random balance ${np.median(draws):,.2f}.")
print(f"Remove one film at a time, holding forecasts fixed. Difference vs A ($)   {min(diffs):+,.2f} to {max(diffs):+,.2f}")
fig,ax = plt.subplots(figsize=(9.6,2.9),layout='constrained')
ax.hist(draws,bins=32,color='#D1D5DB',edgecolor='white',label='Random skips')
ax.axvline(actual,color=blue,lw=2,label='20¢ veto')
ax.axvline(seven.loc['A','ending_equity'],color=green,lw=2,label='A · all trades')
ax.xaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
ax.set(xlabel='Ending balance',ylabel='Replays')
ax.legend()
""",env)

