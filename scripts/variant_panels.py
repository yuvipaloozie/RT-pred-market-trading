"""Notebook cells for the controlled NO experiment."""


def add_variants(book, add_analysis):
    env = {}
    add_analysis(book, "Earlier $10,000 study · 100-contract limit",
        "A buys NO nearest 50¢. B requires 3¢ of expected profit after fees. C and D skip trades from A and B when the film forecast values NO below cost. Each account risks up to 3% per film, subject to a 100-contract cap per order.",
        """
from pathlib import Path
import json, os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
if Path.cwd().name == 'notebooks':
    os.chdir('..')
v=json.loads(Path('data/variants.json').read_text(encoding='utf8'))
summary=pd.DataFrame(v['results'])
main=summary.query('horizon==7').set_index('strategy')
print('Seven days to close | Run',v['run_id'])
for s,row in main.iterrows():
    print(f"{s}  ${row.ending_equity:,.2f}  {row.return_pct:+.2f}%  {int(row.wins)}/{int(row.n_trades)} won")
styles=['#00C805','#6B7280','#2563EB','#FF5000']
labels=['A   NO','B   Calibrated','C   NO + veto','D   Calibrated + veto']
fig,ax=plt.subplots(figsize=(9.6,4.4))
start=min(t['entry_ts'] for t in v['trades']['7-A'])
for s,color,label in zip('ABCD',styles,labels):
    trades=v['trades']['7-'+s]
    dates=[start]+[t['label_ts'] for t in trades]
    equity=[v['capital']]+[t['equity'] for t in trades]
    assert equity[-1]==main.loc[s,'ending_equity']
    ax.step(pd.to_datetime(dates,unit='s'),equity,where='post',label=label,lw=2,color=color)
ax.axhline(v['capital'],color='#929aa3',lw=.7)
ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
ax.set_title('Account value after settlement · 100-contract limit',loc='left')
ax.legend(frameon=False,ncol=2)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
""",env)
    add_analysis(book,"What did the veto cost?",
        "Compare C with A and D with B. Skipping a loser saves its loss. Skipping a winner gives up its profit. The intervals resample closing weeks and count a skipped film as zero.",
        """
for s in ['C','D']:
    x=main.loc[s]
    print(f"{s} avoided {int(x.avoided_losses)} losses (${x.loss_saved:,.2f}) and missed {int(x.missed_wins)} wins (${x.profit_missed:,.2f}).")
for item in v['comparisons']:
    if item['horizon']==7:
        print('%s less %s per eligible film   $%+.2f   95%% interval [%+.2f, %+.2f]'%
              (item['strategy'],item['control'],item['mean'],*item['ci']))
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.6))
summary.pivot(index='horizon',columns='strategy',values='return_pct').sort_index(ascending=False).plot.bar(ax=a,color=styles,rot=0)
a.set(xlabel='Days to close',ylabel='Return (%)',title='Same rules at four dates')
a.legend(ncol=4,frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22))
cuts=main.loc[['C','D']]
b.bar(['C vs A','D vs B'],cuts.loss_saved,label='Losses avoided',color=styles[0])
b.bar(['C vs A','D vs B'],-cuts.profit_missed,label='Wins missed',color=styles[-1])
b.axhline(0,color='#343c48',lw=.7)
b.set(title='Effect of skipped trades at T−7',ylabel='Dollars')
b.legend(ncol=2,frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22))
for ax in [a,b]:
    ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
""",env)
    add_analysis(book,"Which assumptions matter?",
        "The earlier veto combines 60% CatBoost and 40% Ridge. It uses settled scores, titles, calendar dates and dated production records available before entry. With fewer than ten training films the veto stays off. The alternative assumes scores were public a year after release. Those dates remain unverified.",
        """
print(v['assumption'])
print('T−7 candidates without a trained veto:',sum(d['model']=='cold_start' for d in v['decisions']['7']))
extra=pd.DataFrame(v['lag365'])
if not extra.empty:
    print('Alternate training sample, T−7 ending equity')
    print(extra.query('horizon==7')[['strategy','ending_equity']].to_string(index=False))
stress=pd.concat([summary,pd.DataFrame(v['stress'])])
print('T−7 net profit in dollars. Depth is contracts per order. Slip is adverse cents.')
print(stress.query('horizon==7').pivot(index=['depth','slip'],columns='strategy',values='net_pnl').round(2).to_string())
""",env)
