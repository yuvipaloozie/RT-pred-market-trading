"""Matched risk and calibration panels for Notebook 6."""
import base64
from pathlib import Path


def add_risk(book, add_analysis):
    env = {}

    def panel(key, heading, note, code):
        add_analysis(book, heading, note, code, env)
        png = book.cells[-1].outputs[-1].data["image/png"]
        Path(f"assets/risk_{key}.png").write_bytes(base64.b64decode(png))

    panel("calibration","How often did confident forecasts win?",
        """A 75% forecast should win about three times in four. That describes the chance of winning. Expected value (EV) also accounts for the ask and fees. We score the first qualifying quote for each strike on each side. Each strike gets one vote, even if the portfolio skips it.

At the original 3¢ minimum, compare predicted and observed win rates. Lower Brier scores mean smaller squared probability errors. The market forecast uses the midpoint. Resampling whole films keeps related strikes together. Only five films qualified on YES. Both sides won less often than predicted, but both uncertainty intervals include a zero gap. Empty bins have no qualifying quotes.""",
        """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0,str(root/'scripts'))
from read_risk import load
risk = load(root)
print('Matched risk study', risk['run_id'])
study = risk['calibration']
scores = pd.DataFrame(study['calibration'])
bins = pd.DataFrame(study['confidence'])
names = ['A2','S3-NO','S3-2']
colors = ['#00A746','#2563EB','#64748B']
for r in scores.query('ev_cents == 3').itertuples():
    print(f'{r.side}  {r.films} films, {r.n} strikes   Brier model {r.brier:.4f} / market {r.market_brier:.4f}')
    print('Actual minus predicted (pp)', round(r.gap_pp,1), '  95% interval', np.round(r.gap_ci95,1))
    print('Brier difference, 95% interval',np.round(r.brier_delta_ci95,4))
fig,axes = plt.subplots(1,2,figsize=(10,3.3),sharey=True)
for ax,side in zip(axes,['YES','NO']):
    b = bins[bins.side==side]
    x = np.arange(len(b))
    ax.bar(x-.17,b.pred_pct,.34,color=colors[1],label='Model')
    ax.bar(x+.17,b.actual_pct,.34,color=colors[0],label='Observed')
    ax.set_xticks(x,[f'{r.bin}\\n{r.films} films' for r in b.itertuples()])
    ax.set(title=side+' win rate (%)',ylim=(0,102))
axes[0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.3))
""")

    panel("thresholds","Does demanding more edge help?",
        """The left chart gives every qualifying strike equal weight. On the right, each $10,000 account ranks opportunities, sizes orders and pays rounded fees. S3-2 means S3 YES + NO. The chart varies both thresholds together. The table changes only YES, holding NO at 3¢.

A higher threshold can change the first entry date and displace another trade. Check the YES profit separately. At 1 cent on both sides, the two-sided account improved even though its YES trades lost money in total. The thresholds reuse the same history, so the best result needs a new test on future films.""",
        """
ev = pd.DataFrame(study['replays'])
fixed = ev[(ev.strategy=='S3-2') & (ev.no_cents==3)]
print(fixed[['yes_cents','yes_legs','yes_pnl','no_pnl','net_pnl','mid_sharpe','mid_dd_pct']].round(2).to_string(index=False))
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.3))
for side,c in zip(['YES','NO'],['#FF5000',colors[1]]):
    s = scores[(scores.side==side)&(scores.n>0)]
    ax.plot(s.ev_cents,s.real_cents,'o-',color=c,label=side)
    for r in s.itertuples():
        ax.annotate(str(r.films),(r.ev_cents,r.real_cents),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
ax.axhline(0,color='#9CA3AF',lw=1)
ax.set(title='Realized cents per strike · labels count films',ylim=(-18,11))
bx.axhline(ev[ev.strategy=='A2'].return_pct.iloc[0],color=colors[0],label='A2')
for k,c in zip(names[1:],colors[1:]):
    g=ev[(ev.strategy==k)&(ev.yes_cents.isna()|(ev.yes_cents==ev.no_cents))].sort_values('no_cents')
    bx.plot(g.no_cents,g.return_pct,'o-',color=c,label=k)
    print(k, 'equal EV minimum (cents) / account return (%)')
    print(list(zip(g.no_cents.astype(int),g.return_pct.round(2))))
bx.set_title('Account return (%)')
for a in (ax,bx):
    a.set_xticks(study['thresholds'])
    a.set_xlabel('Minimum expected profit after fees (¢)')
    a.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.3))
fig.tight_layout()
""")

    panel("sizing","How much capital was at risk?",
        """The 432 replays change one to three strikes, the fraction of Kelly, the film budget and the total portfolio cap. Kelly sizes a bet from its forecast and payout. A2 uses a flat stake because it has no forecast. All strikes share one film budget. They depend on the same score.

Change one setting at a time below. Defaults are two strikes, 15% Kelly for ML, 3% per film and no borrowing. Two strikes earned the most for all three accounts at the default settings. The portfolio cap limits new orders against unsettled cost. Drawdown and annualized Sharpe use daily midpoints including idle cash.""",
        """
grid = pd.DataFrame(risk['sizing']['rows'])
params = {'strikes':2,'kelly_pct':15,'film_cap_pct':3,'portfolio_cap_pct':100}
fig,axes = plt.subplots(2,2,figsize=(10,6))
for ax,(key,title) in zip(axes.flat,zip(params,['Maximum strikes','Fraction of Kelly (%)','Film budget (%)','Portfolio cap (%)'])):
    sample = grid
    for field,v in params.items():
        if field!=key:
            sample=sample[sample[field].fillna(v)==v]
    for k,c in zip(names,colors):
        g=sample[sample.strategy==k].dropna(subset=[key]).sort_values(key)
        if len(g):
            ax.plot(g[key],g.return_pct,'o-',color=c,label=k)
            ax.set_xticks(g[key])
    ax.set(xlabel=title,ylabel='Return (%)')
    print(title, '  Values by rule in ascending setting order')
    for k,g in sample.dropna(subset=[key]).groupby('strategy'):
        g=g.sort_values(key)
        print(f'{k:6}', list(zip(g[key].astype(int),g.return_pct.round(2),g.max_dd_pct.round(2),g.sharpe.round(2))))
axes[0,0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.3))
fig.suptitle('Each table entry gives setting, return %, drawdown % and Sharpe',y=-.02,fontsize=10)
fig.tight_layout()
""")

    panel("stress","Which results survive the same stress tests?",
        """Each strategy faces the same changes in entry timing, price, spread, fills and costs. Removing the largest winners and restricting the study to common films use hindsight. Both show how much the answer depends on the sample.

The first test flips signs of 28-day profit blocks to check whether profits stand out from zero. The second compares the chosen strikes with random eligible strikes at the same times, sides and budgets. Each family of three tests uses a Holm correction. Only A2 beat shuffled strikes at the 5% level. None cleared the profit sign test after correction. Neither test corrects for searching the full sizing grid.""",
        """
stress = risk['stress']
scenarios = pd.DataFrame({case:{k:d[k]['return_pct'] for k in names} for case,d in stress['scenarios'].items()}).T
print(scenarios.round(2).to_string())
print('Rule    Profit/opportunity ($), 95% range   Adjusted p: sign / shuffle')
for k,d in stress['diagnostics'].items():
    print(f"{k:7} {d['mean_per_opportunity']:6.2f}   {np.round(d['ci95'],2)}    {d['p_holm']:.3f} / {d['random_p_holm']:.3f}")
fig,ax=plt.subplots(figsize=(9,4.6))
cases=['base','slip_2c','depth_100_slip_5c','window_10_5','price_45_75','matched','drop_best_5']
scenarios.loc[cases].iloc[::-1].plot.barh(ax=ax,color=colors,width=.8)
ax.set_yticklabels(['Drop top five','Common films','45–75¢','T−10 to T−5','100 units + 5¢','2¢ worse','Baseline'])
ax.axvline(0,lw=1,color='#64748B')
ax.set_xlabel('Account return (%)')
ax.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.12))
""")

    panel("fills","Can a larger stake actually fill?",
        """At two strikes, compare 3%, 5% and 10% film budgets. The left panel shows the downside at full fills. The right panel applies worse prices and caps each strike separately. Unfilled cash stays in the account. The caps are stress assumptions, not historical measurements of order-book depth.

Bigger bets magnify gains and losses when there is enough depth. Once the available contracts run out, a larger budget adds little.""",
        """
fills=pd.DataFrame(risk['fills']['rows'])
standard=fills[fills.kelly_pct.fillna(15)==15]
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.3))
for k,c in zip(names,colors):
    g=standard[(standard.strategy==k)&(standard.slip==0)].sort_values('film_cap_pct')
    ax.plot(g.film_cap_pct,g.max_dd_pct,'o-',label=k,color=c)
    print(k, 'film cap, peak exposure, return and daily drawdown (%)')
    print(g[['film_cap_pct','peak_exposure_pct','return_pct','max_dd_pct']].round(2).to_string(index=False))
for (depth,slip),label,c in zip([(100000,0),(100000,2),(250,2),(100,5)],['Base','+2¢','250 + 2¢','100 + 5¢'],colors+['#FF5000']):
    g=standard[(standard.strategy=='A2')&(standard.depth==depth)&(standard.slip==slip)].sort_values('film_cap_pct')
    bx.plot(g.film_cap_pct,g.return_pct,'o-',color=c,label=label)
ax.set_title('Daily maximum drawdown (%)')
bx.set_title('A2 return (%) by fill assumption')
for a in (ax,bx):
    a.set_xticks([3,5,10])
    a.set_xlabel('Film budget (%)')
    a.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.42))
fig.tight_layout()
""")
