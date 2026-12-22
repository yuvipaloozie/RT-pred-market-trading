"""Compare the original film fade, A and size-only overlays."""


def add_sizing(book, add_analysis):
    env = {}
    add_analysis(book, "Earlier tests at fixed dates · What did the original fade buy?",
        "Phase 0 split $1 per film across qualifying NO strikes. Phase 3’s blind fade risked 3% on the single YES midpoint nearest 50¢ within 30–70¢. The later S3-Pure model could buy either side using fractional Kelly. A was a separate comparison. It buys one NO priced 35–92¢ nearest 50¢ with a spread up to 6¢. We replay the old rules on today’s corrected seven-day sample.",
        """
import os, sys, json, duckdb
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
if Path.cwd().name == 'notebooks':
    os.chdir('..')
sys.path[:0] = [str(Path(p).resolve()) for p in ('src','scripts')]
from sizing_study import replay_sized
from rt_quant.backtest.friction import kalshi_taker_fee
size = json.loads(Path('data/sizing.json').read_text(encoding='utf8'))
print('Sizing run',size['run_id'])
quotes = duckdb.read_parquet('data/pit_store/phase6_7_pure.parquet').df()
quotes['cost'] = (1-quotes.yes_bid).clip(.01,.99)
quotes['fee'] = quotes.cost.map(kalshi_taker_fee)
quotes['pay'] = 1-quotes.outcome_yes
quotes['unit'] = (quotes.pay-quotes.cost-quotes.fee)/quotes.cost
for low,high in [(.05,.95),(.30,.70)]:
    band = quotes[quotes.mid_price.between(low,high)].copy()
    movie = band.groupby('event_id').unit.mean()
    print(f'Phase 0   {low:.0%}–{high:.0%}    {len(movie)} films    {len(band)} strikes    {movie.mean():+.2%} mean film ROI')
band['distance'] = (band.mid_price-.5).abs()
blind = band.sort_values(['distance','strike']).drop_duplicates('event_id')
a = quotes[quotes.ticker.isin([t['ticker'] for t in size['trades']['7-A']])]
common = blind.merge(a,on='event_id')
print(f'{len(common)} shared films, {(common.ticker_x==common.ticker_y).sum()} identical strikes')
print('Selection     Films      Legacy balance     Settlement replay')
tight = blind[blind.yes_ask-blind.yes_bid <= .060001]
for label,picks in [('Phase 3',blind),('Plus 6¢',tight),('A',a)]:
    old = 10000*(1+.03*(picks.pay/(picks.cost+picks.fee)-1)).prod()
    orders = {e:{'fractions':{'A':.03},'gap_cents':None} for e in picks.event_id}
    stats,_ = replay_sized(list(picks.itertuples()),orders,'A')
    print(f"{label:10} {len(picks):8}     ${old:12,.2f}     ${stats['ending_equity']:12,.2f}")
assert stats['ending_equity']==size['trades']['7-A'][-1]['equity']
print('Plus 6¢ drops Phase 3 picks with spreads above 6¢, without replacing them.')
print('Legacy balances use fractional contracts and immediate reinvestment.')
print('The replay rounds order fees and locks cash until settlement.')
""",env)
    add_analysis(book, "How much should we risk per film?",
        "A risks 3%. When the cost of NO including fees exceeds the film forecast by more than 20¢, Light cuts risk to 2.25% and Half to 1.5%. Steps cuts to 2.25% above 10¢ and 1.5% above 30¢. With no forecast, all use 3%. Every account holds to settlement.",
        """
names = ['A','Light','Half','Steps']
colors = ['#00C805','#6B7280','#FF5000','#2563EB']
summary = pd.DataFrame(size['results'])
seven = summary.query('horizon == 7').set_index('strategy')
print('Rule     Trades   Reduced   Avg risk   Profit ($)   Drawdown   Peak locked ($)')
fig,(left,right) = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
for name,color in zip(names,colors):
    r = seven.loc[name]
    print(f'{name:6} {r.n_trades:8} {r.reduced:9} {r.mean_fraction:10.2%} {r.net_pnl:12,.2f} {r.max_dd_pct:9.2f}% {r.peak_locked:16,.2f}')
    ledger = pd.DataFrame(size['trades']['7-'+name])
    curve = ledger.groupby('label_ts').equity.last()
    curve.loc[ledger.entry_ts.min()] = size['capital']
    curve = curve.sort_index()
    dates = pd.to_datetime(curve.index,unit='s')
    left.step(dates,curve,where='post',color=color,label=name)
    right.step(dates,100*(curve/curve.cummax()-1),where='post',color=color)
left.set_title('Balance at settlement',loc='left')
left.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
left.legend(ncol=2,fontsize=8)
right.set_title('Drawdown from peak (%)',loc='left')
for ax in (left,right):
    ax.grid(axis='y')
    ax.tick_params(axis='x',rotation=30,labelsize=8)
""",env)
    add_analysis(book, "Did the model help beyond betting less?",
        "For each rule, the flat comparison risks that rule’s average percentage on every trade. We calculate it after the replay, so it only helps explain performance. The intervals resample closing weeks and include films with no trade. We adjust the weekly sign-flip tests across 24 comparisons. The same films recur at different dates.",
        """
profits = summary.pivot(index='strategy',columns='horizon',values='net_pnl')[[14,10,7,5]]
print('Net profit ($) by days to close')
print(profits.loc[names].to_string(float_format=lambda x:f'{x:,.2f}'))
print('Seven days   vs A ($)   vs flat ($)   95% interval per film vs flat   Adjusted p')
checks = pd.DataFrame(size['comparisons'])
fig,ax = plt.subplots(figsize=(9.6,2.7),layout='constrained')
for i,name in enumerate(names[1:]):
    flat = 'Flat'+name
    test = checks[(checks.horizon==7)&(checks.control==flat)].iloc[0]
    gap = profits.loc[name]-profits.loc[flat]
    print(f"{name:9} {profits.loc[name,7]-profits.loc['A',7]:10,.2f} {gap[7]:13,.2f}       [{test.ci[0]:+.2f}, {test.ci[1]:+.2f}]                {test.p_adj:.3f}")
    ax.bar([j+.24*(i-1) for j in range(4)],gap,width=.23,color=colors[i+1],label=name)
ax.set_xticks(range(4),[f'{d} days' for d in profits.columns])
ax.axhline(0,color='#6B7280',lw=.8)
ax.set_title('Extra profit from changing size instead of using the average ($)',loc='left')
ax.grid(axis='y')
ax.legend(ncol=3,fontsize=8,loc='upper right')
""",env)

