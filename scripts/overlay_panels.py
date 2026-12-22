"""A2 decision study. Publish the very same PNGs as the executed notebook."""
import base64
import json
from pathlib import Path


def add_overlays(book, add_analysis):
    env = {}
    study = json.loads(Path("data/overlays.json").read_text(encoding="utf8"))
    first = len(book.cells)
    audit = study["metrics"]["audit"]["selected"]
    warm = study["metrics"]["warm"]
    add_analysis(book, "Four ways to use the forecast",
        """A2 buys up to two NO strikes nearest 50¢ and divides 3% of settled equity equally between them. A 20¢ disagreement means the purchase price with fees exceeds the model’s NO valuation by 20¢. We cut only the affected strike. Unused cash stays in the account. Before the first film fit, A2 keeps its usual size.

| Rule | Change from plain A2 |
|---|---|
| Light | Cut that strike by 25% above 20¢ of disagreement |
| Half | Cut by 50% above 20¢ |
| Steps | Cut by 25% above 10¢ and by 50% above 30¢ |
| S3-NO | Choose up to two NO strikes by expected return. Require a 3¢ net edge and size at 15% Kelly, capped at 3% per film |
| S3-2 | Original S3 comparison, which can also buy YES |

The three sizing rules keep the same A2 entries. S3-NO looks for its first qualifying NO opportunity independently.""",
        """
import os, json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
if Path.cwd().name == 'notebooks':
    os.chdir('..')
ov = json.loads(Path('data/overlays.json').read_text(encoding='utf8'))
perf = pd.DataFrame(ov['results']).set_index('strategy')
print('Run',ov['run_id'],'·',ov['opportunities'],'films available')
print('Rule    Films  Orders  Cuts   Balance ($)    vs A2 ($)    Return   Drawdown')
for name,r in perf.iterrows():
    print(f'{name:7} {r.films:5} {r.n_trades:7} {r.reduced:5} {r.ending_equity:13,.2f} {r.vs_a2:+12,.2f} {r.return_pct:8.2f}% {r.max_dd_pct:9.2f}%')
fig,(a,b) = plt.subplots(1,2,figsize=(10.5,3.6),layout='constrained')
palette = ['#00C805','#8D99AE','#475569','#2563EB','#FF5000','#CAD0D8']
for ax,field,title in [(a,'net_pnl','Net profit after fees ($)'),(b,'max_dd_pct','Largest drop at settlement (%)')]:
    bars = ax.barh(perf.index,perf[field],color=palette,height=.62)
    ax.bar_label(bars,labels=[f'{x:,.0f}' if field=='net_pnl' else f'{x:.2f}%' for x in perf[field]],padding=4,fontsize=9)
    ax.set_xlim(0,perf[field].max()*1.26)
    ax.invert_yaxis()
    ax.grid(axis='x')
    ax.set_title(title,loc='left')
""",env)
    add_analysis(book, "Did the model know when to bet less?",
        "We also give every A2 film the same risk percentage, using each overlay’s average target after the fact. This separates timing from simply holding more cash. These controls are diagnostics. The intervals resample closing weeks, including films with no trades. The weekly sign-flip tests adjust for nine comparisons. The same history informed our earlier research.",
        """
print('Rule    Avg risk    vs flat ($)   95% interval per film ($)    Adjusted p')
for name in ('Light','Half','Steps'):
    row = perf.loc[name]
    x = next(x for x in ov['comparisons'] if x['control']=='Flat'+name)
    print(f"{name:6} {row.mean_target_pct:8.2f}% {row.vs_flat:+14,.2f}     [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]             {x['p_adj']:.3f}")
print('S3-NO profit with price and drift alone     ${:,.2f}'.format(ov['controls']['S3-price']['net_pnl']))
print('S3-NO profit including the film forecast    ${:,.2f}'.format(perf.loc['S3-NO','net_pnl']))
print('Net profit by settlement year ($)')
print(pd.DataFrame(perf.pnl_by_year.to_dict()).round(2).to_string())
""",env)
    add_analysis(book, "What did the models learn?",
        f"Each prediction uses only previously settled labels. Each entry horizon has its own film model. Training starts at ten films and repeats after six more settlements. At A2 entries, fitted models used {audit['film_training_events']['min']} to {audit['film_training_events']['max']} films. We set aside {audit['film_cold']} films without a trained film model for the forecast comparison. A film can become training data after it settles. There is no untouched final test set.\n\n"
        "CatBoost (60%) and Ridge (40%) estimate a distribution of final scores from titles, dates and available production and revision records. S3 uses a logistic model to adjust the market forecast with price changes and the gap between film and market score estimates. Its training uses settled T−7 contracts. We refit it without the film signal to measure that signal’s contribution.\n\n"
        "Each film gets equal weight across its A2 strikes. Lower Brier and log loss mean more accurate probabilities. AUC measures how well a model ranks YES winners above losers. A positive bias means the model overestimates YES.",
        """
m = ov['metrics']['warm']
print(m['films'],'films with a trained prior ·',m['contracts'],'contract forecasts')
names = {'market':'Market midpoint','film':'Film model alone','s3_no_film':'Price + drift','s3':'Full S3'}
quality = pd.DataFrame({label:m['models'][key] for key,label in names.items()}).T
print(quality[['brier','log_loss','auc','bias']].astype(float).round(4).to_string())
g = ov['brier_gain']
print('Brier improvement from film input   %+.4f   95%% interval [%+.4f, %+.4f]' % (g['mean'],*g['ci']))
fig,(a,b) = plt.subplots(1,2,figsize=(10.5,3.6),layout='constrained')
colors = ['#6B7280','#FF5000','#2563EB','#00B905']
bars = a.barh(quality.index,quality.brier.astype(float),color=colors,height=.56)
a.bar_label(bars,fmt='%.4f',padding=4,fontsize=9)
a.set_xlim(0,quality.brier.max()*1.3)
a.invert_yaxis()
a.set_title('Brier score · lower is better',loc='left')
b.plot([0,1],[0,1],ls='--',color='#ADB5BD',lw=1)
for (label,row),color in zip(quality.iterrows(),colors):
    bins = pd.DataFrame(row.reliability)
    b.scatter(bins.predicted,bins.observed,s=bins.contracts*1.6,color=color,alpha=.8,label=label)
b.set(xlim=(-.04,1.04),ylim=(-.04,1.04),xlabel='Forecast probability of YES',ylabel='Share that settled YES')
b.set_title('Calibration · larger dots cover more trades',loc='left')
b.legend(fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.23))
for axis in (a,b):
    axis.grid(alpha=.9)
""",env)
    add_analysis(book, "Why can a weak film forecast still help S3?",
        "The sizing rules take the film forecast at face value. S3 learns how much weight to give the difference between the film and market score estimates. A negative weight lowers the YES probability when the film estimate rises relative to the market, holding the other inputs fixed. The fits share training data, so repeated negative weights do not establish a rule to reverse the forecast.",
        """
import sys, duckdb
sys.path[:0] = [str(Path('scripts').resolve()),str(Path('src').resolve())]
from dynamic_inputs import legacy_fit
panel = duckdb.read_parquet('data/pit_store/overlay_forecasts.parquet').df()
trained = panel[panel.a2_selected & ~panel.film_cold & ~panel.s3_cold].drop_duplicates('event_id')
history = panel[panel.horizon_days == 7]
weights = pd.Series([legacy_fit(history,t)[0][2] for t in trained.entry_ts])
print(f'Negative film-gap coefficient at {(weights < 0).sum()} of {len(weights)} A2 film entries with both models trained.')
print(f'Median coefficient {weights.median():+.3f} per 25 score points.')
availability = ov['metrics']['audit']['selected']
print(f"Dated production data available on {availability['production']} of {availability['films']} films.")
print(f"Recent edit data available on {availability['wiki']} of {availability['films']} films.")
""",env)
    figures = [o["data"]["image/png"] for cell in book.cells[first:] for o in cell.get("outputs",[])
               if "image/png" in o.get("data",{})]
    for name,png in zip(("results","quality"),figures,strict=True):
        Path("assets",f"overlay_{name}.png").write_bytes(base64.b64decode(png))
