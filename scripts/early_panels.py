"""The direct pricing experiment opens the beginner's report."""
import base64
import json
from pathlib import Path

import nbformat as nb


def add_early(book, add_analysis):
    study = json.loads(Path("data/early.json").read_text(encoding="utf8"))
    rows = {r["strategy"]: r for r in study["results"]}
    env = {}
    book.metadata["hero_metrics"] = [
        ["Films studied",str(study["opportunities"]),"Both early snapshots"],
        ["A2 balance",f"${rows['A2']['ending_equity']:,.2f}","Simple NO rule"],
        ["Price only",f"${rows['Price']['ending_equity']:,.2f}","Ending balance"],
        ["21 days out",f"${rows['T21']['ending_equity']:,.2f}","Ending balance"]]

    def explain(text):
        book.cells.append(nb.v4.new_markdown_cell(text))

    add_analysis(book,"What do we know before the market scan?",
        """A YES contract pays $1 if the movie scores above a particular threshold, called a strike. A NO contract pays $1 otherwise. We want to know how often YES sells for more than its chances justify.

We saved two views of each movie’s Wikipedia article, as it stood 30 and 21 days before market close. T−30 and T−21 describe the information date. Trading starts later. We measure article and production-section length, editing activity, production problems and the source material. A long article alone tells us little about how good a movie will be.""",
        """
import json, os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
if Path.cwd().name == 'notebooks':
    os.chdir('..')
early = json.loads(Path('data/early.json').read_text(encoding='utf8'))
print('Run',early['run_id'])
for day in ('30','21'):
    c = early['coverage'][day]
    print(f"T−{day}   {c['films']} films   {c['scans']} daily scans with dated information")
m = early['metrics']
print(f"First scored A2 entry   {pd.to_datetime(m['first_ts'],unit='s',utc=True).date()}")
print(f"Training range   {m['min_train']} to {m['max_train']} previously settled films")
""",env)
    explain("Each film has two dated records. Several strikes and daily scans can belong to the same film, so the training process gives each earlier film one vote. The first 20 films follow A2 while we wait for enough results. After that, each forecast can use only earlier settlements. The archive check corrected links to the wrong versions of Nosferatu and I Know What You Did Last Summer for this experiment. The earlier comparisons retain their original inputs.")

    add_analysis(book,"Can we predict the pricing error directly?",
        """Suppose the midpoint between the best offers for YES is 60¢. In a group of similar contracts, YES wins 50% of the time. The average pricing error is then +10¢. A single settlement can only pay $1 or $0, so one film cannot tell us its true probability.

We train a small linear model called Ridge to predict the midpoint minus the payout. Ridge limits how strongly individual features can move the forecast. The price-only model sees the midpoint. T30 and T21 add the five film measures from one date at a time. We test them on the same A2 contracts after the first 20 films. Each movie counts equally even if it has two strikes.""",
        """
scores = pd.DataFrame(m['models']).T
print(f"{m['films']} films and {m['contracts']} A2 forecasts after the initial period")
print(scores.round(4).to_string())
colors = ['#6B7280','#2563EB','#FF5000','#00B905']
labels = ['Market midpoint','Price only','30 days out','21 days out']
fig,(a,b) = plt.subplots(1,2,figsize=(10,3.1),layout='constrained')
for ax,values,title in [(a,scores.brier,'Average squared error · lower is better'),
                        (b,scores.bias*100,'Average YES overestimate (¢)')]:
    bars = ax.barh(labels,values,color=colors,height=.58)
    ax.bar_label(bars,fmt='%.4f' if ax is a else '%+.2f',padding=4,fontsize=9)
    ax.set_xlim(min(0,values.min()*1.4),values.max()*1.32)
    ax.set_title(title,loc='left')
    ax.invert_yaxis()
    ax.grid(axis='x')
""",env)
    explain("The market midpoint overestimated YES by about 9.6¢ on average in these selected trades. The price-only correction came closest to zero. It also had the smallest Brier score, the average squared probability error. Log loss penalizes confident mistakes more heavily. Both error measures favor price alone here.")

    add_analysis(book,"What would $10,000 have earned?",
        """A2 buys up to two NO strikes nearest 50¢ and shares a 3% budget across them. Price, T30 and T21 start with those same daily candidates. After the initial period they require at least 3¢ of predicted profit per contract after crossing the spread and paying the estimated fee. They check again the next day if neither qualifies. S3-NO ranks NO opportunities using a separate probability model and sizes them according to their estimated advantage.

For example, if YES is worth 50¢ according to the forecast, NO is worth 50¢ too. An all-in price of 42¢ leaves an estimated 8¢ gain. That qualifies. A price of 49¢ leaves just 1¢ and fails the rule.""",
        """
summary = pd.DataFrame(early['results']).set_index('strategy')
print('Rule      Films  Orders    Ending ($)    Return     Max fall   vs A2 ($)')
for key,r in summary.iterrows():
    print(f'{key:8} {r.films:6} {r.n_trades:7} {r.ending_equity:13,.2f} {r.return_pct:9.2f}% {r.max_dd_pct:9.2f}% {r.vs_a2:+11,.2f}')
fig,(a,b) = plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained')
palette = ['#00B905','#6B7280','#252C35','#FF5000','#2563EB']
for ax,values,title in [(a,summary.net_pnl,'Profit after fees ($)'),(b,summary.max_dd_pct,'Largest drop from a previous high (%)')]:
    bars = ax.barh(summary.index,values,color=palette,height=.55)
    ax.bar_label(bars,labels=[f'{v:,.0f}' if ax is a else f'{v:.2f}%' for v in values],padding=4)
    ax.set_xlim(0,values.max()*1.3)
    ax.set_title(title,loc='left')
    ax.invert_yaxis()
    ax.grid(axis='x')
""",env)
    explain("A2 earned the most. T21 had the smallest drop in settled account value, but also bought fewer films. The lines of evidence answer different questions. A more accurate probability estimate can still turn away profitable trades. Open positions can lose value between settlements, which these drawdowns cannot show.")

    add_analysis(book,"How much did the first 20 films matter?",
        """The new strategies inherited the same initial trades. Subtract their profit to see what each rule earned while its forecasts were active. The second table compares strategies film by film. A skipped film contributes zero. We repeatedly sample whole closing weeks to see how much the average difference moves. An interval crossing zero means the data allow either rule to lead.""",
        """
for key in ['Price','T30','T21']:
    trades = early['trades'][key]
    initial = sum(t['pnl'] for t in trades if t['predicted_yes'] is None)
    print(f"{key:6}   Initial A2 profit ${initial:,.2f}   Later profit ${summary.loc[key,'net_pnl']-initial:,.2f}")
print('Difference per film ($)       Mean      95% interval      Adjusted p')
for x in early['comparisons']:
    print(f"{x['strategy']:5} minus {x['control']:7}    {x['mean']:+8.2f}    [{x['ci'][0]:+6.2f}, {x['ci'][1]:+6.2f}]        {x['p_adj']:.3f}")
""",env)
    explain("T30 earned little after the initial trades. The adjusted p-value accounts for the seven comparisons in this table. It does not account for every experiment in the project. The intervals describe one comparison at a time. We reused historical films to develop the strategies, so we still need new outcomes. The next section asks a different question. Can we keep A2’s choices and use the forecast only to change the amount at risk?")
    images = [o["data"]["image/png"] for cell in book.cells for o in cell.get("outputs",[])
              if "image/png" in o.get("data",{})]
    for name,png in zip(("accuracy","returns"),images,strict=True):
        Path("assets",f"early_{name}.png").write_bytes(base64.b64decode(png))
