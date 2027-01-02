"""Final, matched-sample sections for the RT reader. All inputs are saved summaries."""
import json
from pathlib import Path

SETUP = """
import hashlib, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
def final_data(name):
    return json.loads(Path('data/rt_final_'+name+'.json').read_bytes())
final=final_data('tearsheets')
account=final_data('accounts')
null=final_data('shuffle')
assert account['run_id']==final['accounts']
assert null['panel_sha256']==account['panel_sha256']==final['panel_sha256']
assert hashlib.sha256(Path('data/rt_final_shuffle.json').read_bytes()).hexdigest()==final['shuffle_sha256']
print('Repaired archive ·',final['run_id'],'·',final['films'],'films ·',final['weeks'],'closing weeks')
labels=['A2 control','A2 protected','S3 fixed','S3 3%','S3 6%']
blue,green,grey,red='#2563EB','#008849','#677383','#E24920'
palette=[grey,green,'#90AADC',blue,red]
keys=['A2','A2-Protected','S3-Fixed','S3-NO','S3-NO-6']
records=[account['results'][k] for k in keys]
"""
SHUFFLE = """
fig,axes=plt.subplots(1,2,figsize=(10.4,3.4),gridspec_kw={'width_ratios':[1.3,1]})
ax=axes[0]
ax.hist(null['profits'],bins=28,color='#B9C9DA',edgecolor='white')
ax.axvline(null['actual']['pnl'],lw=2,color=blue,label='S3 3%')
ax.axvline(null['pnl']['median'],lw=1.5,color=grey,ls='--',label='Shuffle median')
ax.legend()
ax.set_xlabel('Simulated profit ($)')
ax.set_title('999 replays with swapped film forecasts',fontsize=11)
ax=axes[1]
vals=[null['midpoint_brier'],null['actual']['brier'],null['no_film']['brier']]
for i,v in enumerate(vals):
    ax.scatter(v,i,s=60,color=[grey,blue,green][i])
    ax.annotate(format(v,'.5f'),(v,i),xytext=(9,0),textcoords='offset points',va='center')
ax.set_yticks(range(3),['Midpoint','S3','No film signal'])
ax.set_xlim(.1459,.14735)
ax.set_ylim(-.5,2.5)
ax.invert_yaxis()
ax.set_title('Probability error · lower is better',fontsize=11)
ax.grid(axis='x')
fig.tight_layout()
print('Median profit and middle 95% of shuffled results',null['pnl'])
print('Refit without the film input',null['no_film'])
"""
SELECTION = """
fig,axes=plt.subplots(1,2,figsize=(10,3.1))
for ax,metric,title in zip(axes,['net_pnl','win_rate_pct'],['Profit ($)','Winning films (%)']):
    v=[r[metric] for r in records[:4]]
    bars=ax.bar(range(4),v,color=palette[:4],width=.64)
    ax.bar_label(bars,labels=[format(x,',.0f' if metric=='net_pnl' else '.1f') for x in v],padding=3)
    ax.set_xticks(range(4),labels[:4],fontsize=9)
    ax.set_title(title)
    ax.margins(y=.2)
    ax.grid(axis='y')
fig.tight_layout()
print('Paired estimates per eligible film. Net is the total change in dollars.')
print(pd.DataFrame(final['paired']).T[['net','delta','ci','holm']].to_string())
"""
STRESS = """
cases={'cap100':'100 per order','active100':'100 + activity','slip2':'Worse prices','clean':'Clean dates',
       'spread4':'Spread ≤4¢','spread8':'Spread ≤8¢','price40_90':'40–90¢','price30_95':'30–95¢',
       'one_strike':'One strike','three_strikes':'Three strikes','fresh12':'12 hours','fresh6':'6 hours'}
d=pd.DataFrame([r['scenarios'] for r in records],index=labels).T.loc[list(cases)]
print(d.rename(index=cases).round(2).to_string())
fig,axes=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
for ax,key in zip(axes,['slip2','cap100','active100']):
    v=d.loc[key].to_numpy()
    bars=ax.barh(range(5),v,color=palette,height=.56)
    ax.bar_label(bars,labels=[format(x,',.0f') for x in v],padding=4,fontsize=9)
    ax.set_xlim(0,max(v)*1.32)
    ax.set_title(cases[key],fontsize=11)
    ax.set_xlabel('Net profit ($)')
    ax.grid(axis='x')
axes[0].set_yticks(range(5),labels)
axes[0].invert_yaxis()
fig.tight_layout()
"""
EQUITY = """
dates=pd.to_datetime(account['dates'])
fig,axes=plt.subplots(2,1,figsize=(11,5.2),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for i,(label,row,c) in enumerate(zip(labels,records,palette)):
    v=np.array(row['nav'])
    for ax,y in zip(axes,[v,100*(v/np.maximum.accumulate(np.maximum(v,10000))-1)]):
        ax.plot(dates,y,color=c,label=label,lw=1.5,ls='--' if i==2 else '-')
axes[0].legend(ncol=5,loc='upper left',fontsize=9)
axes[0].set_ylabel('Equity ($)')
axes[1].set_ylabel('Drawdown (%)')
for ax in axes:
    ax.grid(axis='y')
    ax.margins(x=.005)
fig.tight_layout()
stats=pd.DataFrame({label:final['rows'][k] for k,label in zip(keys,labels)})
print(stats.drop(index=["weekly_ci","trough"]).astype(float).round(2).to_string())
"""
YEARS = """
fig,axes=plt.subplots(1,2,figsize=(11,3.4))
for i,k in enumerate(keys):
    r=final['rows'][k]
    axes[0].bar(np.arange(3)+.16*(i-2),[r[y] for y in ('2024','2025','2026')],width=.15,color=palette[i],label=labels[i])
    axes[1].hlines(i,*r['weekly_ci'],color=palette[i],lw=2)
    axes[1].scatter(r['net_pnl']/final['films'],i,color=palette[i],s=35)
axes[0].set_xticks(range(3),['2024*','2025','2026*'])
axes[0].axhline(0,color=grey,lw=1)
axes[0].set_title('Calendar return (%) · *partial year',fontsize=11)
axes[1].axvline(0,color=grey,lw=1)
axes[1].set_yticks(range(5),labels)
axes[1].invert_yaxis()
axes[1].set_title('Profit per eligible film ($) · 95% interval',fontsize=11)
fig.tight_layout()
for k,label in zip(keys,labels):
    print(label, 'after removing three best film contributions',final['rows'][k]['without_best_three'])
"""

def attach(book,phase,add):
    if phase not in ("0","1–2","2b","3","6"):
        return
    first=1+sum(c.source.startswith("## ") for c in book.cells)
    chapters=[] if phase not in ("2b","6") else list(book.metadata["chapters"])
    topics={"0":["YES bias","After costs"],"1–2":["Shuffle test"],"2b":["Recalibration"],
            "3":["Trade selection","Stress tests"],"6":["Final tearsheet","Annual results","YES vs NO","2025 losses"]}[phase]
    note={"0":"Check the repaired sample and trading costs","1–2":"Check whether the forecast identifies the right movie",
          "2b":"Trace the calibration change","3":"Compare the five rules on repaired quotes",
          "6":"Start with the five-account tearsheet, then compare trading both sides"}[phase]
    book.cells[0].source+=f"\n\n**Final validation · sections {first}–{first+len(topics)-1}.** {note}. Earlier results use other samples or rules." if len(topics)>1 else f"\n\n**Final validation · section {first}.** {note}."
    ns={}
    def panel(heading,note,code):
        i=len(ns.get('_sections',[]))
        chapters.append([first+i,topics[i]])
        ns.setdefault('_sections',[]).append(heading)
        if phase=="6" and i==0:
            rows=json.loads(Path("data/rt_final_tearsheets.json").read_bytes())["rows"]
            table=["| Strategy | Profit | CAGR | Sharpe | Sortino | Calmar | Drawdown | Films |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for k,v in rows.items():
                table.append(f"| {k} | ${v['net_pnl']:,.0f} | {v['cagr_pct']:.1f}% | {v['sharpe']:.2f} | {v['sortino']:.2f} | {v['calmar']:.2f} | {v['max_dd_pct']:.1f}% | {v['films']} |")
            note+="\n\n"+"\n".join(table)
        add(book,heading,note,code,ns)
        book.cells[-1].metadata["ml_comparison"]=True
    if phase=="0":
        from rt_final_bias_panels import append
        append(panel)
    if phase=="1–2":
        panel("Does the model match the right movie?",
              """Keep prices, outcomes and the fitted probability conversion in place. Swap complete score histories between films with the same closing year, available scan days and first market estimate in the same 20-point band. This breaks the movie match while keeping strikes together. Of 119 films, 112 could exchange forecasts. This is a historical diagnostic only.

The real S3 account earned $3,793. The typical shuffled result was $3,326 and about 28% did at least as well as S3. Removing the film signal and refitting the converter left $791. The latter test changes the trading rule. It cannot establish whether S3 knew which film would outperform.

Brier is the average squared probability error. Average strikes within each scan, then days within each movie. The raw midpoint narrowly beat S3 on this measure.""",SETUP+SHUFFLE)
    if phase=="2b":
        from rt_final_cal_panels import append
        append(panel)
    if phase=="3":
        panel("Which change affected profit?",
              """The control buys up to two NO strikes nearest 50¢. A2 Protected adds a stop after a 60% loss and sells at the next available positive bid. S3 fixed uses that stop and the same 3% film budget, but ranks contracts by expected return and requires a 3¢ edge after fees. S3 3% keeps those selections and sizes with half Kelly. This last step changes quantities on only 25 of 137 orders.

The stop added $656. S3 selection then cost $2,106. Skipping 31 films saved $861, while different trades and subsequent sizing on common films cost $2,968. S3 entered 22 of those films on a different day. Its higher win rate came with fewer trades. Half Kelly cost another $32.

The paired tests include skips as zero. Each closing week gets a common random sign in 19,999 trials. Holm adjustment covers the four comparisons, including the higher cap. Only the small sizing difference cleared 5%. Compounding links later differences to earlier orders, so treat that test as descriptive.""",SETUP+SELECTION)
        panel("How much depends on execution?",
              """The left chart charges an extra 2¢ at entry and deducts 1¢ on stop sales. We keep signals and trigger times fixed and resize orders after fees. The middle chart limits each order to 100 contracts. The right chart also requires at least 100 contracts traded in the previous daily candle.

With the order cap all three S3 replays earned $1,025. Daily volume cannot tell us how many contracts were offered at one price. The six-hour quote limit left no trades because of the candle schedule. The table also tests alternate price bands, spreads, strike counts and schedule exclusions.""",STRESS)
    if phase=="6":
        panel("Five ways to buy NO on the repaired archive",
              """Each simulation starts with $10,000 and looks for the first qualifying entry from 14 to five days before close. Keep NO prices between 35¢ and 92¢, spreads at most 6¢ and at most two strikes. S3 uses the original 60% CatBoost and 40% Ridge forecast. It learns the probability conversion from settled T−7 examples. The T−21 and T−30 feature backfills stay out of this comparison.

A2 control holds to settlement. The other four use the same downside stop. S3 fixed is a research control. The two 3% S3 curves nearly overlap. Moving the cap to 6% increased profit and drawdown. Daily balances include open positions at midpoint, fees and idle days. Sharpe uses daily returns, a zero cash rate and 365.25 days per year. These simulations assume full fills. The paper accounts retain their original settings.""",SETUP+EQUITY)
        panel("How dependent are we on 2026?",
              """All five lost money in 2025. Most of the gains came in 2026. The first and last years cover only part of each year. All years have informed strategy development.

The intervals use 10,000 paired resamples of 82 closing weeks. Each film counts once, including skips. They hold realized position sizes fixed and do not account for the many rules previously tested. The three-best-film check subtracts their contributions without resizing later trades. Use the paper accounts to check how the rules perform on new movies.""",YEARS)
        from rt_ev_panels import append
        append(panel)
    if len(ns["_sections"])!=len(topics):
        raise ValueError("Final section count changed")
    book.metadata["chapters"]=chapters[-len(topics):]+chapters[:-len(topics)]
    book.metadata["final_validation"]=json.loads(Path("data/rt_final_tearsheets.json").read_bytes())["run_id"]

