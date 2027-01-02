"""Closing exhibits for the downside-only study in Notebook 6."""
import base64
from pathlib import Path


def add_stop_panels(book, add_analysis):
    env = {}

    def panel(key, heading, note, code):
        add_analysis(book, heading, note, code, env)
        png = book.cells[-1].outputs[-1].data["image/png"]
        Path(f"assets/stop_{key}.png").write_bytes(base64.b64decode(png))

    panel("range", "Final check · does the result depend on exactly 60%?",
        """Keep the original entries and let winners settle. Sell only after the bid falls by a set fraction of the purchase price. A 60% decline on a 50¢ contract triggers at 20¢. The next positive daily bid determines the simulated sale. A gap can make the loss much larger.

The left chart shows extra profit relative to settlement. The right chart shows how much drawdown the stop avoided. Above zero is better in both charts. The shaded region covers the settings next to 60%. The stress table limits each exit to 100 contracts and subtracts 2¢ from the bid.""",
        """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0,str(root/'scripts'))
import final_stops, stop_caps, json
stops = final_stops.load(root)
print('Downside study',stops['run_id'])
data = pd.DataFrame(stops['rows'])
checks = pd.DataFrame(stops['diagnostics'])
names = ['A2','S3-NO','S3-2']
colors = ['#00A746','#2563EB','#64748B']
default = data[data.scenario=='base']
print('Total return (%) including settlement')
print(default.pivot(index='stop',columns='strategy',values='return_pct')[names].rename(index={100:'Hold'}).round(2).to_string())
print('60% trigger · sale price decline before fees and daily account drawdown')
print(default[default.stop==60][['strategy','triggered','exit_legs','past_trigger_count','median_drop_pct','max_dd_pct','sharpe']].round(2).to_string(index=False))
print('Extra dollars vs holding under the combined fill stress')
print(data[(data.scenario=='thin') & (data.stop!=100)].pivot(index='stop',columns='strategy',values='delta')[names].round(2).to_string())
print('60% trigger · paired change per film ($), 95% interval and adjusted p across 96 exit comparisons')
for x in checks[checks.stop==60].itertuples():
    print(x.strategy, round(x.mean_delta,2), np.round(x.ci95,2), round(x.p_holm_all,3))
fig,(left,right) = plt.subplots(1,2,figsize=(10,3.5))
for k,c in zip(names,colors):
    g=default[default.strategy==k].set_index('stop').sort_index()
    v=g.drop(100)
    left.plot(v.index,v.delta,'o-',color=c,label=k)
    right.plot(v.index,g.loc[100,'max_dd_pct']-v.max_dd_pct,'o-',color=c)
for a,title in zip((left,right),('Profit vs hold ($)','Drawdown avoided (percentage points)')):
    a.axhline(0,color='#64748B',lw=.9)
    a.axvspan(55,65,color='#64748B',alpha=.08)
    a.set(xticks=v.index,title=title,xlabel='Decline from purchase price (%)')
left.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.32))
fig.tight_layout()
""")

    panel("limits", "Does the stop still help when capital is limited?",
        """Keep the 60% trigger fixed. Each row compares it with holding at the same sizing settings. A2 uses a flat 3% film budget. For the two ML rules, 15%, 25% and 50% describe the fraction of Kelly used before the same 3% film limit. Every account can buy up to two strikes.

The first table checks the original three $10,000 accounts. We ordered tied training examples by film and strike. Four S3-NO quantities changed. The same films and strikes qualified. A six-hour limit on quote age left no trades. Those zeros reflect missing coverage. A2 Protected led with a 100-contract entry limit. It also led after refitting with festival films included or with conflicting schedules excluded. The schedule row below filters entries only. The reading guide compares full refits.

The second table changes only the film cap for S3-NO Protected. The fourth paper account starts with $10,000 and allows up to 6% per film. Half Kelly can allocate less. All five replays assume full fills on the same 138 entries. Raising the cap from 3% to 6% increased the worst drawdown from 9.34% to 17.52% and lowered daily Sharpe slightly. Larger orders may be harder to fill.

The 10% portfolio limit can delay or skip entries. A sale may release room for another film. The 100% limit permits all available cash without borrowing. The charts show how much the stop changed total return and drawdown at each limit.""",
        """
caps=stop_caps.load(root)
print('Portfolio limits',caps['run_id'])
audit=json.loads((root/'data/rt_timing.json').read_bytes())
assert audit['stop_run']==caps['run_id']
print('Entry checks · return % on $10,000, unchanged forecasts and exit rules')
print(pd.DataFrame({case:{name:(row['equity']-10000)/100 for name,row in accounts.items()}
                    for case,accounts in audit['cases'].items()}).T.round(2).to_string())
print('Hours limit the age of the entry quote. The size limit applies per entry.')
sizing=json.loads((root/'data/protected_sizing.json').read_bytes())
assert sizing['stop_run']==caps['run_id'] and sizing['run_id']==stop_caps.fingerprint(sizing)
print('S3-NO Protected · film cap sensitivity on $10,000 · historical simulation')
sweep=pd.DataFrame(sizing['rows']).set_index('film_cap_pct')
print(sweep[['ending_equity','return_pct','max_dd_pct','sharpe','weekly_sharpe','peak_exposure_pct']].round(2).to_string())
print('Portfolio limits · stop versus hold at the original 3% film cap')
accounts=pd.DataFrame(caps['rows'])
accounts['setting']=[x.strategy+(' flat' if pd.isna(x.kelly_pct) else ' '+str(int(x.kelly_pct))+'%') for x in accounts.itertuples()]
keys=['setting','portfolio_cap_pct']
holding=accounts[accounts.rule=='hold'].set_index(keys)
exits=accounts[accounts.rule=='relative60'].set_index(keys)
effects=pd.DataFrame({'Hold %':holding.return_pct,'Stop %':exits.return_pct,'Extra $':exits.delta,
                      'DD saved (pp)':holding.max_dd_pct-exits.max_dd_pct,'Stop Sharpe':exits.sharpe,
                      'Films held':holding.films,'Films with stop':exits.films})
print(effects.round(2).to_string())
fig,axes=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
for a,values,title in zip(axes,[exits.return_pct-holding.return_pct,effects['DD saved (pp)']],
                         ['Extra return (percentage points)','Drawdown avoided (percentage points)']):
    tab=values.unstack('portfolio_cap_pct')[[10,100]].reindex(exits.index.get_level_values(0).unique()[::-1])
    tab.columns=['10% limit','100% limit']
    tab.plot.barh(ax=a,color=colors[:2],width=.75,legend=False)
    a.axvline(0,color='#64748B',lw=.9)
    a.set(title=title,ylabel='')
axes[0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.26))
fig.tight_layout()
""")

    panel("attribution", "Did the model pick better trades or just change the stakes?",
        """Start with A2 Protected. Change only the trade selection to S3-NO, keeping A2’s fixed 3% film budget and equal split. Then apply half Kelly to those same trades. All three replays start at $10,000 and use the same 60% loss trigger, fees and full-fill assumption. S3-NO Fixed is a historical comparison only.""",
        """
import ml_attribution
attr = ml_attribution.load(root)
print("ML attribution", attr["run_id"])
print(pd.DataFrame(attr["rows"]).set_index("label").round(3).to_string())
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 2.6), gridspec_kw={"width_ratios":[1.2, 1]})
values = [attr[k] for k in ("selection","sizing","total")]
left.barh([2,1,0], values, color=["#713EC1","#D93800","#185AC5"], height=.45)
left.set(yticks=[2,1,0], yticklabels=["Selection + timing","Half Kelly","Net change"], xlim=(-105,310),
         title="Change in net profit ($)")
left.axvline(0, color="#667085", lw=.8)
for i, v in enumerate(values):
    left.text(v+(5 if v>=0 else -5),2-i,f"{v:+,.2f}",ha="left" if v>=0 else "right", va="center")
lo, hi = attr["selection_ci95"]
right.axvline(0,color="#667085",lw=.8,ls="--")
right.hlines(0,lo,hi,color="#713EC1",lw=3)
right.scatter(values[0],0,color="#713EC1",zorder=3)
right.set(yticks=[],ylim=(-1,1),xlim=(-3650,3650),title="Selection + timing · 95% interval ($)")
for x in (lo,hi):
    right.text(x,.17,f"{x:+,.0f}",ha="center")
fig.tight_layout()
""")
    book.cells[-1].metadata["inline_note"] = True
    import ml_attribution
    import nbformat as nb
    a = ml_attribution.load(".")
    lo, hi = a["selection_ci95"]
    book.cells.append(nb.v4.new_markdown_cell(
        f"**Selection and timing added ${a['selection']:,.2f}.** Skipping {a['skipped_films']} films accounted for ${a['skipped']:.2f}. "
        f"The other ${a['shared']:.2f} came from shared films, including different strikes, {a['changed_dates']} changed entry dates and compounding. "
        f"Half Kelly reduced profit by ${-a['sizing']:.2f}. Quantities changed on {a['changed_qty']} of {a['rows'][1]['n_trades']} orders. "
        f"The net difference was ${a['total']:.2f}.\n\n"
        f"The 95% interval for selection and timing runs from −${-lo:,.0f} to +${hi:,.0f}. It includes zero. "
        f"We resampled {a['blocks']} occupied 28-day blocks {a['draws']:,} times, pairing film profits by A2 entry date and counting skips as zero. "
        "This estimates uncertainty in realized profit differences without rerunning the portfolio. It cannot establish a repeatable ML advantage."))
