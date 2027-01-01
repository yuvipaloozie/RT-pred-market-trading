"""EM-02 pricing diagnostics. Keep the original tests separate from descriptive cuts."""
from build import build

M05 = [
("Can a NO buyer capture the gap?",
 "Buying NO lost money in all 12 groups at the first full hourly quote. Across three entry times, no positive trading result passed the adjusted 5% threshold. Keep this strategy in research.",
 """from sensitivity import compare
x=quotes(d)
stats,t=research(x)
dep,stress,trades=diagnostics(x)
checks,rates,timing=compare(x)
opening=x[x.h==1]
net=stats[(stats.h==1)&(stats.test=='NO1')].set_index('cohort')
six=stats[(stats.h==6)&(stats.test=='NO1')].set_index('cohort')
show(metrics([('Eligible phrases',f'{len(opening):,}'),('Two-sided quotes',f'{opening.mid.count():,}'),
              ('NO price below $1',f'{opening.NO1.count():,}'),('Positive groups',f'{(net["mean"]>0).sum()} / {len(net)}')]))
forest(net,'Net NO at one hour · 95% weekly bootstrap intervals','Cents per contract')
show('<p>The black dots show the average return after the NO ask, rounded fee and 1¢ of slippage. Each broadcast gets one vote within its group. A line crossing zero means the sample is consistent with both gains and losses.</p>')
positive=stats[(stats.test.isin(['YES1','NO1'])) & (stats['mean']>0)]
show(table(net,'Broadcasts, weeks, intervals and adjusted tests'))
show(table(positive,'All positive side and timing estimates'))"""),
("What happened to the midpoint gap?",
 "A positive gap means the YES midpoint exceeded the observed YES frequency. Some older EDA charts use the opposite sign. A NO buyer must cross half the spread to trade at the ask.",
 """base=checks[(checks.h==1)&(checks.scenario=='Full')].set_index('cohort')
forest(stats[(stats.h==1)&(stats.test=='gap')].set_index('cohort'),
       'YES midpoint minus YES frequency · 95% weekly intervals','Percentage points')
love=base.loc['Love Island cast']
show(f'<p>Eleven groups showed a positive gap. For Love Island, the gap on contracts with feasible NO prices was {love.gap:.2f} points. Half the spread cost {love.spread/2:.2f}¢. The fee averaged {love.fee:.2f}¢. After another 1¢ of slippage, NO earned {love.NO1:+.2f}¢.</p>')
show(table(base[['events','n','gap','spread','fee','NO1']],'Compare costs on the same contracts'))
show(table(t[''],'Both sides, Brier score and log loss'))"""),
("How well do prices predict outcomes?",
 "Each dot summarizes one 20¢ midpoint band within a program. Larger dots include more broadcasts. A point below the diagonal means YES won less often than its price implied.",
 """reliability(t['band'])
show('<p>For Love Island, the 40–60¢ band averaged 46.85¢ and YES won 27.15% of the time. The average spread was 46.91¢. The midpoint gap did not cover even half that spread.</p>')
show(table(t['band'],'Compare favorites and longshots on both sides'))"""),
("Does timing change the result?",
 "We observe the first UTC hour boundary at least one, six or 24 hours after each contract opens. Later times have different samples. The chart uses all contracts with a feasible NO price at each time.",
 """view=stats[stats.test=='NO1'].pivot(index='cohort',columns='h',values='mean')
view.columns=['1 hour','6 hours','24 hours']
heat(view,'Net NO by time since opening (¢ per contract)','+.1f',signed=True)
show('<p>Six estimates turned positive. The largest, +6.10¢ for SNL 2025 at six hours, covered only five broadcasts. Love Island’s +2.77¢ covered 25. Neither passed the multiple-testing adjustment.</p>')
show(table(view,'Net NO by hour'))
show(table(timing,'Same contracts at both times with paired event intervals'))
show(table(t['remaining'],'Hours until exchange close, for diagnosis only'))
show(table(t['month'],'Conditions by observation month'))"""),
("Were prices available before the show?",
 "We check Survivor against the start of the CBS air date in New York and Love Island against its scheduled streaming time. These conservative checks cover three groups. A quote can still follow a leak or preview.",
 """audit=x[x.schedule_bound.notna() & x.mid.notna()].groupby(['cohort','h']).pre_schedule.agg(['size','sum'])
bytime=checks[checks.scenario=='Schedule'].pivot(index='cohort',columns='h',values='NO1')
fig,axes=panels(2,3.6)
for ax,data,title,unit in [(axes[0],audit['sum'].unstack(),'Before the schedule cutoff','Quotes'),
                           (axes[1],bytime,'Net NO before the cutoff','Cents per contract')]:
    data.T.plot.bar(ax=ax,rot=0,color=[BLUE,GRAY,GREEN],legend=False,width=.78)
    ax.set_title(title,loc='left')
    ax.set(xlabel='Hours after opening',ylabel=unit)
    ax.axhline(0,color='black',lw=.8)
    ax.grid(axis='y')
axes[0].legend(fontsize=8,loc='upper right')
finish(fig)
show('<p>The 24-hour check excludes 12 Survivor host quotes and 15 cast quotes. For Love Island, only six episodes still have feasible NO prices at 24 hours. We never model an exit after a phrase is spoken.</p>')
show(table(audit,'All observed quotes and those before the cutoff'))
show(table(checks[checks.scenario=='Schedule'],'Results before the cutoff'))"""),
("Do tighter spreads help?",
 "This exploratory screen limits the first observation to spreads of 10¢ or less. It changes which contracts enter the sample. A dot without a line has too few weeks for an interval.",
 """narrow=checks[(checks.h==1)&(checks.scenario=='Narrow')].set_index('cohort')
forest(narrow.rename(columns={'NO1':'mean'}),'Net NO at spreads up to 10¢ · 95% weekly intervals','Cents per contract')
show('<p>Some groups turn positive under this screen. Love Island earned +3.32¢, but its weekly interval runs from −11.52¢ to +19.08¢. The filter also removes six episodes. A tight quote alone cannot establish a repeatable edge.</p>')
show(table(stress,'Matched quotes across slippage, spread, activity and price filters'))
show(table(checks,'Pilot, full, traded and narrow subsets at each time'))
show(table(rates,'Availability by settlement outcome'))
show(table(t['width'],'Spread bands'))
show(table(t['activity'],'Contracts traded in the observation hour'))
show(table(trades,'Transaction checks for one hour per group'))"""),
("Which phrases does the exchange list again?",
 "We compare first and repeat listings using the exact label and speaker group. The labels reflect exchange selection. They cannot measure popularity, news intensity or the frequency of an arbitrary word in speech.",
 """repeated=t['repeat'].reset_index()
repeat_view=repeated.pivot(index='cohort',columns='repeat',values='gap')
repeat_view.columns=['First listing','Repeat listing']
repeat_n=repeated.pivot(index='cohort',columns='repeat',values='events')
repeat_view=repeat_view.where(repeat_n.to_numpy()>=3)
heat(repeat_view,'First-hour YES gap in percentage points · at least three broadcasts per cell','+.1f',signed=True)
show('<p>Dashes mark groups with fewer than three broadcasts in that cell. A recurring phrase can appear in a different mix of episodes from a new phrase. These comparisons cannot isolate a causal effect of familiarity.</p>')
for key,title in [('repeat','First and repeat labels'),('lexicon','Selected names and common terms'),
                  ('alternatives','Slash-separated alternatives'),('words','Words in first alternative, capped at three'),
                  ('speaker','Eligible speakers and speaker groups')]:
    show(table(t[key],title))"""),
("How much evidence is independent?",
 "A host can use several phrases in one sentence. Episodes in the same week can also share news or footage. We compare 10,000 resamples of broadcasts with 10,000 resamples of entry weeks.",
 """weekly_intervals(six)
show('<p>For Love Island the episode interval sits above zero. The seven-week interval crosses zero. The choice of unit changes the conclusion. Survivor host is negative on average under both methods.</p>')
show('<p>We flip the signs of whole weekly sums under a symmetric null. The Bonferroni adjustment covers 12 groups × three times × three tests. Intervals are pointwise. Later subgroup comparisons are descriptive.</p>')
show(table(dep,'Within-broadcast agreement and shared forecast errors'))
show(table(stats,'All 108 tests and removal of the best broadcast'))"""),
("Why did waiting six hours help?",
 "Hold the contracts and broadcast weights fixed between one and six hours. The NO price changes when the midpoint moves or the spread narrows. The cost of slippage stays fixed and the rounded fee can change.",
 """paired=x.dropna(subset=['NO1']).copy()
paired['fee']=paired.gap-paired.spread/2-1-paired.NO1
panel=paired.pivot(index=['cohort','broadcast','ticker'],columns='h',values=['gap','spread','fee','NO1'])
delta=(panel.xs(6,axis=1,level=1)-panel.xs(1,axis=1,level=1)).dropna()
delta['spread']/=-2
delta['fee']*=-1
assert np.allclose(delta.gap+delta.spread+delta.fee,delta.NO1)
change=delta.groupby(level=[0,1]).mean().groupby(level=0).mean()
change.columns=['Midpoint','Spread saving','Fee saving','Net change']
assert np.allclose(change['Net change'],timing[timing.later==6].set_index('cohort').loc[change.index,'change'])
heat(change,'Change in NO profit from one to six hours (¢) · same contracts','+.2f',signed=True)
show('<p>For 442 Love Island contracts, narrower spreads saved 14.19¢. Midpoint movement cost 7.54¢ and higher fees cost about 0.10¢. The net improvement was 6.54¢. The apparent overpricing actually shrank. Rounded components can differ by a cent fraction.</p>')
show(table(change,'Full decomposition by program'))"""),
("Which costs consume the pricing gap?",
 "These six-hour examples use the same contracts for each step. Gross gap is the hypothetical profit at a free midpoint fill. Subtract half the spread, then the rounded fee and the 1¢ slippage assumption.",
 """costs=checks[(checks.h==6)&(checks.scenario=='Full')].set_index('cohort')
waterfall(costs.loc[FOCAL])
show('<p>Survivor host had an 11.56-point gap on all two-sided quotes (adjusted p = 0.027). On feasible NO contracts the gap was 10.95 points. Half the spread alone cost 12.98¢, leaving a loss even before fees. For Love Island the spread was much smaller.</p>')
show(table(costs,'All 12 groups on matched quotes'))"""),
("What if we pay more to enter?",
 "We compare 0¢, 1¢ and 3¢ of slippage per contract. Each fee rounds up to the next cent. A price of $1 or more rules out the trade at every cost in this paired test.",
 """matched=x[x.h==6].dropna(subset=['NO0','NO1','NO3'])
slips=matched.groupby(['cohort','broadcast'])[['NO0','NO1','NO3']].mean().groupby(level=0).mean()
slips.columns=['No slippage','1¢','3¢']
heat(slips,'Net NO at six hours (¢) · contracts feasible at all three costs','+.2f',signed=True)
show('<p>On the matched sample, Love Island falls from +3.81¢ to +0.88¢. Its 1¢ estimate differs from the main screen because all three prices must be feasible. The archive cannot confirm fills or queue position.</p>')
show(table(slips,'Matched slippage estimates'))
show(table(matched[matched.cohort==FOCAL[0]].groupby('broadcast')[['gap','spread','NO0','NO1','NO3']].mean(),'Love Island by episode'))"""),
("Does the gap survive actual trading activity?",
 "Compare all feasible six-hour quotes with the subset that recorded volume during that hour. The comparison changes sample composition. A print confirms activity but cannot prove our order would have filled.",
 """active=checks[(checks.h==6)&checks.scenario.isin(['Full','Traded'])]
liquidity=active.pivot(index='cohort',columns='scenario',values=['gap','NO1'])
liquidity.columns=['Gap · all','Gap · traded','NO · all','NO · traded']
heat(liquidity,'Six-hour midpoint gap (points) and net NO (¢) by trading activity','+.1f',signed=True)
show('<p>For Survivor host, the gap falls from 10.95 points to 1.39 on hourly bars with trades. Love Island’s net NO falls from +2.77¢ to +1.97¢. Thin books can make a midpoint look more informative than it is.</p>')
show(table(active[['cohort','scenario','n','events','weeks','gap','spread','NO1']],'Activity and sample counts'))"""),
("Does one week drive the result?",
 "Drop one entry week at a time and recalculate the average across the remaining broadcasts. We assign each broadcast to its earliest feasible decision week. The range measures sensitivity to omission, not a confidence interval.",
 """episode=paired[paired.h==6].groupby(['cohort','broadcast']).agg(net=('NO1','mean'),week=('week','min'),entry=('decision','min')).reset_index()
omissions=[]
for c,g in episode.groupby('cohort'):
    for wk in g.week.unique():
        omissions.append((c,str(wk),g.loc[g.week!=wk,'net'].mean()))
omissions=pd.DataFrame(omissions,columns=['cohort','week','remaining'])
ranges=omissions.groupby('cohort').remaining.agg(low='min',high='max').join(six[['events','mean','drop_best']])
forest(ranges,'Six-hour net NO · range after removing one week','Cents per contract')
show('<p>Removing any single week leaves Love Island between +1.63¢ and +3.91¢. Removing the best episode leaves +2.02¢. With only seven weeks, the bootstrap still admits a loss.</p>')
show(table(ranges,'Compare removal of the strongest broadcast'))
show(table(omissions,'Each omitted week'))"""),
("How consistent were individual episodes?",
 "Each bar represents one broadcast at six hours, ordered by entry. The line shows the running average. Equal weighting lets us compare episodes without making a portfolio or reinvestment assumption.",
 """fig,axes=panels(2,3.7)
for ax,c in zip(axes,FOCAL):
    z=episode[episode.cohort==c].sort_values('entry').net.reset_index(drop=True)
    pos=np.arange(1,len(z)+1)
    ax.bar(pos,z,color=np.where(z>=0,GREEN,RED),width=.8)
    ax.plot(pos,z.expanding().mean(),color='black',lw=1.8,label='Running mean')
    ax.axhline(0,color=GRAY,lw=.8)
    ax.set_title(f'{c} · {sum(z>0)} of {len(z)} positive',loc='left')
    ax.set(xlabel='Broadcast in entry order',ylabel='Net NO (¢ per contract)')
    ax.grid(axis='y')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=9)
finish(fig)
show('<p>Love Island recorded 18 positive episodes out of 25. Survivor host recorded nine out of 24. These paths describe the existing sample. Repeated vocabulary, changing casts and calendar gaps limit what they tell us about a future season.</p>')
show(table(episode.sort_values('entry'),'Broadcast-level results and entry weeks'))"""),
("Does the market forecast improve as trading continues?",
 "The Brier score is the average squared distance between a YES probability and the outcome, coded as zero or one. Lower scores are better. We match contracts with two-sided quotes at both times and weight each broadcast equally.",
 """scores=x.pivot(index=['cohort','broadcast','ticker'],columns='h',values='brier')[[1,6]].dropna()
quality=scores.groupby(level=[0,1]).mean().groupby(level=0).mean()
quality.columns=['One hour','Six hours']
quality=quality.sort_values('One hour')
fig,(ax,)=panels(height=5.2)
y=np.arange(len(quality))
ax.hlines(y,quality['One hour'],quality['Six hours'],color='#c3cbd6',lw=2)
for label,color in [('One hour',GRAY),('Six hours',BLUE)]:
    ax.scatter(quality[label],y,color=color,s=38,label=label,zorder=3)
ax.set_yticks(y,quality.index)
ax.set_title('Forecast error on the same contracts',loc='left')
ax.set_xlabel('Brier score · lower is better')
ax.grid(axis='x')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2)
finish(fig)
show('<p>Eleven groups had lower six-hour error. Love Island improved from 0.207 to 0.126. A more accurate midpoint can coexist with an unprofitable trade because the buyer still pays the ask. Some shows lack reliable release times, so the gain may reflect early information.</p>')
show(table(quality.join(scores.groupby(level=0).size().rename('matched contracts')),'Matched Brier scores and contract counts'))"""),
("Which prices contributed to the six-hour result?",
 "We give each broadcast the same weight and split it equally across its feasible NO contracts. Each bar shows how much one YES midpoint band contributed to the original average. The bars add up to the full result for that group.",
 """g=paired[(paired.h==6)&paired.cohort.isin(FOCAL)].copy()
g['weight']=1/g.groupby(['cohort','broadcast']).ticker.transform('size')/g.groupby('cohort').broadcast.transform('nunique')
g['contribution']=g.weight*g.NO1
bands=g.groupby(['cohort','band'],observed=True).agg(contracts=('ticker','size'),weight=('weight','sum'),net=('contribution','sum'))
assert np.allclose(bands.groupby(level=0).net.sum(),six.loc[FOCAL,'mean'])
fig,axes=panels(2,3.7)
for ax,c in zip(axes,FOCAL):
    values=bands.loc[c].net
    rects=ax.bar(range(5),values,color=np.where(values>=0,GREEN,RED),width=.7)
    ax.bar_label(rects,fmt='%+.2f',padding=3,fontsize=9)
    ax.set_xticks(range(5),['0–20','20–40','40–60','60–80','80–100'],fontsize=9)
    ax.set(xlabel='YES midpoint (¢)',ylabel='Contribution to net NO (¢)',ylim=(-3.3,2.6))
    ax.set_title(c,loc='left')
    ax.axhline(0,color='black',lw=.8)
    ax.grid(axis='y')
finish(fig)
show('<p>Below 40¢, Love Island accounts for 285 contracts and contributes +3.04¢ to the +2.77¢ total. Higher bands offset some of the gain. This breakdown explains the existing result. Choosing a new price window here would require a fresh test.</p>')
show(table(bands,'Contract counts, weights and contributions'))"""),
("What should we do next?",
 "Keep the model-free trade out of the paper accounts. Check another season with recorded release times and observed quote sizes. Test any new selection rule on later episodes that played no part in choosing it.",None)]

if __name__=='__main__':
    build('M0_5',M05)
