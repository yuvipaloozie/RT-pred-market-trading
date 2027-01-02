"""Render executed sibling notebooks through the existing research template."""
from mentions.build import build
import sys
SETUP="""from pathlib import Path
import sys
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'earnings_nl/replay.py').is_file())
sys.path.insert(0,str(root))
sys.path.extend([str(root/'.venv/plot_libs'),str(root/'.venv/audit_libs')])
from earnings_nl.analysis import *
d,x,o=read()
f=universe()
opening=x[x.clock=='Open']
t=opening[opening.h==6]
"""
A=[
('Does separating management from questions improve the base rate?',
'We can approximate who spoke and estimate counts. On historical calls the simpler logistic model has lower squared error. Keep both for the price comparison and treat the role labels as estimates.',
"""a=pd.read_csv(P/'test.csv')
split=np.load(P/'roles.npz')['separated']
a['y']=(a['count']>0).astype(int)
a['anyone']=((a['count']+a.other)>0).astype(int)
badges(('Archive calls',f'{len(split):,}'),('Q&A detected',f'{split.mean():.1%}'),('Test calls',f'{a.id.nunique():,}'),('Test pairs',f'{len(a):,}'))
note('Research reconstruction • The <a href="https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026">corrected NoLBERT study</a> uses Capital IQ roles and an adapted transformer. We use the pinned EB archive and transparent segment counts. This is a partial replication.')"""),
('Which speech is eligible?',
'Approximate the start of Q&A from an operator handoff after opening remarks. Keep the operator and speakers heard in the opening. Place new Q&A speakers in a separate group. Retain all remarks if no transition is detected.',
"""tab=a.groupby(a.day.str[:4])[['anyone','y']].mean().rename(columns={'anyone':'All turns','y':'Eligible proxy'})
compare_plot(100*tab,'How speaker filtering changes the label','Positive pairs (%)',fmt='%.2f')
note(f'{(a.anyone-a.y).sum():,} positives disappear under this rule. An executive introduced late can be lost. A missed handoff can retain analysts. These differences measure sensitivity, not accuracy against audio.')
detail(tab,'Rates by calendar year')"""),
('How do we avoid tomorrow’s term menu?',
'From 2017 onward, sample 24 phrases without replacement per call from the fixed 322-term EB dictionary. Unlisted issuers remain in training. A later contract can query its own phrase, but the eventual listed menu never determines the synthetic training examples.',
"""m=pd.read_csv(EB/'calls.csv')
period=pd.cut(m.day.str[:4].astype(int),[2004,2016,2023,2025],labels=['Prior history','Estimation','Archive test'])
audit=m.groupby(period,observed=True).agg(calls=('day','size'),issuers=('symbol','nunique'),first=('day','min'),last=('day','max'))
audit['tasks']=audit.calls*24
audit.iloc[0,-1]=0
detail(audit,'Training and evaluation inventory')
note('For each historical pair, features end before the first of its month less 14 days. The <a href="https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c">snapshot</a> became public in December 2025. The archive split is retrospective. Only 2026 listings receive these features in the market test.')"""),
('Can a count model beat exact word history?',
'Lex is logistic regression on last use and log count, four and eight call rates, any recent hit, other-speaker use, depth and historical prevalence. Count fits a negative binomial with those features plus opening and answer counts, other turns and related-topic breadth from the previous two calls. Convert the fitted count distribution to one minus its zero probability.',
"""res=pd.DataFrame({k:dict(Brier=((a[k]-a.y)**2).mean(),forecast=a[k].mean(),actual=a.y.mean(),log_loss=-np.where(a.y,np.log(a[k]),np.log1p(-a[k])).mean()) for k in ['Lex','Count']}).T
compare_plot(res[['Brier']],'Occurrence accuracy on later calls','Mean squared probability error · lower is better',fmt='%.4f')
detail(res,'Forecast and label means with log loss')
note('The fixed two-year prevalence prior ends in May 2025 for every 2026 forecast. Current peer language is unavailable. There is no 30-day proxy, neural embedding or multi-hit settlement test. Different model families prevent interpreting this as a pure speaker ablation.')"""),
('Does calibration survive the move to listed terms?',
'Refit both models on the full published archive. Compare mean forecasts with outcomes on all EB listings, including contracts without quotes. Differences from the synthetic population can reflect venue selection, unseen vocabulary, stale coverage and label mismatch.',
"""lang=f.merge(pd.read_csv(P/'language.csv'),on='ticker',validate='1:1')
g=lang.groupby(np.where(lang.depth>0,'Issuer history','No issuer history'))
tab=g[['Lex','Count','V2','y']].mean()
compare_plot(100*tab,'Settlement rates and uncalibrated language predictions','Contract-weighted mean (%)',fmt='%.1f',height=4)
detail(g.agg(calls=('event','nunique'),contracts=('ticker','size'),terms=('term','nunique')),'Support for each group')
note('V2 already estimates settlement conditional on listing. Lex and Count estimate historical language. Only the next stage learns how to use their scores alongside the price.')"""),
('Which pre-call decisions can be reconstructed?',
'Use the exchange schedule only when its recorded update and the listing both predate the decision. Use the latest available hourly candle strictly before the horizon. Leave unavailable rows missing. The latest surviving timestamp cannot prove an original schedule was captured live.',
"""flow=funnel(f,d,x)
compare_plot(flow[['listed','quoted']].rename(index=lambda h:f'T−{h}h'),'Scheduled inventory and available two-sided books','Contracts',fmt='%.0f',height=5)
detail(flow,'Event and contract counts by hours before the scheduled call')
note(f'Of {f.event.nunique()} calls, {f.loc[f.scheduled.notna(),"event"].nunique()} match a milestone. At seven days, {flow.loc[168,"calls"]} have timestamp-eligible listings and {flow.loc[168,"forecasts"]} contracts have forecasts. The opening experiment uses a different clock.')""")]
B=[
('Does language improve a price observed at the same time?',
'At six hours after the rounded opening, price plus V2 has the best point estimate among the two main language alternatives. The weekly interval includes zero. This opening analysis cannot establish the paper’s seven-day result.',
"""badges(('Calls',t.event.nunique()),('Contracts',len(t)),('Listing weeks',t.week.nunique()),('V2 + price Brier',f'{scoring(t,["Blend"]).at["Blend","Brier"]:.4f}'))
note('Market is the observed reference. Price recalibrates Market. History adds Lex. Segment adds Lex and Count. Blend adds V2 to Price. Combined uses all three language scores. Book variants include spread. Every fitted alternative is a separate regularized logistic regression on log odds, with raw spread where applicable.')"""),
('Which opening contracts survive the pricing rules?',
'Start with the existing deterministic sample of up to four contracts per event from the surviving binary inventory. Use completed bars at the next whole hour plus 1, 6 or 24 hours. Allow one minute before the decision. Require both sides. Above a 25¢ spread, substitute the latest recorded positive-volume trade through the bar or abstain.',
"""v=d[d.clock=='Open'].copy()
v['available']=v.mid.notna()&((v.spread<=25)|v.last_trade.notna())
flow=v.groupby('h').agg(sampled=('ticker','size'),quoted=('mid','count'),reference=('available','sum'))
flow['scored']=opening.groupby('h').size()
compare_plot(flow,'Price availability before and after warm-up','Contract observations by opening checkpoint (hours)',fmt='%.0f',height=5)
detail(flow,'Coverage and attrition')
note('Trades are recovered only inside downloaded windows. A trade cannot serve as an executable bid or ask. Some opening checkpoints could be during a call. No terminal volume filter is used. Sampling from surviving settled contracts limits prospective interpretation.')"""),
('What can each monthly fit see?',
'Keep EB forecasts fixed. Train a separate model per opening checkpoint using only calls fully settled before the listing month, with at least 30 earlier priced calls. Pool contracts for fitting. Give every call equal weight for scoring. The original paper used an earlier training split and its own model selection.',
"""folds=t.groupby('month').agg(calls=('event','nunique'),pairs=('ticker','size'),training=('train_calls','min'),last_label=('fit_end','max'),cut=('asof','min'))
line_plot(folds[['training','calls']],'Earlier settled calls and subsequent test calls','Calls')
detail(folds,'Training cutoffs and test support')
note('Previously examined months are reused. Treat the replay as exploratory. Later revisions to listings, dictionary construction, corporate identifiers and reconstructed EB attention data are sources of vintage uncertainty.')"""),
('How much does language add?',
'Brier loss squares the error between a forecast and the binary settlement. Lower is better. A positive paired gain means the alternative reduced loss. Resample whole listing weeks 5,000 times, preserving all phrases within a call.',
"""scores=scoring(t,['Base','V2','Mid','Market',*MODELS])
compare_plot(scores.loc[['V2','Market','Price','History','Segment','Blend','Combined'],['Brier']],'Six-hour matched probability forecasts','Event-weighted Brier loss',fmt='%.4f',height=5)
detail(scores,'Absolute scores, log loss, percentage point bias and gain vs Market × 1,000')
pairs=pd.DataFrame({k:gain(t,k) for k in ['History','Segment','Blend','Combined']}).T
forest(pairs,'Incremental information over calibrated price','Brier gain × 1,000 with 95% weekly intervals')
detail(pairs,'Equal-call gain and pooled contract gain')
note('Raw synthetic probabilities target a different distribution. Compare them only after settlement calibration. Intervals describe observed forecast errors and exclude model refitting uncertainty.')"""),
('Is an early advantage just a wide spread?',
'Repeat the fit with every valid midpoint. Compare with the narrower subset from the same fit. This diagnostic was added after inspecting early results. A wide midpoint can be a poor forecast even while both sides are expensive to buy.',
"""mid=pd.read_csv(P/'midpoint.csv')
early=mid[(mid.clock=='Open')&(mid.h==1)]
sub={'All midpoints':early,'Spread ≤25¢':early[early.spread<=25],'Spread >25¢':early[early.spread>25],'Trade fallback':opening[opening.h==1]}
wide=pd.DataFrame({label+' · '+k:gain(g,k) for label,g in sub.items() for k in ['Segment','Blend']}).T
forest(wide,'Sensitivity to price construction at the first checkpoint','Gain over Price × 1,000')
detail(wide,'Paired weekly intervals and sample counts')
note('The fallback also changes sample composition. Read this as sensitivity to benchmark quality and coverage. It cannot identify a causal spread effect.')"""),
('Does the result persist across states?',
'Separate changing coverage from a matched panel. Include issuer clusters, spread controls and the later listing period. No secondary slice is a fresh holdout.',
"""common=opening.groupby('ticker').size()
both=opening[opening.ticker.isin(common[common==3].index)]
states=pd.DataFrame({f'{label} {h}h':gain(g,'Blend') for label,z in [('Available',opening),('Common',both)] for h,g in z.groupby('h')}).T
forest(states,'V2 plus price across opening checkpoints','Brier gain vs Price × 1,000')
detail(states,'Three-checkpoint overlap and varying coverage')
stress=pd.DataFrame({k:gain(g,'Blend',block=b) for k,g,b in [('Issuer clusters',t,'group'),('Late',t[t.month>='2026-10'],'week'),('Narrow',t[t.spread<=25],'week'),('With history',t[t.coverage>0],'week'),('Cold',t[t.coverage==0],'week')]}).T
stress.loc['Spread control']=gain(t,'BlendBook','Book')
stress.loc['Extra over V2 blend']=gain(t,'Combined','Blend')
detail(stress,'Six-hour stability and incremental model contrasts')"""),
('Are the probabilities reliable?',
'Group predictions into 20-point bands. Average within each call and band first. The diagonal represents agreement between the forecast and observed outcome frequency.',
"""calibration_plot(t)
detail(pd.concat({k:bands(t,k) for k in ['Price','Segment','Blend']}),'Calibration by band, support and spread')
note('Carry the V2 blend and segment model to execution as distinct hypotheses. Requiring a price advantage changes which observations matter. A forecast improvement across the full sample may be absent on selected contracts.')""")]

C=[
('Can we buy the apparent advantage?',
'The first qualifying signal loses money for both main language alternatives across the opening checkpoints. Preserve the independent V2 model and keep this experiment outside the trading pipeline.',
"""all_orders=o[(o.clock=='Open')&~o.one]
orders=all_orders[all_orders.model=='Blend']
badges(('Blend orders',len(orders)),('Calls traded',orders.event.nunique()),('After fees',f'{orders.net.mean():+.2f}¢'),('One adverse cent',f'{orders.slip.mean():+.2f}¢'))
note('One unit per contract, held to settlement. The paper scans 168, 96, 72, 48 and 24 hours before a scheduled call. The opening sensitivity scans 1, 6 and 24 hours after a rounded listing. Neither depth nor queue position is observed.')"""),
('What is the first actionable signal?',
'Compare 100 times the forecast with the YES ask and 100 times its complement with 100 minus the YES bid. Subtract the rounded taker charge on each side. Take the better side at the first checkpoint with at least five cents remaining. Never choose retrospectively across checkpoints.',
"""grid=summary_grid(all_orders,'model')
compare_plot(grid.loc[['Price','History','Segment','Blend','Combined'],['expected','realized']],'Expected and realized margins','Net cents per simulated purchase',fmt='%+.2f',height=5)
detail(grid,'Orders, directions, net dollars and intervals per active call')
note('Use the project fee convention, rounding 0.0007 × cost in cents × (100 − cost) up to the next cent. The order book decides the entry price even when the forecast uses a previous trade. The estimates assume a fill at the displayed side.')"""),
('Does buying NO explain the results?',
'Separate directions, checkpoints and entry price bands. A preference for NO among selected signals does not establish a profit. The original cheap-NO hypothesis requires its own sample.',
"""by_side=summary_grid(all_orders[all_orders.model.isin(['Segment','Blend'])],['model','side'])
by_side.index=[' · '.join(k) for k in by_side.index]
compare_plot(by_side[['expected','realized']],'Selection by direction','Net cents per purchase',fmt='%+.2f',height=4)
detail(by_side,'Directional exposure and support')
detail(summary_grid(orders,'h'),'First qualifying checkpoint for Blend')
detail(summary_grid(orders.assign(band=pd.cut(orders.cost,[0,20,30,50,75,100])),'band'),'Entry-price bands • both sides')"""),
('What happens when one call generates multiple bets?',
'For the event cap, send only the highest-margin signal available at the first qualifying time. For uncertainty, sum related contracts within each active call and bootstrap entire listing weeks. Fewer than five blocks gives no interval.',
"""capped=summary_grid(o[(o.clock=='Open')&o.one],'model')
u=grid.loc[['History','Segment','Blend','Combined'],['cents_per_active_call','low','high']]
forest(u,'Call-level exposure after fees','Net cents per active call · 95% weekly intervals','cents_per_active_call')
detail(capped,'One order per call')
totals=orders.groupby('event').net.sum()
note(f'Blend traded {len(totals)} of {opening.event.nunique()} scored calls. Across all scored calls including abstentions it earned {orders.net.sum()/opening.event.nunique():+.2f}¢ per call. Dropping its single best call leaves ${(totals.sum()-totals.max())/100:+.2f}.')"""),
('What if the quote moves?',
'Freeze the signal. Charge an extra cent and recompute fees, or wait for the next hourly snapshot and fill only within the original limit. Missing delayed books earn zero in this scenario. Late checkpoints often lack a further bar.',
"""compare_plot(grid.loc[['Price','Segment','Blend','Combined'],['realized','slip','delayed']],'Execution scenarios on the same orders','Net cents per original order',fmt='%+.2f',height=5)
detail(orders.groupby('h').agg(orders=('ticker','size'),next_books=('next_ask','count'),delayed_fills=('filled','sum')),'Delayed coverage by checkpoint')
detail(orders[['event','ticker','time','side','p','edge','cost','fee','pay','net']].sort_values('time'),'Inspect the one-unit Blend ledger')
note('A missing future snapshot is not proof that an order failed. The delayed calculation is a scenario. Partial fills, book size, actual latency and capital constraints remain unresolved.')"""),
('What would qualify as a replication?',
'Preserve future listings, schedules, book sizes, original wording and transcript publication times as they arrive. Use an eligible encoder and independently verified roles. Lock the seven-day contrast before two new reporting seasons.',
"""detail(funnel(f,d,x),'Scheduled comparison status')
scheduled=o[(o.clock=='Call')&~o.one]
if len(scheduled):detail(summary_grid(scheduled,'model'),'Scheduled first-signal trades')
note('The <a href="https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/kit/price_plus.py">published implementation</a> uses different inputs, horizons and model fitting. Require positive incremental probability skill across both seasons with an interval above zero, then a separate positive result at feasible fills after costs. No live orders or scanner changes.')""")]
A.insert(5,('Which newer calls can enter the forecast?',
'Freeze coefficients, dictionary and the old broad prevalence prior. Refresh only issuer history using explicitly attributed speaker turns. Each source must have been published before the listing month. Name attribution is observed. Executive and analyst roles remain inferred from handoffs and opening participation.',
"""new=pd.read_csv(P/'new_calls.csv')
last=new[new.vintage==new.vintage.str.len().groupby(new.vintage).first().idxmax()]
refresh=pd.read_csv(P/'refresh.csv')
usage=f.merge(refresh,on='ticker',validate='1:1')
available=usage.assign(covered=usage.added.gt(0)).drop_duplicates('event')
coverage=available.groupby('month').covered.agg(['size','sum']).rename(columns={'size':'Listed calls','sum':'Updated history'})
compare_plot(coverage,'Calls with additional issuer speech at the monthly cutoff','Events',fmt='%.0f',height=5)
detail(last.groupby('source').agg(calls=('id','size'),issuers=('symbol','nunique'),first=('day','min'),latest=('day','max'),gate=('available','first')),'Unique history after the 45-day duplicate screen')
for name in new.source.unique():
    m=pd.read_csv(P/(name+'.csv'))
    detail(m.reason.value_counts().to_frame('Calls'),'Source screen · '+name)
note('Jiang et al., <a href="https://zenodo.org/records/18762168">Earnings25 v1</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Derived counts from the full speaker segments only. <a href="https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts/tree/7bae3243fcf2dcd9412872950a664e1522770904">Rogersurf research snapshot</a> uses named dialogue after the full-transcript heading. The 2026 snapshot is for research and education only. No bodies or names are republished.')
note('A call must contain at least 5,000 characters and a usable opening and Q&A split. Exclude close sessions from the same issuer within 45 days, prioritizing Earnings25 once available. A missed or renamed speaker can still change the label. Only archived text contributes. No 30-day peer pulse is inferred.')"""))

B[0]=('Does earlier speech improve a pre-call price?',
'Seven days before the scheduled call is the main comparison. A positive gain means a lower Brier loss than calibrated price. Compare the refreshed speech model with the earlier segment model and with the unchanged Base Rate V2. Opening-time evidence follows separately.',
"""pre=x[x.clock=='Call'].copy()
seven=pre[pre.h==168]
table_h=horizons(pre)
v=table_h.loc[168]
badges(('Seven-day calls',len(seven.event.unique())),('Scored terms',len(seven)),('Fresh gain × 1,000',f'{v.gain:+.2f}'),('V2 gain × 1,000',f'{v["EB gain"]:+.2f}'))
note(f'Fresh versus calibrated price has a weekly 95% interval from {v.low:+.2f} to {v.high:+.2f} per thousand. Adding the newer histories changes the older segment model’s score by {v["vs old"]:+.2f} per thousand in the direction of improvement.')
note('Price uses recalibrated market odds. Segment adds the original language scores. Fresh adds refreshed Lex and Count to Price. Blend combines V2 with Price. FreshV2 uses all refreshed scores plus V2. The local count model substitutes for the original neural head. This is an overlapping retrospective comparison.')""")
B[1:1]=[
('How do the ten pre-call horizons compare?',
'The last available hourly candle must finish strictly before the forecast. A spread over 25¢ requires an observed prior trade. Every model scores the same contracts within each row. Positive is better. Only Fresh has weekly 95% intervals in this figure.',
"""callplot(pre)
detail(table_h[['calls','contracts','blocks','Price','Segment','Fresh','Blend','FreshV2','Market','gain','low','high','EB gain']],'Brier losses and paired improvements × 1,000 by hours remaining')
ref=table_h.loc[list(PAPER),['paper','pooled','EB pooled']].rename(columns={'paper':'NoLBERT','pooled':'Fresh','EB pooled':'V2 blend'})
compare_plot(ref,'Published and local gains over calibrated price','Brier gain × 1,000 · contract weighting · hours remaining',fmt='%+.2f',height=6)
detail(ref,'Published point estimates and local contract means')
note('The <a href="https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex#L171-L184">corrected estimates</a> report seven gains. The <a href="https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/sections/data.tex">methods</a> include 6, 3 and 2 hours as well. Scores here include available December events and use the public schedule. Samples, encoder and calibration differ. An hourly boundary exactly at the forecast is excluded locally.')"""),
('How much evidence is truly horizon-specific?',
'Require at least 30 earlier priced calls fully settled before the listing month for a same-horizon fit. Otherwise use the six-hour opening fit, fixed for the month. The table separates these transfers. Unknown historical schedules and late changes can affect which issuers survive.',
"""detail(table_h[['contracts','same horizon','fresh pairs','slot','age min','vs old']],'Matching training clock, updated terms, latest hourly slot, median age in minutes and gain vs old × 1,000')
support=pre.groupby(['h','train_clock','train_h']).agg(calls=('event','nunique'),terms=('ticker','size'),first_fit=('train_calls','min'),last_fit=('train_calls','max'))
detail(support,'Training origin and sample size by forecast checkpoint')
strict=pd.read_csv(P/'same_horizon.csv')
strict_tab=horizons(strict)
detail(strict_tab[['calls','contracts','blocks','Price','Fresh','Blend','gain','low','high','EB gain']],'Secondary test · weekly recalibration on earlier calls from the same horizon only')
restricted=pre.merge(strict[['ticker','h']],on=['ticker','h'],validate='1:1')
shift=pd.DataFrame({'Original calibration':horizons(restricted).gain,'Same horizon only':strict_tab.gain}).dropna()
compare_plot(shift,'Does training on the same horizon change the result?','Fresh gain × 1,000 on identical terms · hours before call',fmt='%+.2f',height=6)
note('This secondary check was added after finding sparse earlier training coverage. Freeze each fit at Monday 00:00 UTC in the decision week. Require 30 fully settled events at this horizon and omit transfers. Both the training vintage and the clock change. Rows start later and may have very few independent weeks. Blank intervals indicate fewer than five blocks.')
cases={'All':seven,'Latest slot':seven[seven.current],'New speech':seven[seven.added>0],'Within paper dates':seven[seven.scheduled.str[:7]<='2026-11'],'Same clock fit':seven[seven.train_clock=='Call'],'Narrow':seven[seven.spread<=25]}
robust=pd.DataFrame({k:gain(g,'Fresh') for k,g in cases.items() if len(g)}).T
detail(robust,'Seven-day gain and weekly intervals · empty subsets omitted')
common=pre.groupby('ticker').h.nunique()
fixed=pre[pre.ticker.isin(common[common==len(H)].index)]
if len(fixed):detail(horizons(fixed)[['calls','contracts','gain','low','high','EB gain']],'Same terms available at all ten horizons · selection sensitivity only')
note('Month-start fits and later forecast times are distinct. A scheduled quote can be older than one slot. Older quotes are scored as information, excluded from orders. Schedule revisions are screened by last update. Neither the original inventory nor bar publication latency can be certified retrospectively.')"""),
('Which pre-call probability model is reliable?',
'Use an equal-call paired comparison at seven days. Repeated keywords share the same outcome environment. Inspect bias, log loss, observed frequencies and the incremental value of refreshing only the issuer transcript inputs.',
"""calibration_plot(seven)
detail(scoring(seven,['Market','Price','V2','Segment','Fresh','Blend','FreshV2']),'Seven-day losses and gain vs raw reference × 1,000')
detail(pd.concat({k:bands(seven,k) for k in ['Price','Fresh','Blend']}),'Reliability and spreads by probability band')
effects=pd.DataFrame({label:gain(seven,k,ref) for label,k,ref in [('Fresh vs Price','Fresh','Price'),('V2 blend vs Price','Blend','Price'),('Fresh vs Segment','Fresh','Segment'),('FreshV2 vs Blend','FreshV2','Blend')]}).T
forest(effects,'Seven-day paired contrasts','Brier improvement × 1,000 · listing-week 95% intervals')
detail(effects,'Counts, paired effects and contract-weighted means')
note('The remaining sections reproduce the opening experiment. Opening plus six hours is a separate forecast from six hours before the call.')""")]
C[0]=('Could we buy the apparent pre-call advantage?',
'Buy the first qualifying signal at 168, 96, 72, 48 or 24 hours before the scheduled call. Require a current hourly slot, valid bid and ask, and at least five cents after rounded fees. Hold one unit per contract to settlement. Repeated positions share call risk.',
"""all_orders=o[(o.clock=='Open')&~o.one]
orders=all_orders[all_orders.model=='Blend']
sched=o[(o.clock=='Call')&~o.one]
trades=buys(sched)
r=trades.loc['Fresh']
badges(('Fresh purchases',int(r.orders)),('Calls',int(r.calls)),('Net per purchase',f'{r.realized:+.2f}¢'),('Adverse cent',f'{r.slip:+.2f}¢'))
note('The <a href="https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/tables/tab_trading_slices.tex">corrected paper</a> reports +4.9¢ over 1,041 purchases on its own sample. A displayed quote cannot establish a fill. Costs here use the project fee model with no depth or latency guarantee.')""")
C.insert(1,('What survives execution and call clustering?',
'Use the same score universe for all alternatives. Resample entire calls, preserving the number of purchases within each call. The intervals below apply to cents per purchase. The separate active-call columns in the table use weekly blocks.',
"""focus=trades.reindex(['Price','Segment','Fresh','Blend','FreshV2']).dropna(subset=['realized'])
compare_plot(focus[['expected','realized','slip']],'Scheduled first signals · forecast versus settlement','Net cents per purchase',fmt='%+.2f',height=5)
unc=focus[['realized','per_buy_low','per_buy_high']].dropna().copy()
unc.columns=['gain','low','high']
if len(unc):forest(unc,'Pre-call purchases clustered by event','Net cents per purchase · 95% intervals')
detail(trades,'Scheduled purchases, fill stress, active-call and per-purchase intervals')
detail(summary_grid(sched[sched.model=='Fresh'],'side'),'Direction split for Fresh')
detail(summary_grid(sched[sched.model=='Fresh'],'h'),'First selected horizon for Fresh')
detail(summary_grid(o[(o.clock=='Call')&o.one],'model'),'One order per call at the earliest signal')
detail(sched[sched.model=='Fresh'][['ticker','time','side','p','edge','cost','fee','pay','net']].sort_values('time'),'Scheduled Fresh ledger')
note('The remaining sections audit the separate opening replay. Its thresholds match the scheduled comparison. Its opportunities and order times differ.')"""))

if __name__=='__main__':
    for i,(sections,sub,labels) in enumerate([
        (A,'Historical speech and role attribution','Roles|Sample|Counts|Transfer|Refresh|Schedules'),
        (B,'Point-in-time price conditioning','Horizons|Training|Calibration|Opening|Cutoffs|Scores|Spreads|States|Reliability'),
        (C,'Order selection and execution costs','Pre-call|Opening|Direction|Clustering|Delay|Decision')],1):
        if len(sys.argv)>1 and str(i) not in sys.argv:continue
        for key in ['earnings_nl.analysis','combined.figures','mentions.visuals']:sys.modules.pop(key,None)
        build('NL'+str(i),sections,setup=SETUP,subtitle=sub,custom_topics=dict(enumerate(labels.split('|'),1)))
