"""Executable research chapters, rendered with the original report publisher."""
from mentions.build import build
import sys
SETUP="""from pathlib import Path
import sys
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'combined/pipeline.py').is_file())
sys.path.insert(0,str(root))
if (root/'.venv/plot_libs').exists():sys.path.append(str(root/'.venv/plot_libs'))
from combined.figures import *
from IPython.display import display,HTML
d,x,a,g,u=inputs()
raw=load('universe')
n_downloaded=int(raw[raw.domain=='Earnings'].sampled.sum())
if n_downloaded<2332:
    note(f'<strong>Coverage limit.</strong> A network interruption left {n_downloaded:,} of 2,332 planned earnings histories in a complete, deterministic hash sequence. The replay uses only that prefix, ordered by SHA-256 of the ticker followed by the word order. Unretrieved events are excluded. Fewer phrases per call can change which trade wins selection. The separate schedule audit has partial issuer coverage.')
else:
    note('<strong>Quote collection complete.</strong> All 2,332 planned earnings histories were retrieved. Some lack an exact hourly quote. The sample covers four binary listings per call before exclusions. It does not cover every listed phrase.')
f=g[g.domain=='Earnings'].copy()
e=g[g.domain=='Entertainment'].copy()
v=u[u.domain=='Earnings'].copy()
w=u[u.domain=='Entertainment'].copy()
"""
AUDIT=[
('Do traders pay too much for YES on a mention?',
 'Separate the chance of hearing a phrase from the price of buying the opposite side. Earnings calls and entertainment broadcasts share a payoff structure. Their speakers, listing practices and information clocks differ.',
 """raw=load('universe')
badges(('Earnings calls',f'{d[d.domain=="Earnings"].event.nunique():,}'),('Broadcasts',d[d.domain=='Entertainment'].event.nunique()),('Eligible contracts',f'{len(d):,}'),('Decision clock','6 hours'))
note('Research only. The old 25¢ NO estimate used final closing order to choose phrases. See sections 9–10 below for the selection audit and MN-04 sections 11–12 for the repricing.')"""),
('What would an optimism tax look like?',
 'A YES share pays 100¢ if at least one eligible person uses an allowed expression. The optimism gap is the YES midpoint in cents minus 100 times the outcome. A positive average favors NO before costs. It cannot identify a trader’s motivation.',
 """atSix=x[(x.h==6)&x.mid.notna()]
econ=economics(atSix)
cost=econ.groupby('domain').mean(numeric_only=True)
compare_plot(cost[['gap','net','yes_net']].rename(columns={'gap':'Midpoint gap','net':'Buy NO','yes_net':'Buy YES'}).T,'Same contracts, different prices','Cents per contract · equal event weights')
note(f'At six hours the gap averaged {cost.loc["Earnings","gap"]:+.2f} points on earnings and {cost.loc["Entertainment","gap"]:+.2f} on entertainment. After crossing the spread, a rounded fee and 1¢ slippage, NO earned {cost.loc["Earnings","net"]:+.2f}¢ and {cost.loc["Entertainment","net"]:+.2f}¢ respectively. This is the full descriptive sample.')
detail(cost,'Matched feasible sides and costs in cents')"""),
('Which listings enter the study?',
 'The December 28 catalog contained 216 earnings series with the designated ticker prefix. The December 31 collection paginated current and historical listings. The earlier screen used final volume. This sample never uses that field.',
 """counts=pd.DataFrame({'Listed':raw.groupby('domain').size(),'YES or NO':raw.groupby('domain').binary.sum(),'Eligible':d.groupby('domain').size(),'Planned':raw.groupby('domain').planned.sum(),'Quote sample':d.groupby('domain').sampled.sum(),'Quoted at 6 h':atSix.groupby('domain').size()})
compare_plot(counts.T,'From listings to valid books','Contracts',fmt='%.0f',height=4)
note('Exclude count thresholds, nonbinary outcomes and a non-earnings conference call. For earnings, take the first four binary tickers per event in SHA-256 order before the phrase exclusions. For entertainment, keep EM-01’s twelve speaker groups. Removed markets and rule revisions remain unobserved.')
detail(counts,'Audit both selection funnels')
by_call=d[d.domain=='Earnings'].groupby('event').sampled.sum().value_counts().sort_index()
note(f'{by_call.get(0,0)} eligible calls have no retrieved eligible phrase. {by_call.get(4,0)} have all four. Count thresholds and non-earnings calls are excluded after sampling.')
detail(by_call.rename('calls').to_frame(),'Retrieved eligible contracts per call, including zero')
detail(raw.groupby(['domain','feed','binary','eligible']).size().to_frame('rows'),'Feed and eligibility')"""),
('How many independent chances do we have?',
 'A successful phrase can predict other outcomes on the same call. For earnings the unit is the exchange event. For shows, related speakers are grouped by broadcast. All quoted phrases together get one vote per event.',
 """units=d.drop_duplicates('event')
monthly=units.groupby(['month','domain']).size().unstack(fill_value=0)
line_plot(monthly,'Events by month of first eligible listing','Events',False)
note(f'The earnings series map to {d[d.domain=="Earnings"].group.nunique()} issuer identifiers after alias matching. The busiest month has {monthly.Earnings.max()} calls. A portfolio concentrated in that month can reflect a common news shock.')
detail(monthly,'First listings by calendar month')
detail(d.groupby(['domain','group']).agg(events=('event','nunique'),contracts=('ticker','size'),terms=('term','nunique')),'Issuer and program inventory')"""),
('Does each contract ask the same question?',
 'A plural can qualify where another tense fails. A slash can offer several chances to win. Operators may count on calls while an analyst asking the question may not. This study uses the venue outcome and never settles a contract by searching text.',
 """r=d.assign(scope=np.where(d.multiple.eq(1),'Alternatives','Single label'))
mix=r.groupby(['domain','scope']).agg(contracts=('ticker','size'),terms=('term','nunique'),events=('event','nunique'))
compare_plot(mix.contracts.unstack().T,'Labels with one or several alternatives','Eligible contracts','%.0f')
note(f'{d[(d.domain=="Earnings")&d.rules_primary.str.contains("operator",case=False)].shape[0]:,} earnings rules explicitly mention the operator. Matching a label across quarters does not establish identical settlement terms.')
detail(mix,'Contracts and distinct wordings')
detail(r.drop_duplicates(['domain','scope'])[['domain','scope','yes_sub_title','rules_primary']],'Read one rule in each group')"""),
('What can we observe at the decision time?',
 'Round the opening up to a UTC hour and add one, six or 24 hours. Require a bar ending exactly then with 0 < bid < ask < 100. Stop at close or the first eligible settlement of a sibling. A missing candle stays missing.',
 """coverage=x.groupby(['domain','h','reason']).size().unstack(fill_value=0)
rates=coverage.div(coverage.sum(axis=1),axis=0)*100
rates.index=[f'{k} · {h} h' for k,h in rates.index]
heat(rates,'Share of sampled contracts at each checkpoint (%)','.1f',height=3.8)
note(f'At six hours {rates.loc["Earnings · 6 h","Quoted"]:.1f}% of sampled earnings contracts have valid quotes. A closing quote gives neither size nor priority. Changing the clock also changes which listings we observe.')
detail(coverage,'Counts behind availability percentages')
detail(x.groupby(['domain','h']).spread.describe(),'Spread in cents, including the tails')"""),
('How often are we early enough?',
 'Use the exchange’s archived earnings milestones only to audit timing. Dates can be estimates and can change after a trade. Earlier than a scheduled call still permits a press release, prepared remarks or a leak.',
 """q=atSix[atSix.domain=='Earnings'].copy()
q['hours']=(q.scheduled-q.time).dt.total_seconds()/3600
q['bucket']=pd.cut(q.hours,[-np.inf,0,6,24,168,np.inf],labels=['At or after','0–6 h','6–24 h','1–7 days','Over 7 days']).cat.add_categories('Unknown').fillna('Unknown')
b=q.groupby('bucket',observed=False).size()
fig,(ax,)=panels(height=3.5)
bars(ax,b,'Time from quote to archived call start','Contracts')
finish(fig)
note(f'{q.scheduled.isna().sum()} quotes lack a linked clock. {sum(q.updated>q.time)} have milestone updates after the decision. None of these fields enter a prediction. The replay is anchored to listing time.')
detail(q.groupby('bucket',observed=False).agg(rows=('ticker','size'),events=('event','nunique'),median_spread=('spread','median')),'Inspect timing coverage')"""),
('Where does the midpoint miss?',
 'The diagonal is perfect calibration. Each dot compares average prediction with realized YES frequency in a 20¢ band, weighting events equally within the band. Larger dots include more events.',
 """reliability(atSix.assign(Market=atSix.mid/100),['Market'])
tab=pd.concat({k:bands(z.assign(Market=z.mid/100)) for k,z in atSix.groupby('domain')})
note('Below the line, YES wins less frequently than the midpoint suggests. A gap at one price need not survive at another. Compare the average spread against each difference before treating it as tradable.')
detail(tab,'Price bands, YES rates, event counts and spread')"""),
('Can the two hypotheses disagree?',
 'Suppose the YES book is 44¢ bid and 50¢ ask. An average downward adjustment could suggest 43% YES. Issuer language could instead support 59%. Both forecasts must clear their own side’s all-in price.',
 """p=np.arange(25,76)
fig,(ax,)=panels(height=3.6)
ax.plot(p,p-53,color=GREEN,label='Buy YES at 51¢ + 2¢ fee')
ax.plot(p,100-p-59,color=BLUE,label='Buy NO at 57¢ + 2¢ fee')
ax.axhline(3,color=GRAY,ls='--',label='Required edge')
ax.axvspan(38,56,color=GRAY,alpha=.10)
ax.set(xlabel='Forecast probability of YES (%)',ylabel='Expected net (¢)')
ax.set_title('Illustration · the spread creates a pass region',loc='left')
ax.legend(fontsize=9)
ax.grid(axis='y')
finish(fig)
note('At 43% YES the buyer passes. At 59% YES the expected net is +6¢ on YES. At 33% YES the expected net is +8¢ on NO. MN-02 estimates these probabilities from prior outcomes.')""")]

PROB=[
('Can historical language improve market odds?',
 'The primary forecast starts with the midpoint, estimates miscalibration and adds language history. Compare it against a forecast built without a quote and one trained across both markets. Only previously settled events can teach the model.',
 """scores=scoring(f)
badges(('Earnings events',f.event.nunique()),('Broadcasts',e.event.nunique()),('Midpoint Brier',f'{scores.loc["Market","Brier"]:.4f}'),('Joint Brier',f'{scores.loc["Joint","Brier"]:.4f}'))
note('The six-hour sample includes all rolling predictions after warmup. MN-05 isolates the late period. A lower Brier loss means a more accurate probability. Neither statistic shows that a trade can clear its costs.')"""),
('What exactly was knowable?',
 'Lock history at the start of the event’s first listing month. An earlier event enters only once every eligible sibling has settled. Even if a later phrase appears weeks after its siblings, it inherits their original information cutoff. Price is observed at the decision hour.',
 """assert (g.fit_through<g.asof_time).all() and (g.last_label<g.asof_time).all()
assert (g.asof_time<=g.opened).all() and (g.time<g.first_result).all()
folds=g.groupby(['month','domain']).train_events.first().unstack()
line_plot(folds,'Earlier quoted events available for fitting','Training events',False)
note('Each domain needs 20 prior quoted events. The calendar can advance faster than settlements, leaving fewer training examples than a simple row split. Quotes and terms are reconstructed from archived records. Original rule snapshots remain unavailable.')
detail(g.groupby(['domain','month']).agg(train=('train_events','first'),prior=('prior_events','first'),fit_through=('fit_through','max'),cutoff=('asof_time','min'),test=('event','nunique')),'Audit monthly splits and latest permitted labels')"""),
('How much phrase history exists?',
 'Only previously listed phrases contribute observed binary outcomes. Slashes and spaces are normalized. An unlisted word has unknown use. A new firm and a familiar firm offering a new phrase both need a fallback.',
 """freq=g.assign(history=np.select([g.pair_n.gt(0),g.phrase_n.gt(0)],['Same group and term','Term elsewhere'],'New term'))
counts=pd.crosstab(freq.history,freq.domain,normalize='columns')*100
compare_plot(counts,'What the model knows before entry','Share of quoted contracts (%)')
note(f'{100*f.pair_n.eq(0).mean():.1f}% of earnings predictions have no earlier exact issuer and phrase pair. Treating those rows as prior NO outcomes would bias the estimate.')
detail(freq.groupby(['domain','history']).agg(contracts=('ticker','size'),events=('event','nunique'),YES=('y','mean')),'Support by prior history')"""),
('What anchors the base rate?',
 'Start with the domain’s event-average YES rate and two pseudo-events per side. Shrink the issuer or show toward it with 32 contract equivalents and the phrase with eight. The pair borrows three from the average of those two estimates. These are fixed smoothing choices.',
 """s=f.assign(support=pd.cut(f.pair_n,[-1,0,1,2,4,1000],labels=['0','1','2','3–4','5+']))
z=s.groupby('support',observed=True).agg(rows=('ticker','size'),history=('pair','mean'),base=('Base','mean'),market=('Market','mean'),actual=('y','mean'))
compare_plot(100*z[['history','base','market','actual']],'Prior listings of this issuer and phrase','YES (%) · contract averages',fmt=None,height=4)
note('Base fits a logistic model to those three smoothed log odds, phrase length, alternative count indicator and log history count. The price never enters Base. Training still requires a usable quote. The listed sample still reflects the exchange’s choice of questions.')
detail(z,'Check thin cells before interpreting the rates')"""),
('Is the correction constant across prices?',
 'Tax shifts the log odds by an intercept. Calibrated can also change their slope. Joint adds the six language variables to that market correction. All three use the logit of the current midpoint as an offset. A positive adjustment favors YES.',
 """z=f.assign(band=pd.cut(f.mid,range(0,101,10),labels=[str(i+5) for i in range(0,100,10)]))
adj=z[['Tax','Calibrated','Joint']].sub(z.Market,axis=0)*100
adj=adj.groupby(z.band,observed=True).mean()
line_plot(adj,'Average forecast change by midpoint band','Percentage points · x = band center (¢)')
note('The intercept is allowed to change sign. Price bands that move in opposite directions call for more than a uniform optimism correction. Monthly fits minimize event-weighted log loss with a quadratic penalty, 0.5 on the intercept and 2 elsewhere in the Hessian.')
detail(adj,'Mean probability shifts by band')"""),
('Which forecast reduces errors?',
 'Compute each contract’s squared probability error, average within event, then average across events. Positive gains mean the model beats the midpoint. Resample opening weeks together 5,000 times. Lines span the middle 95% of paired gains.',
 """forest(scores.drop('Market'),'Earnings · improvement over the midpoint','Brier reduction × 1,000 · positive favors model')
s=scores.loc['Joint']
note(f'The Brier improvement for Joint is {s.gain:+.2f} thousandths, with an interval of {s.low:+.2f} to {s.high:+.2f}. Log loss penalizes confident errors more heavily. Inspect both before choosing a model.')
detail(scores,'Brier, natural log loss, predicted minus observed YES in points, and paired gains')
detail(scoring(e),'Same scores for entertainment')"""),
('Does calibration hold in both markets?',
 'Compare the average forecast with the frequency of winning YES. Each model forms its own bins. Treat small dots near the extremes cautiously. A well calibrated model can still have little power to distinguish phrases.',
 """reliability(g)
note('Market and Joint use identical contracts. Only the assignment to bands changes. The paired loss comparison above avoids crediting a model for shifting observations between bins.')
detail(pd.concat({(k,r):bands(z,r) for k,z in g.groupby('domain') for r in ['Market','Joint']}),'Read the event counts in each bin')"""),
('Can the two markets share a model?',
 'Pooled shares the language coefficients but lets the intercept and price slope differ by domain. Every included event has the same total weight. No call can teach an earlier broadcast, and no broadcast can teach an earlier call.',
 """transfer=pd.DataFrame({k:paired(z,'Pooled','Joint',z.ticker.notna()) for k,z in g.groupby('domain')}).T
forest(transfer,'Joint training versus separate fits','Brier reduction × 1,000 · positive favors pooling')
note(f'Pooling changes earnings accuracy by {transfer.loc["Earnings","gain"]:+.2f} and entertainment by {transfer.loc["Entertainment","gain"]:+.2f} thousandths. Common payoff mechanics alone do not establish that the speakers behave alike.')
detail(transfer,'Paired 95% opening-week intervals')"""),
('Where does a forecast become an order?',
 'A YES candidate needs 100p above ask plus slippage, fee and a 3¢ margin. NO needs 100(1−p) above 100 minus bid plus the same costs. These states apply before the one-position cap.',
 """states=pd.crosstab(pd.Series(state(f,'Base'),name='Base'),pd.Series(state(f,'Joint'),name='Joint')).reindex(index=['YES','Pass','NO'],columns=['YES','Pass','NO'],fill_value=0)
heat(states,'Earnings · Base rows versus Joint columns (contracts)','.0f',height=3.2)
note(f'The two methods give opposite directions on {states.loc["YES","NO"]+states.loc["NO","YES"]} contracts. Passing is an explicit forecast decision. MN-04 chooses at most one contract from the qualifying set.')
detail(f[['ticker','asof_time','time','issuer','phrase','pair','Market','Tax','Base','Joint','bid','ask','y']].head(15),'Walk through the first 15 forecasts in time order')""")]

LANG=[
('Do we need YouTube or news to forecast a phrase?',
 'Start with what an issuer usually says. Then test whether unusual public attention adds information after price. Historical transcripts offer a direct language measure. Wikipedia traffic measures interest in a topic, with no information about who caused it.',
 """from combined.language import PUBLISHED
from combined.attention import MAP
available=f.public.eq(True)&f.calls.gt(0)
effects=contrasts(f)
badges(('Prior-call rows',int(available.sum())),('With pageviews',int(f.attention.count())),('Calls per issuer','Up to 4'),('View lag','3 dates'))
note('The baseline needs exchange history only. Outside feeds must improve forecasts on matched cases and then survive an execution test. Current engagement totals cannot reconstruct a past information set.')"""),
('What does the public research predict?',
 'Mayew and Zhu studied 1,437 Kalshi earnings contracts. They report similar ranking accuracy from public disclosures and from prices. Kim and coauthors find that combining context with market probabilities can improve calibration. Neither result determines the net return at the ask.',
 """note('<a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6725999">Mayew &amp; Zhu · disclosure evidence</a> · <a href="https://arxiv.org/abs/2602.21229">Kim et al. · context design</a> · <a href="https://www.karlwhelan.com/Papers/Kalshi.pdf">Deng &amp; Whelan · favorite–longshot bias and execution</a>')
note('AUC measures ranking. It can stay unchanged when a forecast moves from 55% to 80%. Trading needs probabilities in the right units. We compare proper losses and executable side prices separately. These are independent diagnostics, not replications of the papers.')"""),
('How old is the language evidence?',
 'Match company symbols to a fixed transcript archive. Use up to four distinct calls more than 14 days before the first listing. The archive ends in May 2025. The Vintage model requires the December 17, 2025 publication to precede the event’s first listing.',
 """q=f[available].copy()
q['age']=(q['first']-q.latest).dt.days
ages=q.groupby('month').age.agg(['min','median','max'])
line_plot(ages,'Age of the newest available prior call','Days before first listing',False)
note(f'The median lag is {q.age.median():.0f} days. Long lags make a stale archive useful for habitual vocabulary and weak for breaking news. Four observed calls need not be the four most recent actual calls.')
note('<a href="https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c">Pinned archive and publication date</a>. We retained spoken turns from 2023 onward, screened out short records and kept one transcript per issuer and date.')
detail(ages,'Lags by test month')
detail(load('sources').groupby('symbol').day.agg(['size','min','max']),'Transcript dates by symbol')"""),
('Does repeated language predict settlement?',
 'Search speaker turns for complete phrases, simple plurals and possessives. Any listed alternative can count. Analysts’ questions can enter this proxy even if analysts are ineligible. A phrase hit counts once per call. Use (hits + 1) / (calls + 2) to avoid certainty.',
 """r=q.groupby(['hits','event'])[['Market','y','Vintage','text_rate']].mean().groupby('hits').mean()
compare_plot(r[['Market','y','Vintage']].rename(columns={'y':'Observed'})*100,'How many of four archived calls contain the phrase?','YES (%) · equal events within hit count',fmt='%.0f',height=4.6)
note('Compare the observed rate with the market in the same row. A strong gradient can coexist with little new information if traders know the same history. The transcript never overrides an exchange outcome.')
detail(r.join(q.groupby('hits').event.nunique().rename('events')),'Counts, smoothed priors and probabilities')"""),
('Does prior language add information beyond price?',
 'TextBase adds archived usage to the price-free model. Vintage adds usage to Joint, compared with a control that only knows whether text was available. The retrospective Archive admits calls before archive publication. Recent adds last-call use minus the earlier average.',
 """forest(effects.iloc[:4],'Earnings · incremental value of transcript features','Brier reduction × 1,000 · 95% opening-week intervals')
row=effects.loc['Add text to Joint']
note(f'With publication gating the incremental gain over the coverage control is {row.gain:+.2f} thousandths, interval {row.low:+.2f} to {row.high:+.2f}. Use Archive and Recent as sensitivity checks only. All intervals are exploratory.')
vs=paired(f,'Vintage','Market',available)
note(f'Against the midpoint itself the gain is {vs["gain"]:+.2f} thousandths, with limits {vs["low"]:+.2f} to {vs["high"]:+.2f}. The difference between beating a coverage control and beating the price matters for the trading decision.')
detail(effects.iloc[:4],'See paired sample sizes and differences')
detail(scoring(q,['Market','Joint','Available','Vintage','Base','TextBase']),'Same covered contracts against the market')"""),
('How can we measure attention without looking ahead?',
 'Map recurring early earnings topics to English Wikipedia articles. Divide one plus average daily user views over seven days by one plus the preceding 28-day average. End the recent week three UTC dates before opening. Log the ratio and clip at ±3.',
 """z=f[f.attention.notna()].copy()
z['change']=100*np.expm1(z.attention)
top=z.groupby('article').size().nlargest(9)
fig,(ax,)=panels(height=4)
bars(ax,top.rename(index=lambda k:k.replace('_',' ')),'Topics with the most matched quotes','Quoted contracts')
finish(fig)
note(f'{z.article.nunique()} articles match {len(z)} earnings quotes. Topic mappings were chosen retrospectively from early vocabulary. Redirects, ambiguous meanings and later count corrections can change the signal. A missing article never becomes low interest.')
note('<a href="https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/concepts/page-views.html">Wikimedia pageview definitions</a> · Daily, English Wikipedia, user traffic, all access methods.')
detail(z.groupby('article').agg(rows=('ticker','size'),events=('event','nunique'),median_change=('change','median')),'Coverage and median traffic change (%)')
detail(pd.Series(MAP,name='article').to_frame(),'Inspect the fixed label dictionary')"""),
('Is attention associated with overpricing?',
 'Compare forecasts and outcomes when traffic falls by at least 20%, stays near its previous level or rises by at least 25%. These reciprocal cutoffs are descriptive. The forecast uses continuous log changes.',
 """z['state']=pd.cut(z.attention,[-np.inf,np.log(.8),np.log(1.25),np.inf],labels=['Cooling','Typical','Elevated'])
h=z.groupby(['state','event'],observed=True)[['Market','y','Views']].mean().groupby('state',observed=True).mean()
compare_plot(100*h.rename(columns={'y':'Observed'}),'Attention before the listing','YES (%) · equal events within state',height=3.9)
note('If demand for YES outruns the speaker’s propensity to say a word, the midpoint should rise above outcomes. A news event can also make the word more likely. These comparisons cannot identify hype as the cause.')
detail(h.join(z.groupby('state',observed=True).event.nunique().rename('events')),'Cell counts and conditional estimates')"""),
('What survives a matched forecast comparison?',
 'Views competes with a model that knows the same topics are mapped. Activity adds observed spread, log hourly volume, price movement since hour one and a missing-price indicator. Pooled tests transferable language patterns across domains.',
 """forest(effects.iloc[4:],'Competing sources of incremental information','Brier reduction × 1,000 · 95% opening-week intervals')
r=effects.loc['Wikipedia attention']
note(f'The Brier improvement from Wikipedia is {r.gain:+.2f} thousandths over {int(r.events)} calls. The interval runs from {r.low:+.2f} to {r.high:+.2f}. This tests one attention measure, leaving YouTube, social posts and news untested.')
detail(effects,'All matched tests with event and week counts')"""),
('Can external features survive trading costs?',
 'Run the same one-contract policy for each probability. Compare on the whole earnings opportunity set, including passes. Available and Mapped only add source coverage indicators. The wider archive is excluded from this trading comparison.',
 """alt=compare(v,f,['Base','TextBase','Joint','Available','Vintage','Mapped','Views','Activity'])
forest(alt,'Net per earnings opportunity · 95% opening-week intervals','Cents per event, including zero for passes','per_event')
note('Each variant can select different contracts. Compare the order counts and directions as well as profit. The variants share a sample and were examined together. None constitutes independent confirmation.')
detail(alt,'Orders, side counts and net economics')"""),
('What should a prospective feed store?',
 'For earnings, collect issuer releases and prepared remarks first. For each prior call retain the original publication time, speaker role, Q&A boundary and exact phrase alternatives. Score a separate information state after the release. For shows, use timestamped trailers, guest announcements and captions.',
 """note('For news, social or YouTube, archive first-seen UTC, publication UTC, content version and the views or posts actually visible then. Freeze the topic dictionary beforehand. Compare the same contracts with and without the feed. Keep a missing-feed indicator. Reject current likes, edited transcripts, retrospective search ranks and views counted after entry.')""")]

TRADES=[
('Can either side clear the spread and fees?',
 'Buy a single share at the displayed side plus 1¢, charge a rounded taker fee and hold to settlement. The rule can choose YES, NO or pass. Compare the same eligible events across policies. These are simulated fills.',
 """comp=compare(v,f)
b=book(v,f)
t=settle(f)
r=comp.loc['Joint']
badges(('Earnings opportunities',len(v)),('Joint purchases',len(t)),('Net per purchase',f'{r.per_fill:+.2f}¢'),('Total',f'${r.total:+.2f}'))
note('Joint uses only exchange data. The six-hour decision is the primary test. All comparisons below span the rolling sample. MN-05 separates the last period. No order was submitted.')"""),
('What does the buyer actually pay?',
 'YES costs the ask. NO costs 100 minus the YES bid. For a fill at c cents, the assumed standard one-share taker fee is 0.0007 × c × (100 − c), rounded up to whole cents. This is a uniform scenario across dates.',
 """k=economics(g).groupby('domain').mean(numeric_only=True)
parts=k[['gap','half','fee','slip','net']].copy()
parts[['half','fee','slip']]*=-1
parts.columns=['Gross NO gap','Half spread','Fee','Slippage','Net NO']
compare_plot(parts.T,'Bridge from midpoint to hold-to-settlement NO profit','Cents per feasible contract · event average')
note('The half spread consumes much of the apparent benefit before fees. Buy NO at a 60¢ YES bid and the fill assumption is 41¢ plus 2¢ fee. Expected net is 57¢ minus 100 times the estimated YES probability.')
note('<a href="https://kalshi.com/docs/kalshi-fee-schedule.pdf">Kalshi fee schedule</a> · <a href="https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks">Historical candle definitions</a>. These are quote closes, with no evidence of resting size or a personal fill.')
detail(k,'Both feasible sides, with the same events and phrases')"""),
('How does the model decide which order to send?',
 'Let p be Joint’s probability of YES. Subtract the all-in cost from 100p or 100(1−p). Enter at the first checkpoint with expected net of at least 3¢. At the same timestamp take the largest edge and break ties by ticker. Stop after one order per event.',
 """states=pd.DataFrame({r:pd.Series(state(f,r)).value_counts() for r in ['Base','Calibrated','Joint','Pooled','Vintage']}).reindex(['YES','Pass','NO']).fillna(0)
compare_plot(states.T,'Candidate directions before the event cap','Earnings contracts','%.0f',height=4.4)
note(f'Joint selected {int(r.YES)} YES and {int(r.NO)} NO after the cap. The direction follows the available prices. A method allowed to buy either side can end up using only one.')
detail(t[['time','ticker','bid','ask','p','ev','side','entry','cost','fee','payout','net']].head(25),'First 25 simulated tickets in order')"""),
('Do selective rules outperform automatic purchases?',
 'Always YES and Always NO take the first feasible contract in ticker order at the earliest feasible time. Tax allows only NO after a fitted intercept shift. Base ignores the price when forecasting. Joint combines historical language with the market.',
 """forest(comp,'Earnings · simulated net per event with 95% opening-week intervals','Cents per sampled opportunity','per_event')
note(f'Tax earns {comp.loc["Tax","per_event"]:+.2f}¢ per opportunity. Joint earns {r.per_event:+.2f}¢. A pass or absent book contributes zero. Net per fill uses a smaller denominator. A strategy can beat automatic buying while still losing money.')
detail(comp,'Both denominators, forecasts, directions and dollars')"""),
('Does combining the signals help on the same calls?',
 'Subtract each comparator’s realized net from Joint on the same event calendar. Include events where only one rule entered. Intervals resample entire opening weeks, preserving the pairing.',
 """delta=pd.DataFrame({k:subtract(v,f,'Joint',k) for k in ['Always NO','Tax','Base','Calibrated','Pooled','Activity','Vintage']}).T
forest(delta,'Joint minus the named comparison · 95% intervals','Additional cents per earnings opportunity')
note('The comparison with Tax isolates the practical effect of replacing a one-sided correction with the full two-sided rule. Differences may come from changed selection, direction or willingness to enter.')
detail(delta,'Paired earnings comparisons')"""),
('Does a larger estimated edge pay more?',
 'Group simulated orders by the expected advantage at the decision. Payoffs remain noisy, especially where few calls qualify. The same prices can both trigger selection and drive errors in expected profit.',
 """z=pd.concat([settle(f,k) for k in ['Base','Joint','Vintage']])
z['band']=pd.cut(z.ev,[2.99999,5,10,20,np.inf],right=False,labels=['3–5','5–10','10–20','20+'])
ev=z.groupby(['strategy','band'],observed=True).agg(orders=('net','size'),expected=('ev','mean'),realized=('net','mean'))
ev.index=[' · '.join(k) for k in ev.index]
compare_plot(ev[['expected','realized']],'Forecast and outcome by expected edge (¢)','Cents per purchased contract',height=5.8)
note(f'Joint expected {r.forecast:+.2f}¢ on its chosen tickets and realized {r.per_fill:+.2f}¢. Forecast calibration on all quoted contracts need not transfer to the most extreme disagreements.')
detail(ev,'Order counts by edge band')"""),
('What changes under worse execution?',
 'Keep the original picks fixed. Reprice each order at the displayed ask plus 0, 1, 3 or 5¢. Skip costs at or above 100¢ before fees. The delay test buys only if the next hourly ask is no worse than the original ask plus 1¢. It never switches contracts.',
 """stress=scenarios(v,f)
entstress=scenarios(w,e)
compare_plot(pd.DataFrame({'Earnings':stress.per_event,'Entertainment':entstress.per_event}).iloc[:5],'Sensitivity to execution','Net cents per opportunity')
note(f'The delayed check retains {int(stress.loc["One hour later","fills"])} of {len(t)} earnings orders. Quote disappearance and price changes can both remove orders. A delayed observation is still a hypothetical fill.')
detail(stress,'Earnings stress, including independently reselected single-side policies')
detail(entstress,'Entertainment stress')"""),
('How much money is tied up?',
 'Start each replay with $100. Open one share, debit fill and fee immediately and credit the outcome only at settlement. Open positions are carried at cost including fee. This tracks cash usage and realized drawdown without claiming intraday valuation.',
 """ledger=balance(b)
fig,(ax,)=panels(height=3.8)
for col,c in [('cash',GRAY),('equity',BLUE)]:
    ax.step(ledger['at'],ledger[col],where='post',label=col,color=c)
ax.set_title('Earnings · available cash and realized equity',loc='left')
ax.set_ylabel('Dollars')
ax.tick_params(axis='x',rotation=25)
ax.legend()
ax.grid(axis='y')
finish(fig)
note(f'Peak open cost was ${ledger.risk.max():.2f}. The largest decline from a previous realized high was ${-ledger.drawdown.min():.2f}. Early exit, queueing, liquidity capacity, interest and scaling remain untested.')
detail(ledger.head(30),'First 30 ledger movements in dollars')"""),
('What drove the entertainment result?',
 'Apply the same specification with separately fitted coefficients to the earlier EM universe. More phrases are available per broadcast than per sampled call. That gives the entertainment model more choices and increases selection risk.',
 """ent=compare(w,e)
eb=book(w,e)
pnl_chart(eb,'Entertainment · profit recognized at settlement')
prog=settle(e).groupby('group').agg(orders=('ticker','size'),cents=('net','sum'),average=('net','mean'))
note(f'Joint made ${eb.net.sum():+.2f} over {int(eb.filled.sum())} simulated purchases. The top speaker group contributed ${prog.cents.max()/100:+.2f}. Previous entertainment research already examined these programs. This is exploratory.')
note('These are selected subsets of reconstructed contracts. The analysis cannot verify broadcast leaks or whether a meaningful size was available at the quote. The delayed execution comparison and multiple-test adjustment appear in MN-05.')
detail(prog.sort_values('cents',ascending=False),'Contributions by selected speaker')
detail(ent,'All entertainment rules')"""),
('Can we verify the decision preceded the call?',
 'Attach archived schedule data only after selection. The strict diagnostic asks how many orders precede a recorded start by at least a day. The schedule audit uses only linked earnings milestones, which can be missing or revised. Unknowns remain separate. No schedule filter improves the primary backtest retroactively.',
 """clock=timing_table(f)
fig,(ax,)=panels(height=3)
bars(ax,clock.orders,'Joint earnings orders by lead time','Orders')
finish(fig)
note(f'{int(clock.orders.get("Missing",0))} orders lack a linked start. Even a long lead is an estimate because the historical milestone can be revised. Require archived schedules, a release clock and quote sizes in any forward trial.')
detail(clock,'Orders and profit by clock coverage')""")]

VALID=[
('Does the rule survive the last period?',
 'Keep both markets in research. Earnings validation begins with event listings in October 2026. Entertainment uses June 2026 onward and had already been explored. Late earnings provide a chronological test with limited activity. No split here is a live trial.',
 """late=f[f.late]
test=v[v.late]
b=book(test,late)
wb=book(w,e)
badges(('Late earnings events',len(test)),('Quoted events',late.event.nunique()),('Joint purchases',int(b.filled.sum())),('Realized P&L',f'${b.net.sum():+.2f}'))
note('The six-hour, one-share Joint rule is the primary test. A zero from no orders measures inactivity. It gives no estimate of profit conditional on execution. These are retrospective reconstructions with a design recorded before inspecting the new quote returns.')"""),
('Where does the late sample shrink?',
 'Keep every sampled event after warmup in the opportunity denominator. Count a valid book separately from a qualifying order. Quotes are sparse and several phrases can come from one event.',
 """flow={}
for name,vv,ff in [('Earlier',v[~v.late],f[~f.late]),('Late',test,late)]:
    flow[name]=[len(vv),ff.event.nunique(),ff[ff.spread<=10].event.nunique(),len(settle(ff))]
flow=pd.DataFrame(flow,index=['Sampled','Valid quote','Any spread ≤ 10¢','Joint order'])
compare_plot(flow,'Earnings events before and after the split','Events','%.0f')
note(f'Median spread moves from {f[~f.late].spread.median():.1f}¢ to {late.spread.median():.1f}¢. The narrow-spread count diagnoses market conditions. It is not an order requirement.')
detail(late.groupby(['month','feed']).agg(rows=('ticker','size'),events=('event','nunique'),spread=('spread','median'),weeks=('week','nunique')),'Late books by month and feed')"""),
('Do forecasts still help when orders disappear?',
 'Score every quoted late contract, including passes. Opening weeks are the resampling unit. A few calendar clusters give unstable intervals, especially when several issuers react to common news.',
 """ls=scoring(late,CORE+['TextBase','Vintage','Views'])
forest(ls.drop('Market'),'Late earnings · 95% opening-week intervals','Brier reduction × 1,000 versus midpoint')
note(f'The late sample spans {late.week.nunique()} quoted weeks. Joint scores {ls.loc["Joint","Brier"]:.4f} versus {ls.loc["Market","Brier"]:.4f} for the midpoint. The language and traffic variants are secondary comparisons.')
detail(ls,'Late forecast errors and log loss')
detail(contrasts(late),'Matched late comparisons with coverage controls')"""),
('What does a completely frozen fit change?',
 'Compare monthly refits with an October 1 freeze on both coefficients and prior settlement counts. The static version still observes the current market quote. Keep the late events identical.',
 """frozen=frozen_check(a,v)
late_rules=compare(test,late,RULES+['Vintage','Views'])
forest(late_rules,'Late earnings · net per event with 95% opening-week intervals','Cents per opportunity','per_event')
note(f'The frozen model selected {int(frozen.loc["Frozen","orders"])} orders. The expanding fit selected {int(frozen.loc["Expanding","orders"])}. A point at zero without trades gives no evidence of a profitable rule.')
detail(frozen,'Frozen and expanding forecasts and trades')
detail(late_rules,'Late rule comparisons including inactive policies')"""),
('Does changing the clock rescue execution?',
 'Independently refit the same rule at one and 24 hours after the rounded open. The warmup date and available books can differ. These sensitivity checks cannot replace the six-hour test.',
 """clocks=clock_check(a,d)
compare_plot(clocks.per_event.unstack(0),'Joint earnings at each horizon','Cents per opportunity · row is hours after rounded open')
note('The shorter clock can catch a wider initial book. At 24 hours some markets have closed. The paired table uses only events observed at both endpoints and holds each model’s original orders fixed.')
common=[]
for h in [1,24]:
    other=a[(a.domain=='Earnings')&~a.frozen&a.h.eq(h)]
    shared=v[v.event.isin(other.event)&v.event.isin(f.event)]
    z=book(shared,other)
    z['diff']=z.net-book(shared,f).net
    common.append([h,len(z),z['diff'].mean(),*interval(z,'diff')])
detail(clocks,'Event coverage, orders and realized dollars')
detail(pd.DataFrame(common,columns=['hour','events','difference','low','high']),'Matched event change versus six hours in cents')"""),
('How dependent is the result on the calendar?',
 'Remove one opening week at a time without refitting. Compare that influence check with intervals from clustering earnings by issuer instead. The two views address different dependencies. Neither removes data mining or regime changes.',
 """allb=book(v,f)
wk=leverage(allb,'week')
line_plot(wk[['without']].rename(columns={'without':'Mean without that week'}),'Earnings · remove one opening week at a time','Net cents per remaining event')
issuer=leverage(allb,'group')
lo,hi=interval(allb,cluster='group')
note(f'The full earnings estimate is {allb.net.mean():+.2f}¢ per opportunity. Leaving out a week gives {wk.without.min():+.2f}¢ to {wk.without.max():+.2f}¢. Resampling issuer groups gives {lo:+.2f}¢ to {hi:+.2f}¢. These are conditional checks on the same fitted path.')
detail(wk,'Weekly contributions and deletion estimates')
detail(issuer.sort_values('sum'),'Issuer contribution and influence')"""),
('What if we remove the advantage of more choices?',
 'At the first quoted time per broadcast, sample as many candidates as a randomly drawn quoted earnings event offers, capped by availability. Repeat 200 times with fixed forecasts. This diagnoses how menu size affects selection. It cannot make the domains exchangeable.',
 """sim=depth_match(e,f)
fig,(ax,)=panels(height=3.6)
ax.hist(sim.net,bins=17,color=BLUE,alpha=.85)
full=settle(e[e.time.eq(e.groupby('event').time.transform('min'))]).net.sum()/100
ax.axvline(full,color=RED,lw=2,label='All first-time choices')
ax.set(title='Entertainment under smaller menus',xlabel='Total profit ($)',ylabel='Subsamples')
ax.legend()
finish(fig)
note(f'The full first-time menu produced ${full:+.2f}. The median reduced menu produced ${sim.net.median():+.2f}. The histogram describes candidate resampling, not future profit uncertainty.')
detail(sim.describe(),'Menu simulation distribution')"""),
('Is the entertainment result broadly shared?',
 'Split earlier and late entertainment at June 1. Rerun the execution stresses on late broadcasts. A profitable earlier run can be dominated by repeated cohorts or fills that disappear with a delay.',
 """ew=w[w.late]
ee=e[e.late]
late_stress=scenarios(ew,ee)
both=pd.DataFrame({'Earlier':scenarios(w[~w.late],e[~e.late]).per_event,'Late':late_stress.per_event})
compare_plot(both.iloc[:5],'Entertainment · does a later quote change the result?','Cents per broadcast')
note(f'Late Joint selected {int(late_stress.loc["Ask + 1¢","fills"])} orders. Only {int(late_stress.loc["One hour later","fills"])} satisfy the delayed price limit. Recorded episodes and early access remain important confounders.')
detail(late_stress,'Late purchase counts and costs')
detail(settle(e).groupby(['late','group']).net.agg(['size','mean','sum']),'Selected program contributions in cents')"""),
('What survives testing several policies?',
 'For the eight original rules, flip the signs of whole weeks 20,000 times. This diagnostic assumes independent, symmetric weekly payoffs under the null. Adjust two-sided probabilities with Holm within each market and period. Zero-trade rules give no positive evidence.',
 """tests=pd.concat({k:multiple(vv,ff) for k,vv,ff in [('Earnings',v,f),('Late earnings',test,late),('Entertainment',w,e),('Late shows',ew,ee)]})
heat(tests.Holm.unstack(0).reindex(RULES),'Adjusted two-sided probabilities by test family','.3f',height=4.5)
note('Values shown as 0.000 are below 0.0005. A small probability for a negative result is evidence of a loss. For a gain, check the sign in the table as well as the adjusted probability. Additional clocks, outside sources and subgroups remain exploratory. The test does not adjust for prior research.')
note(f'The entertainment Joint policy has a Holm-adjusted probability of {tests.loc[("Entertainment","Joint"),"Holm"]:.3f}. Its apparent gain needs independent confirmation. Low trading activity limits the strength of the late earnings test.')
detail(tests,'Dollar profit, raw probability and Holm adjustment')"""),
('What evidence would change the decision?',
 'Keep the exchange-only rule fixed. Compare Vintage as a separate challenger. Archive company releases, eligible speakers and schedule changes as first seen. Require bid and ask size, decision latency, the actual available book after latency and an explicit no-trade log.',
 """note('Before drawing a new conclusion, collect a fresh calendar of calls and broadcasts. Require positive profit after fees and delayed execution, a lower week-clustered bound above zero, stable issuer and program exclusions, and improved probability scores on matched cases. Do not retune on the same calendar. Neither strategy is connected to the trading dashboard.')""")]

PROB.append(('Does the optimism adjustment persist?',
 'Compare monthly predicted minus observed YES. The model only learns after the event settles. A shift in vocabulary or market participation can leave an expanding history too slow to respond. Thin months can also move sharply by chance.',
 """cal=calendar_gap(f)
line_plot(cal[cal.events>=5][['Midpoint','Tax','Joint']],'Earnings · prediction minus observed frequency','Percentage points · months with five or more calls')
earlier=event_mean(f[~f.late].assign(gap=100*(f.Market-f.y)),'gap')
later=event_mean(f[f.late].assign(gap=100*(f.Market-f.y)),'gap')
note(f'The raw gap changes from {earlier:+.2f} points earlier to {later:+.2f} in the late period. A correction trained on earlier overpricing can make the later error worse. The chart omits the thinnest months. The table includes them.')
detail(cal,'All months and event counts')"""))

TRADES.append(('What happens if we explicitly mix the two theses?',
 'As a secondary check after seeing the primary results, blend the Tax probability with Base or TextBase at fixed weights. Allow either side, apply the original 3¢ edge rule and retain every weight. The price-free component can overturn a NO preference.',
 """blend=blend_grid(f,v)
compare_plot(blend.per_event.unstack(0),'Earnings · weight on the price-free forecast (%)','Cents per event · remaining weight on Tax')
mid=blend.loc[('Base',50)]
note(f'The equal-weight blend chooses {int(mid.YES)} YES and {int(mid.NO)} NO orders. They contribute ${mid.yes_dollars:+.2f} and ${mid.no_dollars:+.2f} respectively. The endpoints show what each component does alone. These comparisons do not select a new production weight.')
detail(blend,'All weights, forecast errors, side profits, weekly intervals and counts')
detail(blend_grid(f[f.late],v[v.late]),'Repeat the diagnostic on late calls')"""))

from combined.attribution import AUDIT_ADD,TRADE_ADD,VALID_ADD
AUDIT.extend(AUDIT_ADD)
TRADES.extend(TRADE_ADD)
VALID.extend(VALID_ADD)
BOOKS=[
(AUDIT,'Inventory and execution clocks',{1:'Gap',2:'Universe',4:'Rules',5:'Quotes',6:'Timing',7:'Calibration',8:'Payoffs',9:'EDA bias',10:'Random picks'}),
(PROB,'Point-in-time probabilities',{1:'Cutoffs',2:'History',3:'Priors',4:'Models',5:'Loss',6:'Calibration',7:'Pooling',8:'Decisions',9:'Drift'}),
(LANG,'Historical transcripts and public attention',{1:'Research',2:'Archive',3:'Frequency',4:'Text',5:'Views',7:'Comparison',8:'Costs',9:'Forward data'}),
(TRADES,'One share per event, held to settlement',{1:'Costs',2:'Orders',3:'Profit',4:'Comparisons',5:'Edge',6:'Stress',7:'Cash',8:'Shows',9:'Timing',10:'Blends',11:'25¢ audit',12:'Entry clock',13:'Random five'}),
(VALID,'Chronological validation and execution risk',{1:'Coverage',2:'Accuracy',3:'Freeze',4:'Clocks',5:'Stability',6:'Menu size',7:'Shows',8:'Multiplicity',9:'Decision',10:'Full sample'})]
if __name__=='__main__':
    for i,(sections,subtitle,topics) in enumerate(BOOKS,1):
        if len(sys.argv)>1 and str(i) not in sys.argv:continue
        # IPython display bindings must belong to this notebook's output collector.
        for module in ['combined.figures','mentions.visuals']:
            sys.modules.pop(module,None)
        print('Running',i,flush=True)
        build('MN'+str(i),sections,setup=SETUP,custom_topics=topics,subtitle=subtitle)
