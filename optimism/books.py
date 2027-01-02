"""Executable OT reports. Read only the frozen panel in processed/."""
from mentions.build import build
SETUP="""from pathlib import Path
import sys
root=next(q for q in [Path.cwd(),*Path.cwd().parents] if (q/'optimism/panel.py').exists())
sys.path.insert(0,str(root))
sys.path.extend([str(root/'.venv/plot_libs'),str(root/'.venv/audit_libs')])
from optimism.visual import *
u,z=read()
p,k,tier,x=base(u,z)
"""
def publish(i,subtitle,sections):
    nav={j:s[0] for j,s in enumerate(sections) if j}
    build('OT'+str(i),[s[1:] for s in sections],setup=SETUP,subtitle=subtitle,custom_topics=nav)
HEAD="""intro(u,k,tier,x)"""
CHECK="""note('The primary clock is six hours after each listing rounded up to the UTC hour. The decision follows the completed bar by a minute. One venue event receives one vote within each group. Weekly intervals resample opening weeks 4,000 times. All results are historical and exploratory.')"""
A=[
('','Which mention markets can we reconstruct?',
'Start with every venue Mentions series plus additional MENTION tickers and a title search for speech questions. Count missing histories, one-sided books and unresolved markets before studying prices. The surviving archive cannot certify original listing completeness.',HEAD),
('Scope','What does the catalog actually contain?',
'Join both paginated feeds for the December 28 catalog. Check the 502 venue series, three ticker extensions and five additional title matches. Each ticker appears once. Separate duration, lateness and multi-leg contracts from individual mention questions. Keep those exclusions visible. Domain names are approximate mappings of immutable series codes.',
"""all_series=pd.read_csv(P/'series.csv')
t=coverage(u,z)
paired_plot(t[['listings','events']].rename(columns={'listings':'Listed contracts','events':'Venue events'}),'The same broadcast can create many contracts','Count','%.0f')
detail(t,'Catalog coverage including other formats')
detail(all_series.sort_values('contracts',ascending=False),'Every catalog series, classification and feed folder')
note(f'{len(all_series)} series were checked. {sum(all_series.contracts==0)} returned no listings. {sum(u.domain!="Other format"):,} remain before removing {sum(u.token=="NQE"):,} NQE qualification contracts. The main frame contains {sum(u.speech):,} speech listings. Other codes may include count thresholds or a small number of ambiguous event-status contracts. A venue event can cover only one segment of a broadcast.')"""),
('Access','Where do we have price history?',
'Count a successful download even if the response has no candles. The panel uses the first 25 hours of each listing, regardless of eventual volume. The collector gives first priority to the lowest SHA-256 rank within each simultaneous event opening after removing the NQE status code.',
"""eligible=u[u.speech]
a=coverage(eligible,z)
m=coverage(k,p)
r=pd.DataFrame({'All files (%)':100*a.files/a.listings,'Study files (%)':100*m.files/m.listings,'Scored (%)':100*m.scored/m.listings})
compare_plot(r,'File retrieval and analysis coverage by domain','Percent of the corresponding listing set',height=5)
detail(a,'All single-mention listings and retrieved files')
detail(m,'Design-specific denominators at six hours')
detail(slot_sensitivity(u,z),'One ticker per opening batch versus every available file · gross gap and net NO in cents')
note('The all-file comparison can overrepresent previously collected earnings and entertainment events. Use it only as a sensitivity check until retrieval is complete.')
note('The study uses one hash-selected contract per batch until 99% of single-mention histories have been retrieved. It then uses every available history. The threshold controls publication coverage only. A downloaded but empty bar is never marked as a fill.')"""),
('Clock','Which observations survive the entry rules?',
'Time zero is each open rounded up to the hour. Require a candle ending exactly at the checkpoint. Never carry a quote forward. Require 0 < YES bid < YES ask < 100. A recorded close or any posted settlement in the same event stops new entries. Future close times never determine the entry clock or rank.',
"""a=ladder(p)
detail(a,'Mutually exclusive losses at six hours among downloaded listings')
b=p.assign(quoted=p.valid&p.live).groupby('h')[['live','quoted','score']].sum()
compare_plot(b.rename(columns={'live':'Open','quoted':'Two-sided','score':'With outcome'}),'Coverage as listings age','Contracts',fmt='%.0f',height=4.8)
note(f'At +6h, {int((p.h.eq(6)&p.live&p.valid&p.y.isna()).sum()):,} valid books lack binary outcomes by the cutoff. They can generate signals but cannot enter the scored return estimate.')"""),
('Calendar','Do all domains cover the same dates?',
'Calendar support differs across domains. Comparisons can mix changes in the exchange with changes in language. The common cutoff for labels and decisions is 00:00 UTC on December 28, 2026.',
"""q=cohort_table(p)
detail(q,'Quoted contracts by decision quarter, including unresolved markets')
s=x.groupby('domain').agg(first=('decision','min'),last=('decision','max'),weeks=('week','nunique'),events=('event','nunique'))
paired_plot(s[['weeks','events']].rename(columns={'weeks':'Opening weeks','events':'Venue events'}),'Effective evidence at six hours','Count','%.0f')
detail(s,'First and last scored observations')
detail(groups(x.assign(scope=np.where(x.extension,'Extension','Venue category')),'scope'),'Category-only analysis and the eight extension series')
note('Two extension series describe broader public commentary. Their ticker codes may identify a date instead of a phrase. The category-only comparison isolates this scope change.')
note('The archive does not establish when a speech actually started. A listing-age study can include in-play prices. No claim here depends on knowing a future broadcast time.')"""),
('Sensitivity','What could missing outcomes change?',
'For every valid quoted contract with no binary result, assign YES to obtain the lower gross gap and NO for the upper gap. These extreme cases bound missing labels only. A listing with no price remains outside both bounds.',
"""b=bounds(p[p.h==6])
compare_plot(b,'Range of gross gaps from unresolved labels','Cents per contract',height=5)
detail(b,'Endpoint assignments with events weighted equally')
note('Selection from missing books is separate. No bound here repairs delisted markets, unobserved quote revisions or late additions to the surviving catalog.')"""),
('Audit','What data can enter a decision?',
'Opening time, ticker, already listed siblings, completed hourly prices and same-hour activity are available to the signal. Results enter training only after recorded settlement. The next book is reserved for execution stress. No final volume, revised phrase text, settlement order or future event size enters ranking.',
"""assert not p.duplicated(['ticker','h']).any()
assert (p.bar<p.decision).all() and (p.opened<p.bar).all()
assert (x.decision<x.known).all() and (x.decision<x.closed).all()
detail(x[['ticker','opened','bar','decision','bid','ask','known']].sort_values('decision').head(15),'Inspect the first fifteen eligible timestamps')
note('These are point-in-time rules applied to historical records. Surviving timestamps cannot prove the contents of a live order book. Continue to OT-02 for price calibration.')""")]
B=[
('','How much extra did buyers pay for YES?',
'Define the optimism tax as the YES midpoint in cents minus 100 times the binary outcome. A positive gap is the maximum gross advantage of buying NO at the midpoint. It does not establish a behavioral bias.',HEAD+"\n"+CHECK+"\ndiagnostic(x)"),
('Calibration','Do low-probability contracts win as often as priced?',
'Bin the midpoint into ten left-inclusive bands. Inside each band average contracts within the venue event, then average events. Below the diagonal means fewer YES settlements than the price implied. Shading shows pointwise opening-week uncertainty in the gap. Suppress settlement intervals with fewer than ten weeks or fewer than five events represented on either outcome side. A bootstrap cannot recover unseen tail losses.',
"""b=bands(x)
reliability_plot(b)
detail(b,'Band estimates, weekly intervals and Holm corrections')
note(top(b,'gap'))"""),
('Domains','Where is the midpoint above the settlement rate?',
'Each domain has a different vocabulary, calendar and spread distribution. Intervals cluster correlated phrases by the week their event opened. Holm corrections apply across the displayed domains for each endpoint.',
"""d=groups(x,'domain')
g=d[['gap','gap_lo','gap_hi']].rename(columns={'gap_lo':'low','gap_hi':'high'})
plot_gain(g,'Gross optimism by domain','Midpoint less YES settlement · cents with 95% intervals','gap')
detail(d,'All domain tests and costs')
note(top(d,'gap'))"""),
('Book','Is the discrepancy outside the spread?',
'The NO ask is 100 minus the YES bid. The bid column measures the most a NO buyer could have earned before fees and slippage at that book. A midpoint gap inside the spread can reflect uncertainty about price.',
"""t=placebo(x)
compare_plot(t,'Calibration at each side of the book','Quoted YES price less settlement · cents',height=5.5)
detail(t,'Bid, midpoint and ask diagnostics')
note(f'{int((t["YES bid"]>0).sum())} domains show a positive gross advantage at the executable side before fees. There is no historical depth guarantee.')"""),
('Costs','What survives the trading friction?',
'Buy one NO at its displayed ask plus one cent, capped at one dollar. Charge the project’s rounded model fee of ceil(7 × cost × (1 − cost)) cents with cost in dollars. This is a standardized cost scenario, not a verified historical tariff.',
"""t=decompose(x)
costs(t)
detail(t,'Gross to net bridge in cents')
note(top(d))
plot_gain(d,'Buying NO after all modeled costs','Net cents per contract · opening-week 95% intervals')"""),
('Price bands','Does the longshot pattern survive costs?',
'Compare the gross bias with the after-cost result at the same price and on the same observations. The opposing YES trade faces its own ask, slippage and fee.',
"""compare_plot(b[['gap','net','yesnet']].rename(columns={'gap':'Gross bias','net':'Buy NO','yesnet':'Buy YES'}),'Trading both directions by YES midpoint','Cents per purchase',height=6)
note(top(b))
detail(b[['n','events','weeks','gap','half','fee','net','low','high','p_holm']],'Price-band execution and multiplicity')"""),
('Tail losses','Could a few YES outcomes wipe out the longshot return?',
'If NO wins repeatedly on cheap YES contracts, the observed mean can look safe. Subtract one or three additional dollar losses across the same event count. This is a stress in equivalent event units, not an estimate of the future frequency.',
"""l=longshots(x)
compare_plot(l[['net','one_more_loss','three_more_losses']].rename(columns={'net':'Observed','one_more_loss':'One extra loss','three_more_losses':'Three extra losses'}),'Longshot sensitivity by five-cent YES band','Net cents per event',height=4.8)
detail(l,'Observed YES rate and maximum break-even YES rate in percent')
note(f'{int((l.net>0).sum())} bands are positive as observed. {int((l.one_more_loss>0).sum())} remain positive after one extra dollar of loss. The exercise leaves prices and fees fixed.')"""),
('Reconciliation','How does this relate to the original 25¢ result?',
'The earlier screen selected five phrases by their final close timestamp. Its same-call reconstruction is an audit of hindsight selection. Those prices and selections are isolated from this pipeline.',
"""old=pd.read_csv(root/'combined/processed/eda_reprice.csv',index_col=0).iloc[[0,2,3]][['gap','net']]
compare_plot(old,'Historical audit only · same 21 earnings calls','Cents per contract',height=3.8)
note('Removing the final-close rank reduced net NO from +25.19¢ to +0.76¢. Dropping final volume next gave +0.81¢. Both clocks still depended on future close. The current listing-clock earnings sample has '+cap(x[x.domain=='Earnings'])+'.')
note('Continue to OT-03 to separate spread, price mix and observable attention proxies.')""")]
C=[
('','Which market conditions predict a larger gap?',
'Separate a descriptive pattern from a possible mechanism. Compare price, quote width, listing activity, code repetition and cross-domain differences. Prices and trading volume can respond to the same information as eventual speech.',HEAD+"\n"+CHECK),
('Price mix','Are the same price bands expensive in every domain?',
'Each cell is an event-weighted gross gap within a domain and price band. Blue indicates a positive gap. A dot means fewer than twelve venue events. These cells are exploratory and are excluded from the strategy search.',
"""heatmap(x,'band','gap','Gross optimism by YES midpoint · at least 12 events')
heatmap(x,'band','net','Net NO at the same prices and events')
note('A band can look overpriced in gross terms and still be uneconomic. Sparse cells remain hidden even when their average is large.')"""),
('Composition','Can the mix of prices, widths and dates explain the domain gap?',
'For each domain, reweight other domains to match its quarter, ten-cent price band and spread distribution. Require at least three outside events per cell. Start with unit event weights and report the fraction retained. Each comparison has a different reference population.',
"""v=vertical_controls(x)
compare_plot(v[['actual','reference']].rename(columns={'actual':'Within domain','reference':'Matched other markets'}),'Gross premium after aligning observed market conditions','Cents on common support',height=5.2)
detail(v,'Matching support, gaps, differences and net differences')
for domain in ['Earnings','Media','Sports']:
    if domain in v.index:
        row=v.loc[domain]
        note(f'{domain} retains {row.retained_pct:.0f}% of event weight. Its gap differs from the matched reference by {row.difference:+.2f}¢. This descriptive adjustment does not control for information revealed during speech.')"""),
('Concentration','Could one large series explain a domain?',
'Remove the largest series by event count in each domain. Repeat for every other series and record the range. Use event counts rather than realized performance to designate the largest contributor.',
"""d=dominance(x)
compare_plot(d[['all_gap','omit_largest']].astype(float).rename(columns={'all_gap':'All series','omit_largest':'Excluding largest'}),'Sensitivity to series concentration','Gross gap in cents',height=5.2)
detail(d,'Largest series, share of events and leave-one-series-out range')
j=timing_split(x)
detail(j,'Early and late calendar estimates by domain')
note('The gross gap stays positive after every single-series omission in '+(', '.join(d.index[d.gap_min.astype(float)>0]) or 'no domain')+'. The same net test is positive in '+(', '.join(d.index[d.net_min.astype(float)>0]) or 'no domain')+'. This checks concentration, not statistical significance.')"""),
('Media','Did the media premium survive a change in programs?',
'This follow-up was prompted by the first-pass results. Compare before and after July 1, 2026. Restrict to programs appearing on both sides of the split and hold each program’s share fixed at its pooled event count. This retrospective weighting is only for attribution.',
"""bridge,shows=media_bridge(x)
compare_plot(bridge[['mid','y']].rename(columns={'mid':'YES midpoint','y':'YES frequency'}),'Media prices and outcomes with the same program weights','Cents or percentage points',height=5.3)
detail(bridge,'The media gap from price to outcome and net NO')
detail(shows,'Events and gross gaps by series in each period')
before,after=bridge.loc['All · Earlier'],bridge.loc['All · Later']
note(f'The gross gap moves from {before.gap:+.2f}¢ to {after.gap:+.2f}¢. The price changes by {after.mid-before.mid:+.2f}¢ and YES frequency changes by {after.y-before.y:+.2f} points. The net NO estimate moves from {before.net:+.2f}¢ to {after.net:+.2f}¢.')
if '5+ each period · Later' in bridge.index:
    b,c=bridge.loc['5+ each period · Earlier'],bridge.loc['5+ each period · Later']
    note(f'Holding the same {int(b.series)} recurring series at constant weights gives {b.gap:+.2f}¢ early and {c.gap:+.2f}¢ later. Changes in individual phrases, speakers and information available at entry can still matter.')"""),
('Liquidity','How much of the pattern tracks the spread?',
'Use quote width as a proxy for disagreement or thin liquidity. The same width also enters the cost identity mechanically. Volume is the number of contracts traded during the completed candle, independent of lifetime volume.',
"""t=groups(x,'liquidity')
compare_plot(t[['gap','half','net']].rename(columns={'gap':'Gross gap','half':'Half-spread','net':'Net NO'}),'Quote width and the gross-to-net difference','Cents per contract',height=4.4)
detail(t,'Width bands with event counts')
d=groups(x,'active')
detail(d,'Contracts with and without same-hour trades')
note('Moving from tight to wide books changes net NO by '+f'{t.net.iloc[-1]-t.net.iloc[0]:+.2f}¢. This comparison mixes market selection and mechanical cost.')"""),
('Attention','Do frequently relisted codes attract a premium?',
'Use only the last ticker fragment. Count earlier listings with the same code during the previous 30 days, excluding simultaneous opens. New means never previously seen in this catalog and dormant means only older occurrences. Short codes can collide across different phrases.',
"""r=groups(x,'repeat')
compare_plot(r[['mid','y']].rename(columns={'mid':'Midpoint','y':'Realized YES'}),'How often did familiar codes settle YES?','Cents or percentage points',height=4.1)
detail(r,'Repetition buckets')
detail(groups(x,'breadth'),'Number of sibling listings already open at entry to the listing cohort')
detail(groups(x,'salient'),'Exploratory watch list of technology, economic and political ticker fragments')
note('Watch codes are AI, AINT, CHAT, GPT, OPEN, NVDA, INFL, TARI, TRUM, CRYP and BITC. Listing supply is an imperfect attention proxy. It cannot identify retail demand, social sentiment or news exposure.')"""),
('Controls','Which differences remain after matching market conditions?',
'Compare exposed and unexposed listings within the same domain, five-cent price band and width bucket. For the width comparison omit its own control. Fit one weighted within-cell contrast per hypothesis, assigning each event unit weight before matching. Remove cells with no overlap.',
"""m=matched(x)
plot_gain(m,'Adjusted difference in gross optimism','Exposed less comparison · cents with week-clustered 95% intervals','gap')
detail(m,'Common support, net differences and six Holm-adjusted tests')
note(f'{int((m.adjusted<.05).sum())} of six gap contrasts clear the approximate adjusted 5% threshold. Cluster-normal intervals are exploratory, especially with few weeks. The residual differences can still reflect specific speakers or calendar shocks.')"""),
('Robustness','Does the signal persist across calendars?',
'Split at July 1, 2026. The same contrasts are fitted independently in both periods. Different signs weaken any inference about a stable mechanism. This is a retrospective comparison.',
"""periods={k:matched(g) for k,g in x.groupby(np.where(x.decision<pd.Timestamp('2026-07-01',tz='UTC'),'Earlier','Later')) if len(g)>=40}
if len(periods)==2:
    v=pd.concat({k:a.gap for k,a in periods.items()},axis=1)
    compare_plot(v,'Matched contrasts in two calendar periods','Gross difference · cents',height=5)
    detail(pd.concat(periods),'Support and independence by period')
    note(f'{int((v.prod(axis=1,skipna=False)>0).sum())} contrasts have the same sign across both periods. Shared signs alone do not establish a repeatable effect.')
else:note('Insufficient coverage in both calendar periods.')
note('OT-04 holds the specific ticker fixed to examine changing prices over time.')""")]
D=[
('','Does optimism fade as the market matures?',
'Follow the same contracts for the first day and compare them with every available book. Price movement on a fixed ticker changes the observed gap one for one. The settlement outcome stays the same.',HEAD+"\n"+CHECK),
('Composition','How much of the movement comes from different contracts?',
'The changing panel accepts every usable price at each checkpoint. The fixed panel requires a usable quote at all five times. This future survival condition is diagnostic only. It is forbidden in entry decisions.',
"""t=path(p)
line_plot(t[['gap','fixed_gap']].rename(columns={'gap':'Available','fixed_gap':'Same five observations'}),'Gross gap over the listing day','Cents · hours after rounded open')
detail(t,'Coverage and price changes at each horizon')
note(f'{int(t.paired_n.iloc[0]):,} tickers survive all five checkpoints out of {int(t.contracts.iloc[0]):,} initially priced. The fixed-panel gap moves {t.fixed_gap.iloc[-1]-t.fixed_gap.iloc[0]:+.2f}¢ between +1h and +24h.')"""),
('Costs','Does a narrower book offset changing probabilities?',
'Compare the average premium, half-spread and modeled NO profit for the fixed set. Fees can change with price. A fall in the half-spread can improve the economics even while the premium shrinks.',
"""line_plot(t[['fixed_gap','fixed_half','fixed_net']].rename(columns={'fixed_gap':'Gap','fixed_half':'Half-spread','fixed_net':'Net NO'}),'Same contracts through the first day','Cents · hours after rounded open')
note(f'The half-spread moves {t.fixed_half.iloc[-1]-t.fixed_half.iloc[0]:+.2f}¢ while the net result moves {t.fixed_net.iloc[-1]-t.fixed_net.iloc[0]:+.2f}¢. A narrower book does not guarantee a profitable entry.')"""),
('Attrition','Did the tickers that disappeared have different opening odds?',
'Divide the first-hour books by whether they remain observable at hour 24. A difference at hour one is a direct warning about survivor bias. The split must never become a feature.',
"""v=attrition(p)
compare_plot(v[['mid','y','half']].rename(columns={'mid':'Price','y':'YES rate','half':'Half-spread'}),'Opening characteristics by future quote availability','Cents or percentage points',height=3.6)
detail(v,'Hour-one support and realized outcomes')
note('Short events may have ended. Other contracts simply stopped quoting. Both mechanisms change the observable sample.')"""),
('Repricing','Where does YES actually reprice?',
'Match only the first and last checkpoint, recovering pairs with missing intermediate observations. Intervals apply to the within-ticker change, averaged first within events and then across events.',
"""w=transition(p)
g=groups(w,'domain',value='change')
plot_gain(g,'YES midpoint change from hour 1 to hour 24','Later minus earlier · cents with weekly 95% intervals','change')
m=w.groupby(['domain','event'])[['change','cost_change','return_change']].mean().groupby('domain').mean()
detail(m,'Paired movement of price, half-spread and net NO')
note(f'The two-endpoint sample covers {len(w):,} pairs from {w.event.nunique():,} events. News, live speech and price discovery can all move the book.')"""),
('Reversal','Which opening price bands move the most?',
'Keep the original price band fixed. Conditioning on an extreme noisy opening quote can generate mechanical reversion, even without any change in sentiment.',
"""r=groups(w,'band',value='change')
plot_gain(r,'Repricing by original YES band','Change in midpoint · cents','change')
detail(w.groupby(['band','event'])[['mid','mid_end','y','half','half_end']].mean().groupby('band').mean(),'Starting and ending prices against the same outcome')
note('This panel cannot serve as a countdown to speech. OT-05 returns to the full six-hour opportunity set, including listings that disappear.')""")]
E=[
('','Could a NO buyer have collected the gap?',
'Compare immediate, delayed and resting-order scenarios without giving a free midpoint fill. Treat each displayed book as a one-share opportunity. OT-06 separately limits each policy to one order per event.',HEAD+"\n"+CHECK+"\ndiagnostic(x)"),
('Break-even','How much mispricing does a buyer need?',
'The NO ask is 100 minus the YES bid. At one cent of slippage and a rounded fee, a buyer needs a true YES probability below the YES bid less both costs. The actual fill at decision time is unknown.',
"""e=exits(x)
e['break_even']=e.bid-e.slip-e.fee
t=e.groupby(['domain','event'])[['break_even','y','net']].mean().groupby('domain').mean()
compare_plot(t[['break_even','y']].rename(columns={'break_even':'Break-even YES','y':'Realized YES'}),'Room for error by domain','YES probability in percent',height=5.3)
detail(t,'Net NO is break-even YES minus realized YES')
note('A positive difference requires the first bar to exceed the second. Settlement is used only to score this historical scenario.')"""),
('Friction','Does the result depend on a cent of slippage?',
'Stress the same one-share orders at zero, one, three and five cents of adverse movement from the NO ask. Recompute the fee after each change. Keep even extreme prices in the sample.',
"""s=fees_stress(x)
compare_plot(s,'NO returns under increasing slippage','Net cents per purchase',fmt=None,height=5.4)
detail(s,'Event-weighted costs for identical orders')
note(f'{int((s.iloc[:,0]>0).sum())} domains are positive with zero extra slippage and {int((s.iloc[:,2]>0).sum())} remain positive at three cents. These are unadjusted comparisons.')"""),
('Delay','Would the next hourly quote have helped?',
'Wait exactly one more completed hourly bar and one minute. Require a new valid book with trading still open at that point. Apply the same fee and slippage. Assign zero to an unavailable later order and keep its original opportunity in the average.',
"""a=e.groupby(['domain','event'])[['net','delay','delayed','cross','resting']].mean().groupby('domain').mean()
compare_plot(a[['net','delayed']].rename(columns={'net':'Immediate proxy','delayed':'Wait an hour'}),'Delay changes both price and participation','Net cents per original opportunity',height=5.3)
detail(a,'Delay and limit-cross rates are fractions of attempted orders')
note(f'{e.delay.mean():.1%} of the original contracts have a usable next book. A smaller loss can simply mean fewer purchases.')"""),
('Limit orders','Could posting a lower NO limit avoid paying the spread?',
'Set a limit one cent below the original NO ask. Count a hypothetical cross only if the next valid hourly ask is at or below that limit. Charge the limit price and the same conservative fee. Misses earn zero. We cannot see queue priority, intervening fills, size or maker status.',
"""compare_plot(a[['delayed','resting']].rename(columns={'delayed':'Delayed buy','resting':'Limit cross'}),'Observed next-book crosses under a one-cent improvement','Net cents per original opportunity',height=5.3)
b=e[e.cross]
detail(b.groupby('domain').agg(crosses=('ticker','size'),events=('event','nunique'),per_cross=('resting','mean'),original_gap=('gap','mean')),'Selection among hypothetical crosses')
note(f'Only {len(b):,} of {len(e):,} books cross the limit at the next observation. An adverse move in true probability can make a previously attractive order easy to fill.')"""),
('Selection','How different are the contracts that cross?',
'Compare eventual YES frequency with the original midpoint for both groups. These groups are formed after the decision. They help diagnose adverse selection and cannot be traded as signals.',
"""c=groups(e.assign(status=np.where(e.cross,'Limit crossed','No cross')),'status')
compare_plot(c[['mid','y']].rename(columns={'mid':'Original midpoint','y':'YES rate'}),'Settlement after a hypothetical cross','Cents or percentage points',height=3.7)
detail(c,'Original book and settlement outcomes by future cross')
note('No historical order is verified as filled. OT-06 tests a fixed set of decision rules with one unit of event risk before considering any prospective collection.')""")]
F=[
('','Can yesterday’s optimism predict a profitable order?',
'Fit a monthly calibration curve and a richer market-state model. Compare them with the raw midpoint and test five simple NO rules on identical post-warm-up opportunities. This is a chronological replay of previously studied data, with no untouched holdout.',HEAD+"""
a,fits=walk(p)
o=orders(a)
r=report(o)
s=scores(a)
note(f'The walk-forward panel contains {a.event.nunique():,} quoted events. The state rule attempted {int(r.loc["State ≥5¢","orders"]):,} orders and earned {r.loc["State ≥5¢","net"]:+.2f}¢ per resolved opportunity including skips. Keep the study in research.')"""),
('Folds','What information was available at each refit?',
'Freeze coefficients on the first UTC day of the event opening month. Require at least 100 prior events and both decision and settlement strictly before the cutoff. All later batches of that event retain its original model. Weight each training event equally.',
"""curve=fits[fits.model=='Curve'].set_index('fold')
line_plot(curve[['events','rows']].rename(columns={'events':'Events','rows':'Contracts'}),'Training evidence available at each monthly cutoff','Resolved observations',zero=False)
detail(fits,'Training cutoffs, latest label timestamps and fitted coefficients')
note('Both logistic models use the market log odds as a fixed offset and a ridge penalty of 10. Curve adds an intercept, log odds and their absolute value. State adds domain, width, same-hour flow, new and recent code history, breadth and a width interaction. The penalty and threshold are fixed research choices.')"""),
('Forecasts','Does conditioning on market state improve forecasts?',
'Brier score is the mean squared error of YES probability. Lower is better. Measure paired improvement over raw price for the same contracts and resample whole opening weeks. Bias is forecast minus realized YES in percentage points.',
"""plot_gain(s,'Forecast gain versus the displayed midpoint','Brier improvement × 1,000 · weekly 95% intervals','gain')
note(f'Raw Brier is {s.at["Raw","Brier"]:.4f}, Curve is {s.at["Curve","Brier"]:.4f} and State is {s.at["State","Brier"]:.4f}. Better calibration can still leave less value than the cost of a trade.')
detail(s,'Brier score, log loss, bias and interval estimates')"""),
('Orders','Which policies cover the actual cost hurdle?',
'Always NO takes the first valid book. The longshot and tight rules require YES in [10,30) cents or a spread at most three cents respectively. Model rules require at least five cents of estimated profit after costs. Within simultaneous candidates take the highest model edge, then the lowest ticker hash. Each rule stops after one attempt per event.',
"""plot_gain(r,'NO returns on the common event opportunity set','Cents per opportunity · opening-week 95% intervals')
detail(r,'Orders, unresolved attempts, skips, results per purchase and five Holm-adjusted tests')
note('Events without a qualifying trade earn zero. Unresolved attempts are pending and excluded from realized averages. They consume the event slot. The five tests use bootstrap standard errors and approximate two-sided normal probabilities.')"""),
('Stress','Is the order result robust to execution assumptions?',
'Keep the same orders and stress the next hourly ask or one-cent improved limit. The additional delay can miss short-lived contracts. A successful next-book cross does not establish that an order was filled.',
"""compare_plot(r[['net','delayed','resting']].rename(columns={'net':'Immediate proxy','delayed':'Wait an hour','resting':'Limit cross'}),'Execution stress on identical signals','Cents per resolved event including skips',height=4.8)
note(f'{int(((r.net>0)&(r.delayed>0)&(r.resting>0)).sum())} policies have positive point estimates in all three scenarios. This is a sensitivity check, not a live return estimate.')"""),
('Calendar','Did profits depend on one period?',
'Accumulate the resolved outcomes by opening-week month. The chart attributes each eventual result to its originating cohort. It is not a marked-to-market equity curve.',
"""cumulative(o)
detail(regimes(a[a.score]),'Raw gap and NO returns by decision quarter')
detail(o.groupby(['rule','domain']).agg(opportunities=('event','size'),orders=('attempt','sum'),pending=('pending','sum'),cents=('net','mean')),'Return concentration by policy and domain')
note('Changing venue coverage, vocabulary and delayed resolutions can all produce apparent regime changes.')"""),
('Dependence','What if related markets move together?',
'Cluster by opening week and then by recurring series. Omit one series at a time from the evaluation of State forecasts without refitting the model. The series sensitivity cannot remove shocks shared across different tickers.',
"""s2=report(o,'series')
plot_gain(s2,'Same order economics with series-level uncertainty','Net cents per opportunity · series bootstrap')
d=series_check(a)
detail(pd.concat([d.head(5),d.tail(5)]).to_frame('State gain × 1,000'),'Extremes when one series is omitted from scoring')
detail(support(x),'Unconditional NO sensitivity by event, opening week and series')
note(f'State forecast gain ranges from {d.min():+.2f} to {d.max():+.2f} thousandths after omitting individual series. This is a repeated exploratory evaluation.')"""),
('Decision','What evidence would justify a prospective test?',
'Require a positive lower bound after costs and multiplicity, stable delayed returns, independent series support and live quote-depth verification. Freeze any prospective rule before observing new settlements. Do not promote a policy on a positive historical estimate alone.',
"""ok=(r.low>0)&(r.adjusted<.05)&(s2.low>0)&(r.delayed>0)&(r.scored>=100)
note(f'{int(ok.sum())} of five policies meet the numerical screen including at least 100 scored orders. No policy has verified live fills. No paper account, scanner or RT rule has been changed.')
detail(o[o.attempt].sort_values('decision').head(25),'First 25 simulated decisions across rules')
note('Candidate explanations include disagreement, scarce liquidity, informative trading and venue selection. To distinguish them, capture live quote size, rule versions, timestamped speech starts and independent attention measures before entry.')""")]
if __name__=='__main__':
    import sys,subprocess
    if len(sys.argv)==1:
        for n in range(1,7):
            subprocess.run([sys.executable,'-m','optimism.books',str(n)],check=True)
        sys.exit(0)
    for i,(label,sections) in enumerate(zip(['Market structure','Calibration','Conditional optimism','Price evolution','Execution','Validation'],[A,B,C,D,E,F]),1):
        if i!=int(sys.argv[1]):continue
        print('OT',i,flush=True)
        publish(i,'Optimism tax · '+label,sections)
