"""Publish MP in new processes using the shared notebook and HTML renderer."""
from mentions.build import build
import sys,subprocess
SETUP="""from pathlib import Path
import sys
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'mentions_pit/collect.py').is_file())
sys.path.insert(0,str(root))
sys.path.extend([str(root/'.venv/plot_libs'),str(root/'.venv/audit_libs')])
from mentions_pit.views import *
u,e,t=load()
"""
A=[
('','How much of each contract’s life is observable?',
'The archive now spans each recorded listing through close or January 2, 2027 at 00:00 UTC, whichever came first. A successful request can return no price. Count actual observations separately from elapsed hours.',
"""badges(('Contracts',display_count(len(u))),('Events',display_count(u.event.nunique())),('Hourly records',display_count(u.hours.sum())),('Beyond 25 hours',display_count((u.latest>u.opened.map(lambda d:d.timestamp())+90000).sum())))
note(f'{sum(u.closed>END):,} contracts have a recorded close beyond the cutoff and therefore have only partial lifecycles. The inventory is frozen to OT. Later listings outside that universe are excluded.')"""),
('Universe','Which markets needed more history?',
'Join the cached first 25 hours to subsequent requests without overlapping endpoints. Split very long ranges into windows shorter than the venue limit. Keep unmatched and unresolved markets visible. Rechecking metadata never changes the original universe.',
"""a=u.assign(extension=u.windows.gt(1),censored=u.closed.gt(END),empty=u.hours.eq(0)).groupby('domain').agg(listings=('ticker','size'),events=('event','nunique'),extension=('extension','sum'),censored=('censored','sum'),empty=('empty','sum'),labels=('y','count'))
compare_plot(a[['listings','extension']],'Contracts with a requested extension','Contracts',fmt='%.0f',height=5)
detail(a,'Inventory, right-censoring and empty histories by domain')
assert u.received.eq(u.windows).all()
note(f'The archive includes {u.received.sum():,} requested segments including cached first-day files. {a["empty"].sum():,} contracts have no completed hourly record inside the observation window.')"""),
('Prices','Are both sides of the book observable?',
'Count whole UTC hours through the recorded end of the window. A two-sided book requires the YES bid to be positive and below the ask, with the ask below 100¢. A trade is neither necessary nor sufficient for a valid quote.',
"""b=u.merge(book_sample(),on='ticker',how='left',validate='1:1')
g=b.groupby('domain')[['possible','observed','two_sided','traded']].sum()
r=100*g[['observed','two_sided','traded']].div(g.possible,axis=0)
compare_plot(r.rename(columns={'observed':'Observed','two_sided':'Two-sided','traded':'Traded'}),'What survives the hourly quote requirements?','Percent of possible hour endpoints',height=5.5)
detail(g,'Hour counts before and after requiring usable books')
note(f'{g.two_sided.sum()/g.possible.sum():.1%} of possible endpoints contain valid two-sided prices. Missing hours are never populated from a future price or assigned zero return.')"""),
('Example','What changes beyond the old cutoff?',
'The dashed line marks the end of the original download. The new archive retains bid, ask and trade open, high, low and close, plus volume and open interest. Prices are cents. Each timestamp is the end of a completed hourly bar.',
"""timeline(u)
detail(u[['ticker','opened','closed','known','windows','hours','possible']].head(20),'Examples of coverage and exchange timestamps')"""),
('Availability','How does usable coverage change with listing age?',
'Use separate fixed elapsed horizons. At each checkpoint wait one minute after the completed bar. Exclude an already closed contract or an event with a published result. Drop decisions that leave their assigned calendar window.',
"""v=read()
a=byclock(v,'Age')
compare_plot(a[['contracts','labeled']].rename(index=lambda h:f'+{h}h'),'Valid books and labels released by the partition cutoff','Contracts',height=5,fmt='%.0f')
detail(a,'The group and contract denominators at each age')
losses=pd.read_csv(P/'attrition.csv')
detail(losses[losses.clock.eq('Age')],'Excluded slots by age, partition and reason')
note('A thinner sample at longer horizons can reflect short markets or missing books. These observations can include live speech. For lead time before an event use the separate clock in MP-02.')""")]
B=[
('','Which start times could a trader have known?',
'Separate the best surviving schedule from the announcement a trader could have used. A sports play is independent evidence about gameplay. It cannot establish when a commentator began speaking.',
"""badges(('Events',display_count(len(e))),('Kalshi links',display_count(e.scheduled.count())),('Timed candidates',display_count(t.event.nunique())),('First plays',display_count(e.play.count())))
note('A timed candidate has at least one published-schedule checkpoint after listing and before the archive cutoff. Book and settlement gates still apply. No price, final close or trade timestamp substitutes for a missing start.')"""),
('Sources','Which domains have documented schedules?',
'Use direct and related ticker links from exchange milestone pages. Retain the source path, update time and every observed revision. The displayed ledger prefers direct links. Only direct, dated, non-tentative versions or dated league publications can authorize advance forecasts.',
"""d=e.groupby('domain').agg(events=('event','size'),linked=('scheduled','count'),announced=('announced_start','count'),plays=('play','count'))
d['timed']=t.groupby('domain').event.nunique().reindex(d.index,fill_value=0)
compare_plot(d[['events','linked','timed']],'From venue event to a timestamp-eligible checkpoint','Events',height=5.5,fmt='%.0f')
detail(d,'Separate coverage for league publications and play clocks')
note('Some questions cover a whole month or an unspecified appearance. Even a linked exchange milestone does not guarantee a unique speech start.')"""),
('Revisions','Why discard an apparently exact timestamp?',
'A milestone last changed after its scheduled start cannot prove a trader knew the time beforehand. For each proposed decision, replay only surviving versions timestamped strictly earlier. Never carry a later correction backward.',
"""loss=e.eligibility.value_counts().to_frame('events')
compare_plot(loss,'Status of the latest surviving exchange record','Events',height=4.6,fmt='%.0f')
detail(pd.crosstab(e.domain,e.eligibility),'Primary and related-only links, tentative times and timing failures')
q=e[e.updated.notna()].copy()
q['updated_month']=q.updated.dt.strftime('%Y-%m')
detail(q.groupby('updated_month').agg(events=('event','size'),dated=('scheduled','count')),'Concentration of exchange update timestamps by month')
note(f'{int((e.updated>=e.scheduled).sum()):,} links carry updates at or after the scheduled start. Earlier versions erased by the venue cannot be reconstructed from the latest record.')"""),
('Announcements','What can the original schedules recover?',
'Match the dated NBA national TV and NFL weekly schedules on the ticker date and both team codes. Read the Eastern time column with daylight saving applied. Allow a conservative publication lag. These are original scheduled starts, which can be moved afterward.',
"""league=e[e.announced_start.notna()].copy()
league['delta']=(league.scheduled-league.announced_start).dt.total_seconds()/60
league['same']=league.delta.eq(0)
b=league.groupby('series').agg(original=('event','size'),comparable=('delta','count'),same=('same','sum'))
compare_plot(b,'Original schedule versus surviving exchange time','Events',height=3.7,fmt='%.0f')
detail(league[['event','announced_start','scheduled','delta','announcement']],'Differences in minutes and source page')
note('The release is a genuine prior calendar but not a complete revision history. A conflicting later schedule is never used to retroactively cancel an earlier forecast.')"""),
('Actual play','How close is the schedule to the observed start of play?',
'Match public ESPN game records and MLB pitch data by date and unambiguous team pair. Use only a qualifying opening play with a wall-clock timestamp. These fields never enter forecasts. Broadcasts, press conferences and earnings calls require different independent sources.',
"""g=e[e.play.notna()&e.game_scheduled.notna()].copy()
g['lag']=(g.play-g.game_scheduled).dt.total_seconds()/60
v=g.groupby('series').lag.agg(['size','median','min','max'])
compare_plot(v[['median']].rename(columns={'median':'Median delay'}),'First recorded play relative to the game schedule','Minutes',height=5.4)
detail(v,'Game-level timing discrepancies by series')
detail(g[['event','method','game_scheduled','play','first_play_type','lag','url']],'Match method, play clock and source URL')
timing=read()[['event','clock','h','decision']].drop_duplicates().merge(g[['event','play']],on='event',validate='m:1')
timing['in_play']=timing.decision>=timing.play
diagnostic=timing.groupby(['clock','h']).agg(events=('event','nunique'),decisions=('event','size'),after_start=('in_play','sum'))
detail(diagnostic.reset_index(),'Independent check · event decisions at or after the first play')
advance=timing[timing.clock=='Before']
note(f'{advance.in_play.sum():,} of {len(advance):,} matched advance decisions came at or after the first recorded play. Play timestamps never shift decisions or filter the scorecard. Commentary can start earlier.')"""),
('Decisions','Which horizons retain a usable price?',
'Require a completed bar at the exact latest hour at least 60 seconds before the decision. If the book is invalid or missing, abstain. Each lead time is its own forecast and never an independent replication of the same event.',
"""a=byclock(read(),'Before')
a['timed']=t.groupby('h').event.nunique()
compare_plot(a[['timed','events']].rename(columns={'events':'Valid book'},index=lambda h:f'T−{h}h'),'Timestamp eligibility and observed books','Events',height=6,fmt='%.0f')
detail(a,'Available quotes, groups and labels at each lead time')
detail(t.sort_values('decision').head(25),'Inspect the first time-qualified schedule versions')
note('MP-03 keeps all observations for one related group in one chronological partition. A small number of recurring issuers or broadcasts can dominate an advance horizon.')""")]
C=[
('','Can a fitted price correction generalize to later events?',
'Compare a raw market midpoint with two fixed recalibrations. Choose on validation only and refit once at the test boundary. Earlier research has already examined historical outcomes, so a truly prospective test still requires new data.',
"""v=read()
m=pd.read_csv(P/'metrics.csv')
fits=pd.read_csv(P/'fits.csv')
badges(('Training ends','Aug 31'),('Validation ends','Oct 31'),('Test starts','Nov 1'),('Scored forecasts',display_count(m.loc[m.stage=='test','scored'].sum())))
note('Dates refer to 2026 in UTC. The test ends just before January 2, 2027. A repeated observation of the same contract at another horizon is another forecast, not an independent event.')"""),
('Partitions','How do we keep related decisions together?',
'Group by the earliest known listing for a venue event, then link overlapping milestones and mapped broadcast segments. Use those links only for separation and weighting. Leave decisions crossing into a new calendar partition in the exclusions. A label has to settle strictly before the fit date.',
"""z=pd.read_csv(P/'split_map.csv')
s=z.groupby(['domain','partition']).cluster.nunique().unstack(fill_value=0).reindex(columns=['train','validation','test'])
compare_plot(s,'Related groups by first listing','Groups within domain',fmt='%.0f',height=5.5)
detail(s,'Group counts before quote screening')
detail(pd.read_csv(P/'attrition.csv').query('reason=="Crossed boundary"'),'Later decisions quarantined at partition boundaries')
note('An earlier October 15 test boundary would have produced zero timing-qualified validation events in the initial calendar audit. The boundary was set to November 1 before model fitting. Distribution shifts across these partitions limit claims of generalization.')"""),
('Support','Where do we have enough settled examples?',
'Use only observations with a known binary outcome at each reporting boundary. Labels released during validation may be used for the November refit even if they were unavailable in September. A missing outcome is never a NO.',
"""fold_plot(v,'Age')
fold_plot(v,'Before')
detail(pd.read_csv(P/'support.csv'),'All usable books versus known outcomes by clock')
mix=v[v.clock=='Before'].groupby(['domain','partition']).event.nunique().unstack().reindex(columns=['train','validation','test']).fillna(0).astype(int)
detail(mix,'Scheduled sample · unique events across horizons')
note(f"Sports account for {mix.loc['Sports','train']} of {mix.train.sum()} scheduled training events and {mix.loc['Sports','test']} of {mix.test.sum()} test events. This shift limits generalization. The two clocks use different samples.")"""),
('Selection','What was fitted before each test forecast?',
'Curve applies a penalized adjustment to the intercept and slope of the market log odds. Book also uses current spread and log hourly volume. The ridge penalty is 10 and each related group has weight one. Never pool clocks or lead times.',
"""sel=fits[fits.stage=='validation'].pivot_table(index=['clock','h'],columns='model',values='brier')
detail(sel,'Validation Brier loss · lower is better')
detail(fits,'Fit cutoffs, last training labels, group counts and coefficients')
q=m[m.stage=='test'].groupby(['clock','chosen']).size().unstack(fill_value=0)
compare_plot(q,'Rule selected by validation at each horizon','Number of horizons',fmt='%.0f',height=3.8)
note('Require 30 training groups, both outcomes and ten validation groups. Fall back to Market when support is insufficient. The test score never selects a model.')"""),
('Age test','How well do the listing-age forecasts transfer?',
'Compute the paired reduction in mean squared probability error on later outcomes. A positive value favors the selected challenger. Average within related groups, then resample whole opening weeks 4,000 times. Intervals are pointwise and omit refit uncertainty.',
"""benchmark('Age',m)
note('A listing-age model may observe information released during the speech. Do not label these forecasts pre-event.')"""),
('Advance test','Can we improve the scheduled pre-event price?',
'Apply the same model selection rule to the schedule-qualified sample. Use no realized game clocks, closing prices, revised schedules after the decision, or future trading volume as features. Suppress intervals with fewer than ten weeks or thirty scored groups.',
"""benchmark('Before',m)
detail(m,'Both clocks and stages · unscaled Brier, bias and log loss')
note('These are probability diagnostics. They do not verify live availability, execution, fees or profitability. Preserve a new forward cohort before any deployment decision.')"""),
('Audit','Can another researcher reproduce the information set?',
'The raw quotes, update evidence, schedule ledger, observation table, labels and model outputs remain separate. Model inputs expose only the decision key, clock, horizon, midpoint, width and completed-hour volume.',
"""assert v.groupby('cluster').partition.nunique().max()==1
assert (v.bar<v.decision).all()
assert (v.loc[v.clock.eq('Before'),'updated']<v.loc[v.clock.eq('Before'),'decision']).all()
detail(v[['ticker','partition','clock','h','updated','bar','decision','known']].head(20),'Timestamp examples for the first twenty rows')
note('Run python -m mentions_pit.check from the repository root to compare the history with OT, replay model selection, remove all test observations and perturb unreleased labels. Historical model selection remains separate from any trading account.')""")]
if __name__=='__main__':
    if len(sys.argv)==1:
        for n in range(1,4):subprocess.run([sys.executable,'-m','mentions_pit.books',str(n)],check=True)
    else:
        n=int(sys.argv[1])
        sections=[A,B,C][n-1]
        build('MP'+str(n),[row[1:] for row in sections],setup=SETUP,subtitle='Mentions · '+['Lifecycle history','Start-time evidence','Train, validation and test'][n-1],custom_topics={i:a[0] for i,a in enumerate(sections) if i})
