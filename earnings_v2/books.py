"""Executable reports with the same renderer as EM/MN."""
import sys
from mentions.build import build
SETUP="""from pathlib import Path
import sys
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'earnings_v2/model.py').is_file())
sys.path.insert(0,str(root))
sys.path.append(str(root/'.venv/plot_libs'))
from earnings_v2.analysis import *
f,u,t=data()
late=f[f.late].copy()
meta=json.loads((P/'corpus.json').read_text())
"""
CORPUS=[
('Can we forecast a phrase before anyone lists it?',
 'Start from company calls, including firms outside the trading sample. Forecast occurrence in a whole transcript first. Then estimate the chance of a qualifying mention under exchange rules in EB-02.',
 """calls=pd.read_csv(P/'calls.csv',keep_default_na=False)
a=pd.read_csv(P/'language_test.csv')
calls['linked']=calls.symbol.isin(market().group)
badges(('Usable calls',f'{len(calls):,}'),('Symbols',calls.symbol.nunique()),('Outside market symbols',f'{(~calls.linked).sum():,}'),('Language tasks',meta['tasks']))
note('Research only. The archive is a snapshot released in December 2025. All market predictions start after publication. Earlier language tests describe that archive retrospectively.')"""),
('What does the archive cover?',
 'Use all available issuer histories. Remove rows without a symbol, calls under 5,000 characters, repeated transcript hashes and duplicate issuer dates. Link symbols only to describe coverage.',
 """annual=calls.groupby([calls.day.str[:4], 'linked']).size().unstack(fill_value=0)
annual.columns=['Outside market symbols','Overlapping symbols']
line_plot(annual,'Most training material comes from outside the venue sample','Calls in the archive',False)
detail(annual,'Calls by calendar year and symbol overlap')
note(f'Of {meta["source_rows"]:,} rows, {meta["source_rows"]-len(calls):,} were removed. The archive runs from {meta["first"]} to {meta["last"]}. Both endpoint years are incomplete. Index membership and missing calls can bias coverage.')
note('<a href="https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c">Pinned transcript release</a> · SHA-256 verified. No transcript text appears in these outputs.')"""),
('How much history does a company have?',
 'A long archive need not imply a deep history for a particular company. Measure the number of earlier calls before deciding how much weight to put on the most recent quarter.',
 """n=calls.groupby('symbol').size()
buckets=pd.cut(n,[0,3,7,11,19,39,1000],labels=['1–3','4–7','8–11','12–19','20–39','40+'])
plot_bar(buckets.value_counts(sort=False),'Depth by issuer across the archive','Symbols','%.0f')
note('Market inputs use the latest twelve available calls. A missing issuer falls back to broad phrase prevalence. Coverage is a separate feature. A missing transcript is never coded as a negative observation.')"""),
('How does the broader language distribution differ by topic?',
 'Count a phrase once per call for occurrence. Use normalized word boundaries, slash alternatives, simple plurals and possessives. A fixed dictionary groups 322 financial expressions into 16 themes. All listed terms can be counted independently without changing these tasks.',
 """from earnings_v2.corpus import TOPICS
z=np.load(P/'counts.npz')
ix={term:i for i,term in enumerate(z['keys'])}
rows={}
for name,terms in TOPICS.items():
    hits=z['counts'][:,[ix[k] for k in terms.split('|')]]>0
    rows[name]=[100*hits.mean(),100*hits.any(axis=1).mean(),hits.shape[1]]
themes=pd.DataFrame(rows,index=['Average phrase','Any in topic','Terms']).T.sort_values('Average phrase',ascending=False)
plot_bar(themes['Average phrase'],'Frequency of an average dictionary phrase by topic','Share of calls containing the phrase (%)','%.1f')
detail(themes,'Average frequency, theme coverage and vocabulary size')
note('An analyst question can trigger a transcript hit even if management never says the word. Operator and analyst turns are included. A later model learns from actual outcomes, but speaker attribution remains unresolved.')"""),
('Does a previous mention persist?',
 'For each eligible call, sample 24 dictionary phrases without replacement using seed 3426. Count only earlier calls before the start of its quarter less fourteen days. Shrink the recent rate toward the prior two-year language distribution with two observations of prior weight.',
 """bins=pd.cut(a.rate4,np.linspace(0,1,6),include_lowest=True)
tab=a.groupby(bins,observed=True).agg(actual=('y','mean'),predicted=('transfer','mean'),pairs=('y','size'))
compare_plot(100*tab[['actual','predicted']],'Historical occurrence and next-call language','Percent · bands of smoothed four-call frequency',fmt='%.1f')
detail(tab,'Frequency bands in the 2024–25 language test')
note('A phrase’s history is measured before each target. For unseen issuers the two-year rate and zero coverage stand in for prior calls. The prediction target here is a word in a transcript.')"""),
('Can the model beat a four-call average?',
 'Train on 2017–23, then score 2024 through May 2025. The tree model estimates nonlinear persistence from prior hits, four-, eight- and twelve-call rates, repetition, recency, topic breadth and changing usage. Use 85 boosting rounds, nine leaves per tree, a minimum of 180 examples per leaf and no random validation split.',
 """s=lang_score(a)
s.index=['Broad prevalence','Four-call estimate','Boosted language']
plot_bar(s.Brier,'Next-call prediction on unseen dates','Brier loss · lower is better','%.4f')
detail(s,'Point estimates including log loss and probability bias in points')
note(f'Across {len(a):,} pairs from {a.id.nunique():,} later calls, the language model reduces Brier loss by {100*(1-s.Brier.iloc[2]/s.Brier.iloc[1]):.1f}% against the four-call benchmark. Each call contributes 24 phrases. The test vocabulary differs from exchange listings.')
note('The archive became public later. These scores test language persistence and cannot establish a tradable historical return. Refit on all training and test calls only for post-publication market forecasts.')"""),
('How much does language cover once a phrase is listed?',
 'The gap between the final transcript and the market period limits how current the forecast can be. Distinguish issuer coverage from prior listings for the exact company and phrase.',
 """coverage=pd.crosstab(np.where(f.coverage>0,'Transcript','No transcript'),np.where(f.pair_n>0,'Prior pair','New pair'))
compare_plot(coverage,'Transcript history often exists for a new contract','Scored contracts',fmt='%.0f')
detail(coverage,'Overlap of historical market and transcript support')
note(f'Of {len(f):,} scored contracts, {int((f.coverage>0).sum()):,} have issuer transcripts. No historical transcript from after May 2025 enters the model. Exact symbol linkage can miss renames and does not resolve all ticker reuse.')""")]
MODEL=[
('Can language improve an earnings base rate?',
 'Predict YES without reading a quote. Compare every eligible binary phrase, including contracts that never have a usable six-hour book. The main comparison uses calls first listed from October through December 2026.',
 """s=scores(late,MODELS+['Frozen'])
badges(('Late calls',late.event.nunique()),('Late contracts',f'{len(late):,}'),('Base Brier',f'{s.at["Base","Brier"]:.4f}'),('V2 Brier',f'{s.at["V2","Brier"]:.4f}'))
note('V2 combines two estimates in equal parts, a regularized logistic regression and a shallow boosted tree model. Both estimate exchange settlement. Language is learned separately on the wider corpus in EB-01.')"""),
('Which information is available on each forecast date?',
 'Freeze coefficients and historical inputs at the first UTC day of the event’s listing month. Read the current issuer and phrase when it opens. Historical calls enter training only after their last contract settles. A call carries one unit of weight divided among its eligible phrases.',
 """folds=f.groupby('month').agg(training=('n_train','first'),scored=('event','nunique'),contracts=('ticker','size'),asof=('asof','first'),last_label=('fit_through','max'),attention_end=('through','max'))
assert (folds.last_label<folds['asof']).all()
line_plot(folds[['training','scored']],'Fully settled training calls and new forecast calls','Calls',False)
detail(folds,'Monthly forecast ledger with UTC cutoffs')
note('Require 50 training calls after the archive release. The first 67 calls provide the initial warmup cohort. Model features for each training example retain that row’s original information date. Listing dates and wording are reconstructed from the venue export.')"""),
('How does historical usage become a probability?',
 'Begin with smoothed issuer, phrase and issuer–phrase frequencies. The original Base uses prior weights of 32, 8 and 3 respectively. V2 adds counts, transfer forecasts, call history and related language. The transfer prediction is a feature because full transcript hits and qualifying mentions have different meanings.',
 """a=late[late.coverage>0].copy()
g=a.groupby(pd.cut(a.transfer,np.linspace(0,1,6),include_lowest=True),observed=True)
rates=g[['transfer','V2','y']].mean().rename(columns={'transfer':'Transcript','y':'Settlement'})
compare_plot(100*rates,'From archive predictions to listed outcomes','Percent · descriptive contract means by language probability',fmt='%.1f')
detail(g.size().rename('contracts').to_frame(),'Contracts in each band')
note('The language-only addition also changes scaling, regularization and history support. Treat its improvement against the original Base as a bundle. Later comparisons add one block to the same logistic recipe.')"""),
('What counts as related language?',
 'For each mapped phrase measure the fraction of other terms in its theme that appeared in each prior call. Remove the target alternatives. Compare recent breadth to the twelve-call average, and add the change in general usage across two historical years.',
 """g=f.groupby('topic').agg(contracts=('ticker','size'),calls=('event','nunique'),breadth=('topic_use','mean'),change=('topic_delta','mean'))
plot_bar(g.drop('Unmapped').contracts.sort_values(ascending=False),'Dictionary coverage across listed topics','Contracts','%.0f')
detail(g,'Theme support and average breadth')
note(f'{int(f.topic_known.sum()):,} of {len(f):,} phrases map to a topic. A coverage flag distinguishes missing mappings from observed zero breadth. The dictionary is interpretable and limited. Vocabulary was chosen with prior research knowledge.')"""),
('Do listing activity and public attention add information?',
 'Compute log changes in a phrase’s or theme’s share of calls listed over 28 days versus the earlier 84, using all recorded listings including unresolved ones. Compare Wikipedia edits over 14 days with a 14-day equivalent from the earlier 56. End all windows three days before month start. Clip each log ratio to ±3.',
 """monthly=f.groupby('month').agg(topic=('topic_known','mean'),edits=('edit_known','mean'))
line_plot(monthly*100,'How much of the menu can we measure?','Share of contracts (%)',False)
detail(monthly,'Topic and Wikipedia availability')
note(f'{int(f.edit_known.sum()):,} contracts map to the 35 archived Wikipedia topics. Only public revision timestamps count. Editing activity can reflect controversy, maintenance or spam. It is an imperfect attention proxy. Deleted revisions and changes of article title remain risks.')
note('Listing activity measures the exchange’s editorial choices. No market quote, final volume, close ranking, present-day traffic count or undated social metric enters a probability.')"""),
('Which features improve the forecast?',
 'Read the first five rows as sequential logistic comparisons. Mapping adds only an indicator for a Wikipedia match. The last two compare whole ensembles, including the effect of all attention inputs together. Resample the same listing weeks for each paired comparison.',
 """adds=ablate(late)
forest(adds,'Incremental forecast accuracy · late calls','Brier loss reduction × 1,000 · positive favors the addition')
detail(adds,'Paired intervals from 5,000 weekly resamples')
note('The largest improvement comes from the language model and revised history features. The interval for the combined attention block crosses zero. These exploratory comparisons share observations and do not correct for multiple testing.')"""),
('Does the model avoid extreme probabilities?',
 'The logistic model standardizes within each training fold, clips inputs to four standard deviations and penalizes coefficients. The boosted challenger uses 75 rounds, six leaves per tree, minimum leaf size 65 and L2 regularization. The fixed blend limits dependence on either model.',
 """reliability_plot(late,['V2','Base'],'Settlement frequency by forecast band · late calls')
cal=calibration(late)
detail(cal,'V2 weighted calibration and band sizes')
note(f'V2 predicts YES {abs(s.at["V2","gap"]):.2f} points {"below" if s.at["V2","gap"]<0 else "above"} observed frequency on average. Each event contributes one unit across bands. Sparse endpoints can be unstable. Read the support table before interpreting extremes.')"""),
('How much does a fixed model lose?',
 'Freeze training labels, history, topic and attention features at October 1. Apply the frozen model to the same later contracts. This checks whether refitting after October is driving the result.',
 """plot_bar(s.loc[['Base','Language','Attention','Boost','V2','Frozen'],'Brier'],'Monthly updates versus an October freeze','Brier loss · lower is better','%.4f')
detail(s,'All late models, average error in points and gain in thousandths versus Base')
note(f'Frozen Brier {s.at["Frozen","Brier"]:.4f} versus {s.at["V2","Brier"]:.4f} with monthly updates. October contributes {int(late[late.month=="2026-10"].event.nunique())} of {late.event.nunique()} calls, so this test has little power to distinguish update rules.')""")]
VALID=[
('Where does the earnings model hold up?',
 'The first test is probability accuracy on all eligible phrases. The second compares with a later quote on exactly matched contracts. The third simulates one purchase per call. A gain in the first test does not ensure a profitable order.',
 """s=scores(f)
l=scores(late,MODELS+['Frozen'])
badges(('Rolling calls',f.event.nunique()),('Contracts',f'{len(f):,}'),('Late Brier reduction',f'{l.at["V2","skill_pct"]:.2f}%'),('Quoted calls',t.event.nunique()))
note('The primary late window was already examined in MN. Treat these results as historical research. The benchmark refits Base on the same post-release training universe, which differs from the earlier quoted-only MN replay.')"""),
('Is the improvement stable across listing dates?',
 'Score squared probability error and log loss before averaging across calls. A correct confident forecast earns low loss. The monthly chart uses the full menu and includes a single December call.',
 """m=pd.DataFrame({k:scores(x,['Base','V2']).Brier for k,x in f.groupby('month')}).T
line_plot(m,'Out-of-sample loss by listing month','Brier loss · lower is better',False)
detail(s,'All rolling scores relative to the refitted Base')
detail(l,'Late scores on the same forecasts')
note(f'Rolling Brier falls from {s.at["Base","Brier"]:.4f} to {s.at["V2","Brier"]:.4f}. Late log loss moves from {l.at["Base","log_loss"]:.4f} to {l.at["V2","log_loss"]:.4f}. Calendar months have different issuer and phrase mixes.')"""),
('Does the gain depend on one cluster?',
 'Pair V2 and Base on every phrase, then average within event. Draw 5,000 bootstrap samples of whole listing weeks. Repeat using issuer clusters instead. These are separate checks on common shocks and repeated firms.',
 """effects=pd.DataFrame({label+' · '+key:effect(x,'V2','Base',key) for label,x in [('Rolling',f),('Late',late)] for key in ['week','group']}).T
effects.index=effects.index.str.replace('group','issuer')
forest(effects,'V2 versus Base with two choices of cluster','Brier reduction × 1,000 · 95% intervals')
detail(effects,'Cluster counts, event counts and paired gains')
note('Nine listing weeks support the late result. These intervals quantify sample variation conditional on the chosen models. They omit specification searches, changing historical data and simultaneous dependence across firms and weeks.')"""),
('What happens on a new company–phrase pair?',
 'Separate exact pair history, issuer transcript coverage and topic coverage. Each comparison uses the same contracts on both sides. Rows may overlap.',
 """groups={'New pair':f.pair_n==0,'Repeat pair':f.pair_n>0,'Issuer transcripts':f.coverage>0,'No issuer transcript':f.coverage==0,'Mapped topic':f.topic_known>0,'Unmapped topic':f.topic_known==0,'Wikipedia mapped':f.edit_known>0}
cold=pd.DataFrame({k:effect(f[v],'V2','Base') for k,v in groups.items()}).T
forest(cold,'Who benefits from the model?','Rolling Brier reduction × 1,000')
detail(cold,'Subgroup support and weekly uncertainty')
note('Broad phrase prevalence can still help an issuer with no transcript. A new pair can also have related language history. Treat differences between groups as descriptive.')"""),
('Can the estimate compete with a later market quote?',
 'Keep the original deterministic MN sample of up to four strikes per event before exclusions. Require a valid two-sided quote at six hours after the rounded listing time. The forecast is fixed at listing, giving the market additional time to learn.',
 """names=['Market','Base','V2']
q=scores(t,names,'Market')
ql=scores(t[t.late],names,'Market')
compare_plot(pd.DataFrame({'Rolling':q.Brier,'Late':ql.Brier}),'Same contracts, different information clocks','Brier loss · lower is better',fmt='%.4f')
detail(q,'All quoted contracts and gains versus market')
detail(ql,'Late matched quote comparison')
note(f'Of {len(u)} opportunities, {t.event.nunique()} have usable books for {len(t)} phrases. The midpoint scores {q.at["Market","Brier"]:.4f} versus {q.at["V2","Brier"]:.4f} for V2. These scores do not include executable costs.')"""),
('Which model is more reliable on priced contracts?',
 'A trader tends to select cases of disagreement. Even a well-calibrated model overall can have large errors on that subset. Inspect the two distributions before looking at returns.',
 """reliability_plot(t,['V2','Market'],'Quoted contracts · probability and observed frequency')
detail(calibration(t),'V2 support and calibration')
detail(calibration(t,'Market'),'Midpoint support and calibration')
note('This comparison cannot isolate whether differences arise from price information, selection into quoting, or the time between listing and the observation.')"""),
('Does predicted advantage translate into profit?',
 'For YES use forecast minus ask. For NO use one minus forecast minus the NO ask implied by the YES bid. Add one adverse cent to execution price and charge the rounded taker fee. Require at least three cents remaining. Take the best qualifying opportunity at the first qualifying time, at most once per call.',
 """bt=compare(u,t,['Base','V2'])
bt_late=compare(u[u.late],t[t.late],['Base','V2'])
ledger=settle(t,'V2')
compare_plot(bt[['forecast','per_fill']].rename(columns={'forecast':'Expected','per_fill':'Realized'}),'Forecast optimism on selected trades','Net cents per simulated fill',fmt='%+.2f')
detail(bt,'Rolling trades, directions and weekly intervals per opportunity')
detail(bt_late,'Late opportunities only')
note(f'V2 selected {int(bt.at["V2","YES"])} YES and {int(bt.at["V2","NO"])} NO orders. The expected advantage averaged {ledger.ev.mean():.2f}¢ versus {ledger.net.mean():+.2f}¢ realized. A high modeled edge can flag a model error.')
detail(ledger[["event","ticker","time","side","p","ev","cost","fee","net"]].sort_values("time"),'Inspect the one-unit ledger')"""),
('Would a better fill rescue the strategy?',
 'Hold signal selection fixed for cost and delay tests. A delayed fill must respect the original limit including the adverse cent. The two side-only tests rerun selection separately.',
 """stress=scenarios2(u,t)
forest(stress,'Trading sensitivities across the rolling sample','Cents per opportunity with weekly intervals','per_event')
detail(stress,'Signals, fills and returns by execution assumption')
note(f'At the quoted ask, simulated profit totals ${stress.at["At ask","total"]:+.2f}. With the standard adverse cent it totals ${bt.at["V2","total"]:+.2f}. The late sample contributes ${bt_late.at["V2","total"]:+.2f}. No historical depth is verified.')"""),
('What should be carried forward?',
 'Freeze the independent language forecast as a challenger. Capture fresh issuer transcripts, speaker roles, publication times, listing terms and executable depth prospectively. Compare with a price-anchored model on those same future contracts.',
 """note('Keep V2 in research. Language improves the independent baseline. The incremental attention result is uncertain and the historical trading rule loses money. The model has no connection to trading or paper accounts.')
note('Integrity checks cover source fingerprints, archive time cutoffs, future-label changes, revision truncation, delayed books, order selection and repeatable fits. The archived inventory cannot certify the original wording of every listing or reconstruct later-deleted revisions.')""")]
BOOKS=[
(CORPUS,'Historical calls and language transfer',['Coverage','History','Topics','Persistence','Accuracy','Overlap']),
(MODEL,'Base Rate V2 without market prices',['Cutoffs','Language','Topics','Attention','Ablation','Calibration','Freeze']),
(VALID,'Forecast validation and order replay',['Months','Clusters','Cold starts','Market','Reliability','Orders','Stress','Decision'])]
if __name__=='__main__':
    for i,(chapters,subtitle,labels) in enumerate(BOOKS,1):
        if len(sys.argv)>1 and str(i) not in sys.argv:continue
        for k in ['earnings_v2.analysis','combined.figures','mentions.visuals']:sys.modules.pop(k,None)
        print('Running EB',i,flush=True)
        build('EB'+str(i),chapters,setup=SETUP,subtitle=subtitle,custom_topics=dict(enumerate(labels,1)))
