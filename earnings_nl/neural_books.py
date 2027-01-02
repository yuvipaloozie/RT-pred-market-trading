"""Render the time-eligible neural comparison first and retain the earlier NL analyses."""
from earnings_nl.books import A,B,C,SETUP,build
import sys

EXTRA="""
from earnings_nl.neural_replay import compare,RECIPES
import json
nn=pd.read_csv(P/'neural_test.csv',keep_default_na=False,na_values=[''])
ns=compare(nn)
n7=nn[nn.h==168]
nr=json.loads((P/'encoder.json').read_text())
no=pd.read_csv(P/'neural_orders.csv')
nt=pd.read_csv(P/'neural_trades.csv',index_col=0)
"""
SPEECH=[
('What does the released NoLBERT model read?',
'The December test uses the published NoLBERT-Calls-2023 encoder, ten full prediction heads and three text-only heads. Both local language models and V2 stay available for comparison. Sample selection and publication dates limit what we can infer.',
"""badges(('Earlier transcripts',nr['docs']),('Passages',f"{nr['passages']:,}"),('Full heads',nr['heads']),('Text-only heads',nr['text_heads']))
note('The <a href="https://github.com/Shivesh777/NoLBERT-Mentions/tree/87c1e2a2475abded49425f3ce97598a87da0be7a">November release</a> determines the first eligible test date. The encoder training vintage alone would allow predictions before the trained heads existed. The pre-release period supplies calibration examples only.')
note('These are retrospective December estimates. Earlier NL research already examined the same calendar period. No original WRDS text or post-release price coefficients are used.')"""),
('Which calls can supply evidence?',
'For each listing, use up to eight older calls for frequency statistics. The most recent two supply passages. Include only transcript releases preceding the listing month. Exclude analysts and the operator from neural passages. The historical count includes the operator. Role assignments are approximations.',
"""unique=nn.drop_duplicates('event')
support=unique.groupby('prior_calls').agg(calls=('event','size'),passages=('passages','sum'),median=('passages','median'))
compare_plot(support[['calls']].rename(index=lambda n:f'{n} previous calls'),'Prior speech available in the December test','Events',fmt='%.0f')
detail(support,'Speech support by number of calls')
note('The latest archive ends in May. June to December speech is missing. The 30-day cross-firm prevalence input therefore takes the public predictor’s missing default of zero. An observed zero and an unavailable rate carry the same encoding. This limits inference about rapidly changing topics.')"""),
('Does the local encoder match the release?',
'Split prepared remarks and answers into 180-word passages with at most 64 per call. The frozen 12-layer DeBERTa encoder maps passages and exact contract queries to unit vectors. Preserve the published half-precision storage round trip. Heads attend to typed passages and estimate negative-binomial count probabilities.',
"""reference=pd.Series(nr['cosine'],index=range(1,6),name='Cosine similarity')
detail(reference.to_frame(),'Five published reference embeddings')
note(f"Token IDs match on all five examples. Minimum cosine similarity is {reference.min():.7f}. The acceptance threshold is 0.9995. CPU inference used torch {nr['torch']} and transformers {nr['transformers']}.")
note(f"Encoder SHA-256 · {nr['encoder_sha256']}<br>Head and inference revision · {nr['revision']}")
note('This checks encoder identity. It does not validate transcript completeness, speakers, market eligibility or calibration. The next sections explain the original NL controls and their historical samples.')""")]

PRICES=[
('Can neural speech explain the difference from NoLBERT?',
'Compare every forecast on the same December contracts using a separately calibrated price at each horizon. The published gains come from a different population. Use the paired difference against the local refreshed model to estimate what changes here.',
"""v=ns.loc[168]
badges(('Seven-day calls',int(v.calls)),('Contracts',int(v.contracts)),('Neural gain × 1,000',f'{v.gain:+.2f}'),('V2 gain × 1,000',f'{v.v2_gain:+.2f}'))
note(f'The neural change relative to price is {v.gain/1000:+.5f} with a 95% call bootstrap interval from {v.low/1000:+.5f} to {v.high/1000:+.5f}. Giving each contract equal weight produces {v.pooled/1000:+.5f}.')
note('Price recalibrates the reference. Neural adds the full released model. Fresh adds the prior local logistic and count scores. Blend adds V2. Joint adds both V2 and the full neural forecast. NoPassages keeps the query and word history but removes both transcripts. TextOnly uses three heads trained without the history inputs.')"""),
('What was available when the decision was made?',
'Freeze calibration on December 1 UTC. Use earlier same-horizon quotes and fully settled calls only. Reconstruct the training features with their own earlier information sets. Never score a November prediction as a held-out neural forecast. Each price combiner uses a fixed logistic regression on clipped log odds.',
"""audit=nn.groupby('h').agg(training_calls=('train_events','min'),last_training_label=('train_end','max'),first_decision=('time','min'),test_calls=('event','nunique'),contracts=('ticker','size'),current_slots=('current','sum'))
detail(audit.sort_index(ascending=False),'Cutoffs and eligible sample at each horizon')
note('Source timestamps precede every decision. A completed hourly bar must end strictly before the checkpoint. An older candle may be used for probability evaluation, never for entry. Wide quotes require a prior trade. Retrospective schedules, surviving listings and the historical book reconstruction remain limitations.')
detail(pd.read_csv(P/'neural_coefficients.csv').query('h == 168'),'Frozen seven-day logistic coefficients')"""),
('Does reading prior speech help?',
'Hold out complete calls. Compute the loss difference within every contract and average within each call. Positive numbers favor the first model. Resample whole calls 5,000 times. Few calls and repeated listing weeks make these intervals exploratory.',
"""pairs=[('Neural vs Price','Neural','Price'),('Neural vs Fresh','Neural','Fresh'),('Neural vs Blend','Neural','Blend'),('With vs without passages','Neural','NoPassages'),('Joint vs Blend','Joint','Blend'),('Augmented vs Fresh','Augmented','Fresh')]
contrasts_nn=pd.DataFrame({label:gain(n7,a,b,'event') for label,a,b in pairs}).T
forest(contrasts_nn,'Seven-day paired evidence','Brier improvement × 1,000 · 95% call bootstrap')
detail(contrasts_nn,'Paired contrasts and pooled term weighting')
detail(scoring(n7,['Market','V2','Full',*RECIPES]),'Brier, log loss and bias · gains in this table use raw Market')
note('Removing both passages is an input ablation. It can put the head outside its usual training distribution. The comparison to Fresh also changes the model and its training data. Neither isolates a causal share of another study’s performance.')"""),
('Does the pattern persist closer to the call?',
'All ten checkpoints reuse some contracts. Read each row separately. Compare the published seven gains with contract-weighted local results. The paper and local forecasts use different samples, label training and archive coverage.',
"""compare_plot(ns[['gain','v2_gain','vs_fresh']].rename(columns={'gain':'Neural vs price','v2_gain':'V2 vs price','vs_fresh':'Neural vs Fresh'}),'Same-clock improvements across December decisions','Brier improvement × 1,000 · hours remaining',fmt='%+.2f',height=8)
detail(ns[['calls','contracts','train','covered','latest_slot','Price','Fresh','Neural','Blend','Joint','gain','low','high']],'Equal-call probabilities and neural gain intervals')
ref=ns.dropna(subset=['paper'])[['paper','pooled','pooled_fresh','pooled_v2']].copy()
ref.columns=['Published','Neural','Fresh','V2 blend']
compare_plot(ref,'What changes with equal contract weights?','Brier improvement over calibrated price × 1,000',fmt='%+.2f',height=7)
detail(ref,'Contract weighting · seven reported checkpoints')
inc=ns.loc[168]
note(f"At seven days, the local change from Fresh to Neural is {inc.pooled_increment/1000:+.5f} Brier points per contract, with a 95% call bootstrap interval from {inc.increment_low/1000:+.5f} to {inc.increment_high/1000:+.5f}. The difference between the published gain and our local neural gain is {(inc.paper-inc.pooled)/1000:+.5f}.")
detail(ns[['pooled','pooled_low','pooled_high','pooled_increment','increment_low','increment_high']],'Contract-weighted gains against price and against Fresh · whole-call bootstrap × 1,000')
note('The published <a href="https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex#L171-L184">corrected benchmark</a> ends in November. Our head-release gate puts the scored sample in December. A difference in gains is descriptive. Neither test can prove that the other would generalize.')"""),
('What differs between the two neural heads?',
'This is an exploratory comparison after inspecting the results. The text-only prediction head reads the term and passages without the structured word-history features. Its local calibration still includes the market price. The full head includes the history, with a missing 30-day feature set to zero. Both use the same neural encoder.',
"""head_rows=pd.DataFrame({h:{k:gain(g,k,'Price','event')['gain'] for k in ['TextOnly','Neural','NoPassages']} for h,g in nn.groupby('h')}).T.sort_index(ascending=False)
compare_plot(head_rows,'Increment over calibrated price by head','Brier gain × 1,000 · hours remaining',fmt='%+.2f',height=8)
text_gain=gain(n7,'TextOnly','Price','event')
note(f"TextOnly has a positive point estimate at {int((head_rows.TextOnly>0).sum())} of ten overlapping checkpoints. Its seven-day gain is {text_gain['gain']/1000:+.5f} with an unadjusted 95% interval of {text_gain['low']/1000:+.5f} to {text_gain['high']/1000:+.5f}. This model was one of several comparisons. The horizons do not provide ten independent confirmations.")
detail(pd.DataFrame({k:gain(nn,k,'Price','event') for k in ['TextOnly','Neural','Blend']}).T,'Exploratory mean over all available terms and checkpoints within each call · contracts column counts repeated rows')
detail(pd.read_csv(P/'neural_coefficients.csv').query("model == 'TextOnly'")[['h','Market','Text','intercept']],'Text-only combiner weights on log odds')
age=pd.DataFrame({label:gain(g,'Neural','Price','event') for label,g in [('All',n7),('Latest hourly slot',n7[n7.current]),('Older candle',n7[~n7.current])]}).T
forest(age,'Seven-day sensitivity to quote age','Neural gain × 1,000 · 95% call intervals')
detail(age,'Issuer and contract counts by age')
note('Only the latest hourly slot may trigger an order. A positive subset does not show that its ask was cheap enough to buy. Different phrases and firms survive each screen. No new trading rule was chosen from these diagnostics.')"""),
('Could one issuer change the result?',
'Remove one call at a time from the paired seven-day comparison. Also measure the latest hourly slot and the subset with both previous calls. The narrow subsets are diagnostics and did not determine the model.',
"""leave=pd.DataFrame({g.group.iloc[0]:gain(n7[n7.event!=e],'Neural','Price','event') for e,g in n7.groupby('event')}).T
compare_plot(leave[['gain']].sort_values('gain'),'Seven-day gain with each issuer omitted','Brier improvement × 1,000 · label identifies omitted issuer',fmt='%+.2f',height=6)
detail(leave,'Leave-one-event-out results')
by_call=n7.assign(neural_loss=(n7.Neural-n7.y)**2,control_loss=(n7.Price-n7.y)**2,improvement=1000*((n7.Price-n7.y)**2-(n7.Neural-n7.y)**2)).groupby('group').agg(terms=('ticker','size'),history=('prior_calls','max'),predicted=('Neural','mean'),observed=('y','mean'),price_loss=('control_loss','mean'),model_loss=('neural_loss','mean'),gain=('improvement','mean'))
detail(by_call.sort_values('gain'),'All seven-day calls · support, YES rates and paired gain × 1,000')
note(f'Neural beats calibrated price on {int((by_call.gain>0).sum())} of {len(by_call)} issuers. The leave-one-out estimate ranges from {leave.gain.min():+.2f} to {leave.gain.max():+.2f} per thousand.')
detail(pd.DataFrame({k:gain(g,'Neural','Price','event') for k,g in [('All',n7),('Most recent slot',n7[n7.current]),('Two prior calls',n7[n7.prior_calls==2]),('Spread ≤25¢',n7[n7.spread<=25])] if len(g)}).T,'Sensitivity to contemporaneous coverage')
note('The remaining sections preserve the earlier non-neural study on the larger sample. Its opening-clock fallback is excluded from every neural comparison above.')""")]

TRADES=[
('Does the neural model earn its forecast advantage?',
'Only include events whose seven-day checkpoint falls on or after December 1 UTC. Scan five checkpoints from seven days to one day. Require a two-sided quote in the latest eligible hourly slot. Hold one unit per contract through settlement.',
"""r=nt.loc['Neural']
badges(('Neural orders',int(r.orders)),('Calls traded',int(r.calls) if r.orders else 0),('Net per buy',f'{r.realized:+.2f}¢' if r.orders else 'No orders'),('V2 orders',int(nt.loc['Blend','orders'])))
note('A five-cent modeled net advantage is required after the rounded taker fee. Use the first signal only. Estimated fills assume available size at the displayed side. This is an offline replay.')"""),
('Which signals survive the spread and fees?',
'Compare model-specific purchases under identical execution rules. Each model selects its own contracts. An extra adverse cent and the next hourly book provide two stress scenarios. Missing delayed fills contribute zero to the delay scenario.',
"""kept=nt[nt.orders>0]
if len(kept):compare_plot(kept[['expected','realized','slip']],'December signals · estimated and realized margins','Cents per purchase',fmt='%+.2f',height=6)
detail(nt,'Trade counts, sides, first-signal returns and call intervals')
detail(no[no.model=='Neural'][['ticker','time','h','side','cost','fee','edge','net']],'Neural purchase ledger')
note('The whole-call bootstrap omits intervals with fewer than five active calls. The published +4.9¢ per purchase is a different simulation. No automatic orders or portfolio changes follow from this exercise. The remaining sections document the earlier non-neural replay.')""")]

def run():
    groups=[(A,SPEECH,'Neural inputs and chronological coverage','Inputs|Identity|Archive|Roles|Sample|Counts|Transfer|Refresh|Schedules'),
            (B,PRICES,'Released encoder and market calibration','Cutoff|Ablation|Horizons|Heads|Influence|Earlier NL|Comparison|Training|Calibration|Opening|Cutoffs|Scores|Spreads|States|Reliability'),
            (C,TRADES,'Release-gated execution replay','Neural orders|Earlier NL|Pre-call|Opening|Direction|Clustering|Delay|Decision')]
    for i,(original,extra,title,labels) in enumerate(groups,1):
        if len(sys.argv)>1 and str(i) not in sys.argv:continue
        for key in ['earnings_nl.analysis','combined.figures','mentions.visuals','earnings_nl.neural_replay']:sys.modules.pop(key,None)
        sections=extra+original
        assert len(labels.split('|'))==len(sections)-1
        build('NL'+str(i),sections,setup=SETUP+EXTRA,subtitle=title,custom_topics=dict(enumerate(labels.split('|'),1)))
if __name__=='__main__':run()
