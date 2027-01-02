# Can we forecast what management will say?

Earnings mentions • Evidence review • 31 December 2026

**The best-supported hypothesis is that earlier company speech adds information to an early market price.** Recent issuer language, prior exact use and a rule-specific speaker target deserve the first research budget. Public attention is a secondary hypothesis. There is insufficient evidence for an unconditional NO strategy or for substituting a general-purpose language model for the market.

This review separates four studies that observe actual earnings-mention contracts from mechanism studies, model evaluations and data sources. Numbers below are published estimates or frozen project results. No new backtest, trade or model selection was performed.

## 01  What counts as a prediction?

Three questions require three different labels. A company discussing semiconductor demand may never say “GPU”. An analyst can say “GPU” without any company representative saying it. A well-calibrated prediction can still lose money at the ask.

- **Language.** Will the exact expression occur in the full call? Train on broad, independently selected phrases, including companies without listings.
- **Settlement.** Will an eligible speaker meet the exact rule for this contract? Use venue outcomes for evaluation. Archive accepted alternatives, inflections, speaker rules, thresholds, event boundaries and exceptions. See the [venue example](https://kalshi.com/markets/kxearningsmentionaxp).
- **Trading.** Is either side available at a price that leaves a positive margin after execution costs? Score separately at the decision time. A quoted midpoint is a forecast benchmark.

A synthetic phrase task estimates a language distribution under the chosen sampling scheme. A venue deliberately lists salient and uncertain phrases. [Foley et al.](https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026) report about 33% positives on synthetic test pairs versus 51% on real test contracts. That difference makes calibration on the target population essential. It also makes our archive score of 0.0898 an inappropriate benchmark for the 0.1991 settlement score.

## 02  The closest experiment and its correction

**Foley, Hartadi, Prakash, Suwanphibun and Vatsal.** Use the [December 15 correction](https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026) over the [November 30 preprint](https://arxiv.org/abs/2611.41813). The authors fixed cross-company usage measured too late and same-day sessions that could masquerade as prior calls. They also removed 16 training contracts still unresolved at the first test decision and rounded fees. The headline changed from 5.4¢ on 1,154 simulated purchases to 4.9¢ on 1,041.

The authors trained on reconstructed examples from earlier calls, validated on 2024 synthetic data, and tested real calls from April through November 2026. Of 4,645 contracts on 330 calls, 4,581 had a price an hour before the call. The 70,231 synthetic test pairs are a separate population. The authors’ [revised figures](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex) distinguish these samples.

| Forecast on the 4,581 priced contracts | Brier loss ↓ | What the comparison tests |
|---|---:|---|
| Prior-call text encoder alone | 0.2870 | Text without the structured history |
| Logistic word history | 0.1935 | A strong, inexpensive baseline |
| History plus prior-call text | 0.1890 | A 0.0045 improvement over history |
| One-hour market price | 0.1626 | Later public information and trading |

The nine history inputs cover previous occurrence and count, four- and eight-call rates, any hit in eight, prior analyst use, recent cross-company prevalence, threshold type and available history. The additional encoder reads two previous calls, separating prepared statements from answers. A negative-binomial count model gives consistent probabilities for one or more, two or more and higher thresholds. For a binary-only sample, confirm that count supervision improves the same binary test before adopting it.

### When does language add value to the price?

At seven days the recalibrated price scores 0.1756 and the combined model 0.1717. Below, positive numbers mean adding language and history lowered Brier loss. The authors resampled whole calls. This is a comparison within each horizon. The sample changes as more contracts acquire prices.

| Hours before call | Brier improvement × 1,000 | Bootstrap interval × 1,000 |
|---:|---:|---:|
| 168 | 3.9 | 1.8 to 6.2 |
| 96 | 2.2 | 0.5 to 4.1 |
| 72 | 1.8 | 0.3 to 3.3 |
| 48 | 1.4 | -0.1 to 2.9 |
| 24 | 1.2 | 0.0 to 2.5 |
| 12 | 0.5 | -0.2 to 1.1 |
| 1 | -0.3 | -1.1 to 0.5 |

Source • [Corrected numerical appendix](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex#L134-L185) and [data conventions](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/sections/data.tex). Coverage rose from 69% to 99%. Where a spread was too wide, the scoring series could use a previous trade. The [trading code](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/kit/price_plus.py#L209-L219) requires both sides of the book.

**Topic matters.** The authors’ exploratory seven-day improvements were largest for places (+0.0129) and technology (+0.0080). Point estimates for own-company terms (−0.0022) and other companies (−0.0011) went the other way, with intervals covering zero. That pattern suggests testing persistence for geography and infrastructure, and fresh issuer-specific evidence for products or competitors. Treat these as hypotheses given multiple subgroup comparisons. See the [category estimates](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex#L404-L441).

### What the 4.9¢ simulation actually buys

One unit per contract on the first qualifying signal at 168, 96, 72, 48 or 24 hours before the call, with a 5¢ modeled advantage after fees. Several phrases can trade on the same call. The rule and threshold came from earlier data. This statistic is measured per purchase.

| Corrected comparison | Trades | Cents per purchase | Interpretation |
|---|---:|---:|---|
| Text and price, first signal | 1,041 | +4.9 | Call-clustered standard error 1.5¢ |
| Price alone, first signal | 1,247 | −0.1 | Different selected trades |
| Market features alone | 1,730 | −1.7 | Tests richer price information |
| Buys of NO | 964 | +4.1 | About 93% of model buys |
| Buys of YES | 77 | +14.9 | Small selected subgroup |
| Quote at most an hour old | 858 | +4.7 | Freshness sensitivity |
| At least 100 contracts traded in prior day | 658 | +3.4 | Standard error 1.8¢ |
| Separate trained rule selling at T−1h | 244 | −0.8 | Different rule with a second spread and fee |

Source • [Trading families](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/tables/tab_trading_families.tex) and [trade slices](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/tables/tab_trading_slices.tex). Rows overlap. The authors also report +4.2¢ after dropping the rolling cross-firm usage feature. This sensitivity argues against attributing the entire result to that single input.

**What remains unverified.** The [dataset builder](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/build/build_dataset.py#L132-L176) forms historical pairs using firm menus observed over the collection period, exposing earlier task selection to later listings. This can change what the model practices even without leaking settlement labels. Call start times also do not guarantee that vendor text or an exact schedule was public by a decision. A recorded best quote cannot establish a fill after delay. Treat the positive result as a replication target. Original Capital IQ inputs require access, and the test period overlaps our work.

## 03  Three more perspectives on the problem

### Prior transcripts versus news

[Kim et al., v2, Tables 1–3](https://arxiv.org/html/2602.21229v2) tested 856 contracts across 70 calls and 50 firms in April–December 2025. At the stated one-week horizon, Brier was 0.2635 with no context, 0.2372 with news, 0.2038 with a prior transcript and 0.1991 with both. A structured market-conditioned prompt scored 0.1470. A 70% price and 30% conditioned-model mixture scored 0.1392 versus price alone at 0.1402. The model in the blend already sees price.

That small gain accompanied slightly worse expected calibration error, 0.0666 versus 0.0651. There is no demonstrated trading return from this comparison. The paper describes a held-out weight search, but precise fold chronology is unclear. Its methods refer to call time while its example table references resolution date. Reconstruct both before comparing. Retrospective news retrieval and the [November 2025 release of GPT-5.1](https://openai.com/index/gpt-5-1-for-developers/) also preclude interpreting the full sample as contemporaneous deployment. This alone does not establish model memorization.

### What actually triggers YES?

[Mayew and Zhu, Tables 1–4](https://comments.cftc.gov/Handlers/PdfHandler.ashx?id=35911#page=40) examine 1,437 traded contracts on 105 calls at 72 companies. The paper excludes 62 untraded contracts. Regression tables use 1,425 observations. A disclosure specification scores 0.149 Brier and 0.864 AUC. The richer specification with peer information and fixed effects reaches 0.132 and 0.891. The last-price specification reaches 0.134 and 0.893, and the joint specification 0.114 and 0.917. Those are fitted associations. They do not show that a trader would have scored 0.114 at listing.

On 100 of 105 calls the last pre-call trade followed the earnings release. For these calls the price already had access to the release. A fair test separates decisions before and after public release, with the identical information boundary for price and text.

**Reconstructing the event tree.** The opening accounts for 672 / 1,437 = 46.8%. Of 765 remaining contracts, 142 first hit during Q&A, or 18.6% conditional on an opening miss. Their contribution across all contracts is 9.9 percentage points. Together 814 / 1,437 = 56.6% qualify, using unrounded counts. These are descriptive sample shares.

Of 814 YES outcomes, 672 first qualified during the presentation and 142 during Q&A. In 125 of those 142 there was no preceding exact analyst mention. That does not rule out a related question triggering the answer. The authors’ last-price specification ranked presentation-first outcomes far better than Q&A-first outcomes. A Q&A-first outcome can only occur after a presentation miss. See the [first-hit breakdown](https://comments.cftc.gov/Handlers/PdfHandler.ashx?id=35911#page=22).

### Selection and the optimism-tax claim

[Glaze, López-Vilaró and Stephan](https://ww6.aievolution.com/aaaAM/Abstracts/viewAbs?abs=2232&style=1) study 296 Kalshi and Polymarket calls between February 2025 and mid-June 2026. The [July manuscript](https://files.aievolution.com/prd/acc2601/abstracts/abs_2232/GLS_070126.pdf#page=3) reports average implied YES near 61% against 56% spoken. Larger, more closely followed or uncertain firms are more likely to have markets. The paper’s main question concerns equity-market reactions to unexpected words.

A five-point average gap does not establish five cents of executable NO profit. Keep track of the side of the book, price band, timing and fees. [Bürgi, Deng and Whelan](https://www.karlwhelan.com/Papers/Kalshi.pdf) show why maker and taker results differ across Kalshi. A preference for longshots is a claim about price levels. A preference for YES is a claim about direction. Compare both at similar prices and liquidity.


## 04  Which parts of transcript research transfer?

### Speaker identity comes before model size

The [corrected study](https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026) reports 99.6% agreement with settlement when using company and operator speech versus 97.5% when including everyone. This measures reconstruction after the call. Those figures say nothing about forward accuracy. For every series, check whether an operator, guest or recorded introduction qualifies. On calls without listings keep separate labels for each role so future rules can be applied consistently.

[Accounting evidence on presentation and discussion](https://repub.eur.nl/pub/25721/) finds that both contribute beyond the written release. [Gow, Larcker and Zakolyukina](https://www.gsb.stanford.edu/faculty-research/publications/non-answers-during-conference-calls) identify explicit non-answers to about 11% of questions, and [Dai et al.](https://link.springer.com/article/10.1007/s11142-026-09952-5) document topic changes in responses. This weakens the assumption that predicting the question solves the answer. Use previous questions, past management answers and the rate at which prior questions elicit exact repetition as separate features. Shrink small samples toward industry rates.

A [financial dialogue encoder](https://arxiv.org/html/2611.19849v1) can match a recorded question to a recorded answer. A [question generator](https://arxiv.org/html/2409.18677v1) can condition on prepared remarks. Both are useful for analyzing historical exchanges. Neither experiment establishes that an answer will contain a particular phrase before the call starts. A live model reading opening remarks needs a separate forecast time and a separate book snapshot.

### A topic can be popular while the listed phrase is rare

[Peer disclosure research](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4237617) links shared analyst coverage to similarity with earlier-reporting peers. [Firm-specific political exposure](https://academic.oup.com/qje/article-abstract/134/4/2135/5531768) shows why one common shock can matter differently by issuer. [Manager style research](https://link.springer.com/article/10.1007/s11142-014-9309-4) suggests testing whether a speaker change weakens persistence. These studies concern related language behavior. None estimates the incremental Brier gain for a listed term.

Consider a company that says “accelerator” while peers say “GPU”. A rise in peer mentions could raise the probability that management discusses the topic while leaving its vocabulary unchanged. Track topic and exact word separately. Estimate how often management chooses the listed expression when it discusses the topic, with partial pooling across similar firms. Freeze synonym lists before evaluation. Synonyms can explain a prediction without counting for settlement.

| Proposed evidence | Measurement at the decision | Main way it could mislead |
|---|---|---|
| Issuer habit | Last eligible count, four and eight call rates, comparable quarter, speaker continuity | Sparse histories and executive changes |
| Peer shock | Industry share using term in past 30 days minus trailing norm, excluding focal issuer | Reporting order and shifting denominator |
| Issuer relevance | Peer shock × historical issuer topic share | Post hoc peer memberships or topic definitions |
| Written disclosure | Exact and related terms in the latest public release, with a release indicator | Release occurs after the order or is amended |
| News surprise | Unique issuer–topic stories in seven days vs prior 28 days, normalized for coverage | Syndication, edits and selective retrieval |
| Attention | Page readership, edits, venue listings as separate inputs | Editorial activity, market selection and investor attention differ |

The windows above are proposed defaults. [Moat et al.](https://www.nature.com/articles/srep01801) distinguished Wikipedia views and edits in a different financial setting. Our edit measure is especially indirect. Kim’s 0.0047 gain from adding news to a transcript is worth testing against a stronger baseline. It does not show that social media or YouTube improves a price-conditioned forecast. I found no direct demonstration in the reviewed studies that either source earns its collection cost here. Start with issuer-linked disclosures and peer speech.

### Audit the transcript itself

Use [Earnings25](https://zenodo.org/records/18762168) for a role and transcription audit. Its 498 hours of full calls are useful for checking negatives. The 46 hours of excerpts cannot establish full-call absence. [Earnings-21](https://www.isca-archive.org/interspeech_2021/delrio21_interspeech.pdf) highlights named-entity recognition errors. Sample likely negatives as well as positives, oversample ambiguous brands, unusual names and threshold contracts, and report weighted errors by speaker and phrase type against the audio. Double-review disagreements with the archived rule. Mark incomplete calls unknown. Check license and release version before training.

## 05  Why our V2 outcome can coexist with the published gain

The [frozen project report](../earnings_v2/README.md) describes two tasks. Broad pretraining uses 33,030 calls from 682 symbols, sampling 24 of 322 expressions per call including unlisted companies. It counts analyst questions. The listed model combines regularized logistic regression and shallow boosted trees, without prices. The [archive](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c) ends May 15, 2025 and this snapshot was published December 17, 2025. Even with valid timestamps it misses recent quarters of management speech.

| Existing comparison | Result | Interpretation |
|---|---|---|
| Late settlement test, 113 calls and 1,455 contracts | Base 0.2049 → V2 0.1991 | Gain 0.00580, week bootstrap 95% interval 0.00280 to 0.01765, only nine weeks |
| 397 rolling calls | Gain 0.01255 on 251 covered, −0.00034 on 146 others | Coverage groups differ, so this cannot identify a causal effect |
| Attention addition | +0.00014 late, −0.00013 rolling | No stable lift for these proxies |
| 829 priced contracts | V2 0.2116 vs midpoint 0.1972 | Price had a later information cutoff |
| 152 simulated purchases | −$4.70 total, about −3.09¢ each | One order per call, 3¢ hurdle and 1¢ adverse move |

**The comparison we are missing is price plus language versus recalibrated price alone at the same instant.** Our listing forecast compared with a midpoint six hours after opening asks whether language can replace a later price. The published seven-day comparison asks how much the current price misses. Opening plus six hours can be at many different distances to the call. Multiple purchases per event also give a different weighting from choosing one phrase. Neither result invalidates the other.

The original cheap-NO observation remains exploratory. Replay the selection funnel on a frozen inventory, showing counts and settlement rates for all listings, those with recovered history, those with two-sided quotes at the decision and the final orders. Keep missing quotes unknown. Separate a NO ask near 25¢ from a YES price near 25¢. A 25¢ NO purchase breaks even at a 25% NO frequency before costs. The selected NO buys in the published model span different prices and do not answer that question.

## 06  A prospective test that could change the decision

**Primary question.** At seven days before the publicly scheduled call, does eligible-speaker history improve a recalibrated price forecast? Report all listings and the smaller universe already listed and priced then. Also track opening plus six hours, 72 hours and one hour before the scheduled call as secondary comparisons. Preserve a common-contract panel across horizons alongside the changing population.

### Lock the information boundary

- Archive the schedule as known then, all listed terms including inactive ones, rule revisions and both book sides with sizes. Log changes and cancellations. Never use the eventual start time to reconstruct which orders would have been sent.
- For every source store event time, publication, first observation, version and content hash. Require availability strictly before the decision, allowing ingestion time. Treat uncertain timestamps conservatively. A quarter end or an event date is insufficient.
- Check [EDGAR dissemination](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) and the original issuer release separately, retaining the exact exhibit, often 99.1, and subsequent amendments as distinct versions. If a release is unavailable at the decision, record that state. Never fill it later.
- Deduplicate preliminary, recorded and live sessions. Exclude the target event and same-day ambiguous sessions. Freeze phrase lists, peers, features, model versions and calibration using prior data. Include only resolved labels available by training time.
- Retain firms without markets for language training and include genuine zero examples. Estimate settlement on listed contracts. Track cold starts, missing transcripts and missing books without relabeling them as misses.
- [Look-ahead diagnostics](https://arxiv.org/html/2512.23847v2) can detect some model recall. Prefer time-eligible checkpoints with documented vintages. When training dates are opaque, use [prospective evaluation](https://openreview.net/pdf?id=lfPkGWXLLf) and log every prediction, abstention and failed retrieval before outcomes.

### Compare models in a fixed order

1. **Price controls.** Raw midpoint, then a recalibrated price with time, spread, price band and liquidity. Fit on past calls only. Include a market-only control with the same model capacity.
2. **Structured language.** Compare a market-free history model and its incremental value over the calibrated control. Add fresh role-specific history before embeddings. Use a pooled fallback for sparse firms. Keep recency and missingness visible.
3. **Speech stages.** Estimate opening hit probability p and conditional Q&A probability q among opening misses. Combine as p + (1 − p) × q for single-hit contracts. Both forecasts must use pre-call inputs. For multiple hits forecast counts by segment and condition on remaining occurrences. Compare against a direct single-stage forecast.
4. **Topic and news.** Add peer prevalence, issuer exposure, release text and news in separate steps on identical rows. For each source compare availability alone to availability plus content. Test a compact encoder last against the same history baseline.
5. **Execution.** Estimate YES margin as p(YES) minus YES ask and costs and NO margin as 1 minus p(YES) minus NO ask and costs. Keep the original one-per-call rule and a paper-style multiple-order simulation separate. Apply contemporaneous fee rounding, delay, available size and stale-quote exclusions. Report skipped orders and exposure by call.

### Judge success before inspecting outcomes

Use expanding chronological training and past-only validation, grouping every contract and horizon for a call together. Lock the primary contrast for at least two future reporting seasons. Preserve all forecasts. Do not choose a new horizon or threshold after seeing the first season. The published 2026 sample overlaps our development history.

Primary score is the mean within-call difference in squared probability error, price control minus augmented model, averaged equally across calls. Also publish contract-weighted results, log loss, calibration intercept and slope, reliability by price band with counts and uncertainty, and coverage. Bootstrap paired calls and check week blocks and repeated issuers separately. Flag few clusters and report how much any one issuer or week contributes.

Advance the probability model only if the primary gain is positive in both seasons with a pooled 95% interval above zero and no material calibration deterioration. Keep an inconclusive result open if precision is poor. Trading requires a separate prospective result after costs with uncertainty clustered by event, resilience to delay and a further cent of adverse execution, and returns on total capital at risk. A predictive gain alone is insufficient.

## Scope and evidence quality

Three parallel reviews covered direct market studies, corporate language and transcript mechanisms, and forecasting methods. I reconciled the most material claims with primary tables, corrections and public code. Searches covered earnings mention markets, disclosure timing, speech segments, analyst interactions, financial NLP, forecast contamination, calibration, attention and audio quality across arXiv, publisher pages, conference papers, public submissions, repositories and data archives. Coverage is targeted through the date above. This is a research review, not a registered systematic search or an independent replication.

The four direct studies are working papers, preprints or conference materials with potential overlap in firms and dates. Their Brier scores have different denominators, decision clocks and fitting procedures. Pooling them would imply more independent evidence than we have. The source register distinguishes direct evidence from mechanisms, methods and data. No changes were made to RT, MN or EB.

## Source register

### 1  [Foley et al. · NoLBERT Calls It](https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026)

Direct • Dec 15, 2026 · corrected working paper and code

Real held-out Kalshi outcomes and separate synthetic tasks. Corrected model adds information early. No independent real-data replication here. Read the revised tables before using results.

### 2  [Kim et al. · Forecasting Future Language](https://arxiv.org/html/2602.21229v2)

Direct • Feb 27, 2026 · preprint v2

856 contracts on 70 calls. Previous transcript improves on news alone. A market-conditioned mixture slightly lowers squared error. The exact split and calendar convention need clarification. No demonstration of executable profit.

### 3  [Mayew & Zhu · Initial Evidence on Earnings Conference Call Mention Contracts](https://comments.cftc.gov/Handlers/PdfHandler.ashx?id=35911#page=40)

Direct • Apr 30, 2026 · working paper, Tables 1–4

Disclosures and final pre-call prices both contain information. Segment labels reveal where the first qualifying mention occurs. Fitted associations. Price generally follows the release. No demonstrated forward test at listing.

### 4  [Glaze, López-Vilaró & Stephan · Market Expectations of Narrative Disclosure](https://ww6.aievolution.com/aaaAM/Abstracts/viewAbs?abs=2232&style=1)

Direct • Jul 1, 2026 · conference manuscript

296 calls. Studies words that surprise the equity market. Attention and firm characteristics predict listing coverage. Pooled average gaps cannot establish expected trading profit. Overlapping calls with other papers are likely.

### 5  [Matsumoto, Pronk & Roelofsen · What Makes Conference Calls Useful?](https://repub.eur.nl/pub/25721/)

Mechanism • 2011 · The Accounting Review

Over 10,000 transcripts. Presentations and discussion both add information beyond releases. Stock information content and the count of exact first mentions are different targets.

### 6  [Gow, Larcker & Zakolyukina · Non-Answers During Conference Calls](https://www.gsb.stanford.edu/faculty-research/publications/non-answers-during-conference-calls)

Mechanism • 2021 · Journal of Accounting Research

About 11% of questions in the study drew an explicit non-answer. A prompt does not guarantee the manager will repeat a particular term.

### 7  [Dai et al. · Controlling the Narrative](https://link.springer.com/article/10.1007/s11142-026-09952-5)

Mechanism • 2026 · Review of Accounting Studies

Managers sometimes shift away from an analyst’s topic. The specificity of the question matters. Estimate shifts with past exchanges only. Refit latent topics within each vintage.

### 8  [Allee, López-Vilaró & Rawson · Disclosure Uniqueness and Analyst Participation](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4237617)

Mechanism • Author manuscript

Prepared language resembles earlier-reporting peers more when analyst coverage overlaps. Peer order and analyst overlap must be known at forecast time.

### 9  [Hassan et al. · Firm-Level Political Risk](https://academic.oup.com/qje/article-abstract/134/4/2135/5531768)

Mechanism • 2019 · Quarterly Journal of Economics

Call language can identify firm-specific exposure even to a common political issue. Supports testing exposure interactions. Does not estimate exact-word probabilities.

### 10  [Davis et al. · Managers’ Style and Conference Call Tone](https://link.springer.com/article/10.1007/s11142-014-9309-4)

Mechanism • 2015 · Review of Accounting Studies

Managers differ systematically in tone. Test speaker continuity and leadership changes. Tone persistence need not imply word persistence.

### 11  [Moat et al. · Quantifying Wikipedia Usage Patterns](https://www.nature.com/articles/srep01801)

Mechanism • 2013 · Scientific Reports

Their financial study distinguished article readership from editing. Edits did not show the same evidence as views. A different market and period. Edit counts are a weak stand-in for public interest.

### 12  [Foley et al. · NoLBERT-Calls](https://arxiv.org/html/2611.19849v1)

Methods • Nov 2026 · encoder preprint

Financial dialogue adaptation helps link a question to its answer among already recorded candidate answers. Retrieval success cannot be interpreted as future word-prediction accuracy. Same research team as the direct study.

### 13  [Juan et al. · Co-Trained Retriever-Generator Framework](https://arxiv.org/html/2409.18677v1)

Methods • 2024 · research paper

Generates analyst questions conditional on prepared remarks on the current call. Useful for a later forecast once public. A pre-call model cannot read the eventual speech.

### 14  [Gao, Jiang & Yan · Detecting Lookahead Bias in LLM Forecasts](https://arxiv.org/html/2512.23847v2)

Methods • 2026 · preprint v2

Tests whether the model can recall future information attached to a specific firm and date. A diagnostic for contamination, not proof of clean weights. Record model release and data cutoffs.

### 15  [Karger et al. · ForecastBench](https://openreview.net/pdf?id=lfPkGWXLLf)

Methods • 2025 · ICLR

Prospective forecast collection before outcomes offers a stronger evaluation design. Retain immutable prediction files, including abstentions and retrieval failures.

### 16  [Bürgi, Deng & Whelan · Makers and Takers](https://www.karlwhelan.com/Papers/Kalshi.pdf)

Methods • Jan 2026 · working paper

Kalshi maker and taker economics differ. Longshot bias varies with price and execution role. A favorite effect can favor expensive YES or NO. This is venue-wide evidence.

### 17  [Jiang et al. · Earnings25](https://zenodo.org/records/18762168)

Data • 2026 · speech benchmark and archived data

498 hours of complete Q4 2025 calls plus 46 hours of excerpts, with operator, executive and analyst roles. Use full calls to label absence. Check the version release, audio terms and transcript permissions before use.

### 18  [Del Rio et al. · Earnings-21](https://www.isca-archive.org/interspeech_2021/delrio21_interspeech.pdf)

Data • 2021 · Interspeech

A speech-recognition benchmark on 44 earnings calls identifies errors on named entities. Measure term-specific precision and recall. Overall word error rate can hide economically important misses.

### 19  [SEC · EDGAR application programming interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

Data • Primary documentation

Public filing history updates with dissemination. Archive each release exhibit, amendment and timestamp. A fiscal period or filing date alone does not establish availability at a given hour.

### 20  [Kalshi · American Express earnings example](https://kalshi.com/markets/kxearningsmentionaxp)

Data • Illustrative venue rule

The example includes the operator and describes recording and transcript evidence. Series pages change. Archive each exact rule and contract at listing.

### 21  [Bose345 · Earnings transcripts](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c)

Data • Dec 17, 2025 · pinned project source

The hash-verified V2 snapshot ends in May 2025. It supports broad lexical training. An old transcript dated in 2024 does not establish access to this version in 2024.
