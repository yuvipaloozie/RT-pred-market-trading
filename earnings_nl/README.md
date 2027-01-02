# NL · Earnings mention replication

[NL-01 · Speech](../notebooks/02_mentions/03_earnings_replication/nl_01_speaker_history.html) · [NL-02 · Prices](../notebooks/02_mentions/03_earnings_replication/nl_02_price_conditioning.html) · [NL-03 · Execution](../notebooks/02_mentions/03_earnings_replication/nl_03_order_replay.html) · [Independent EB reference](../earnings_v2/README.md) · [Literature review](../literature/earnings_mentions_review.md)

## Released encoder · December test

See the [neural protocol](NEURAL.md) for the published weights, eligibility gate and combined rebuild. **The results below this section refer to the earlier non-neural model.** The current NL notebooks open with the actual released-model test. Use the neural_books module for publication.

The strict run covers 3,026 decisions on 372 contracts across 28 calls. At seven days 106 contracts on 12 calls qualify. Equal-call Brier was 0.15445 for calibrated price, 0.15514 with refreshed local language, 0.15610 with V2, 0.15778 with the full neural head and 0.15212 with the text-only head. All use the same price and same-horizon calibration data. Switching from Fresh to the full neural model worsened contract-weighted Brier by 0.00086 (95% call interval for improvement −0.00472 to +0.00294). This does not establish an encoder explanation for the published gap.

The text-only result is exploratory and selected from multiple comparisons. Its point estimate improved on price at all ten correlated checkpoints but it triggered no purchases. The full neural model lost $1.72 on 13 simulated purchases, all NO, across eight calls. Its seven-day improvement changed sign when restricted to the most recent hourly slot, underscoring the sensitivity to the quote sample. No model was promoted.

## Earlier proxy experiment

**We did not reproduce the published improvement at contract level.** At T−168h, equal-call Brier goes from 0.16619 to 0.16407 for Fresh on 668 priced phrases across 84 calls. The change is +0.00212 with a 95% listing-week interval of −0.00318 to +0.00395. There are only nine listing weeks, and 46 calls share one week. Contract weighting gives +0.000025 against the [corrected published +0.0039](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/numbers.tex#L171-L184). Equal weighting gives a call with one priced phrase the same influence as a call with 15. Omitting the single most favorable event reduces the equal-call estimate to +0.00097.

**Training clock matters.** All 668 original seven-day predictions had to borrow opening calibration. The secondary weekly test learns from prior T−168h contracts only. It retains 299 contracts across 37 calls, with equal-call gain +0.00374 (interval −0.00360 to +0.00862) and contract gain +0.00015. The V2 blend goes from −0.01088 equal-call gain in the first design to +0.00123 in the smaller weekly test. No direct model ranking is justified across those two different samples.

**Execution.** With the original monthly fit, Fresh lost 1.37¢ per simulated purchase on 122 entries across 59 calls (121 NO and 1 YES). The paired direction imbalance and clustered uncertainty matter. The 95% whole-call bootstrap interval per purchase is −10.76¢ to +8.45¢. Segment lost 3.55¢, Blend lost 2.04¢ and FreshV2 lost 1.61¢ per purchase on different sets of signals. The paper reports [positive simulated returns](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/tables/tab_trading_slices.tex). This is a comparison of methods with different coverage, prices and language encoders.

All 1,936 requests returned. The 16 empty responses are one BULL event already closed before the eligible window. The remaining 1,920 histories support 15,765 scored pre-call rows, counting repeated contracts across checkpoints. Of the 668 scored seven-day rows, 602 have additional issuer speech and 330 have the latest eligible hourly slot. The 172-hour download window provides at most four hours of earlier price history at T−168h. Strict exclusion of a candle ending exactly at the cutoff also differs from the authors' inclusive boundary. Repeated contracts across horizons are not independent. No live orders were placed.

The schedule search covers all EB series. Of 397 calls, 391 have an exchange milestone. Only 144 calls covering 1,936 contracts have a listing and surviving update prior to at least one checkpoint. Of these, 90 calls and 1,171 contracts qualify by seven days. This is a retrospective sample conditional on the surviving schedules and settlements. It cannot establish how often a schedule was visible on a live screen.

## Transcript vintages

The original dictionary, logistic and negative-binomial parameters, and two-year prevalence vector stay fixed. NewLex and NewCount update the issuer-specific features only. The original EB forecasts and older Segment features remain as matched controls. Fresh combines new language scores with calibrated price. Blend uses V2 and price. FreshV2 combines both.

* [Rogersurf, research and educational use only](https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts/tree/7bae3243fcf2dcd9412872950a664e1522770904) was published May 13, 2026. The May 14 UTC gate makes June the first eligible listing month. Keep only named turns after the full conference call transcript heading. Of 6,938 records dated after the EB archive, 6,447 met the split and length criteria.
* [Jiang et al., Earnings25 v1](https://zenodo.org/records/18762168), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), was published June 19, 2026. June 20 UTC is the conservative gate. July is the first eligible listing month. Derived role and phrase counts use the full speech segments. Of 514 records, 35 lacked a unique issuer mapping and 13 failed the split screen.
* Within each vintage prefer the attributed Earnings25 record where two sessions for one symbol are less than 45 days apart. The June snapshot includes 5,277 additional records. From July onward the combined snapshot adds 5,567, including 466 from Earnings25 and 5,101 from Rogersurf. The latest call date is May 12, 2026. These vintages overlap and must not be summed. Files with speaker names do not guarantee role accuracy. Moderator detection and management versus analyst labels are inferred. Only counts and provenance stay in the project. The raw research texts stay in the external local cache.

## Correspondence to the paper

Use the [December correction](https://github.com/Shivesh777/NoLBERT-Mentions#fix-of-15-december-2026) and [price and entry implementation](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/kit/price_plus.py).

| Component | Local implementation | Remaining difference |
|---|---|---|
| Synthetic training | Sorted fixed EB lexicon, 24 random tasks per call, seed 3426 | Avoids historical menus constructed from future listings |
| Eligible turns | Operator handoff and opening speaker recurrence | Speaker-labelled public transcripts, no Capital IQ role codes or independent audio validation |
| Language model | Lex logistic and segment-based negative binomial with two prior calls | No original transformer inference, weights or seed ensemble. No current peer speech. Single-hit targets only |
| Chronology | Three point-in-time release gates. Historical within-archive splits are retrospective | Text ends May 2026. Disclosure time, label consistency and market inventory survivorship remain limitations |
| Quotes | Last available completed hourly candle strictly before decision. Older quotes cannot trigger orders. Scoring needs a valid two-sided book and uses a prior trade above a 25¢ spread | Bar time does not certify quote freshness, field publication latency or depth. Trade search is bounded by available bars |
| Model | Separate logistic fits on clipped log odds from past resolved calls at month start. At least 30 priced calls | Fixed regularization and expanding fits replace paper model search. If scheduled history is too short the six-hour opening model transfers. Check train_clock and train_h. The separate same_horizon.csv compares Monday UTC expanding fits with 30 prior settled calls at the same horizon only |
| Entry | First side with at least 5¢ modeled net, rounded fee, unit size, hold to settlement | Separate pre-call and opening clocks. No guaranteed fills. No historical fee schedule audit |
| Evaluation | Equal-call loss, contract sensitivity, issuer and week clusters, signal and execution logs | Overlaps prior development. Multiple secondary comparisons. No independent confirmation |

The paper gives seven corrected gain estimates. We evaluate all ten horizons from its [data protocol](https://github.com/Shivesh777/NoLBERT-Mentions/blob/main/paper/sections/data.tex). Scores use weekly paired intervals with equal call weights and show pooled contract means for comparison. Trading scans only 168, 96, 72, 48 and 24 hours, allowing at most one purchase per contract. Timing is measured against the exchange milestone, not an ex-post recording timestamp. Missing or inactive markets and unavailable references are never negative outcomes.

The surviving MN inventory samples up to four binary contracts per call by ticker hash before looking at liquidity. The pre-call downloader covers the available eligible EB inventory independently of that cap. Earliest event settlement and closure are used solely to suppress already inactive opportunities. The milestone table is retrospective and its updated timestamp is a necessary screening condition, insufficient to prove that the schedule was observed. Historical reports should never be called a prospective test.

## Reproduce

Use the Python environment and thread settings in [EB](../earnings_v2/README.md). Keep the original EB and MN processed inputs, pinned external Parquet, venue inventory, milestone cache and first-day bars in place. From the workspace root run these modules in order.

~~~powershell
& $py -m earnings_nl.collect schedules
& $py -m earnings_nl.collect
& $py -m earnings_nl.acquire25
& $py -m earnings_nl.acquire26
& $py -m earnings_nl.roles
& $py -m earnings_nl.language
& $py -m earnings_nl.turns26
& $py -m earnings_nl.fresh extract fit rogers
& $py -m earnings_nl.replay
& $py -m earnings_nl.check
& $py -m earnings_nl.tables
& $py -m earnings_nl.books
& $py scripts/check_notebooks.py
~~~

For a new research vintage, preserve the existing processed folder first. For an offline rerun with the refreshed counts and refresh.csv present, start at replay. For the original result preserve the raw cache. Substituting revised exchange schedules changes eligibility. Collection caches public hourly candles covering 172 hours before each scheduled event. Do not mix partial downloads with a claim of full coverage. Review inventory.csv, especially full, reason, bar and trade_bar. Check the training clock before interpreting scheduled rows. The companion results describe the expanded run. Revisit interpretations after any data change.

The manifest pins source and output hashes. The roles file contains counts and digests only. Scores are in scores.csv, the unrestricted midpoint sensitivity in midpoint.csv, the order ledger in orders.csv and the language holdout in test.csv. The checks repeat the fit after changes to future settlements, verify earlier books and cutoff ordering, and test late-input rejection.

## Forward-only recording

The optional **earnings_nl.forward** module scores a local observation without ordering. Invoke it with a path to a JSON object matching REQUIRED in forward.py. Supply existing, independently timestamped EB probabilities and provenance, the current archived single-hit rule, series identity, exact normalized dictionary phrase, scheduled call, horizon in hours, book and trade in cents. Both trade fields may be null on a narrow book. All timestamps need time zones. Upstream evidence and rule eligibility must be verified separately.

The program prepares the archive before reading the observation, records local receipt time, and accepts observations in the last five minutes strictly before the target. It checks book freshness, input dates and the V2 fit boundary. A wide quote requires a prior trade. It writes exclusive local files keyed by contract and horizon. A missed deadline or unknown term may leave a receipt without a forecast. Retain such failures. These files are local and editable, with no external timestamp authority. This is a manual research intake, with an opening-trained calibration model, no automatic collector and no live observations yet.

For a confirmatory study lock T−168h, record every eligible and skipped contract in real time, preserve cancellations and schedule changes, and use two new reporting seasons. Require positive gain in each season and a pooled paired interval above zero. Evaluate execution separately at documented spreads, sizes and latency. Keep the RT research freeze in effect.
