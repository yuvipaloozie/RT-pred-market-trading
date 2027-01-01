# Strategy 02 · Mentions · Submarket EDA

[Continue to combined research · MN-01](../notebooks/02_mentions/01_combined_research/mn_01_market_audit.html)

[Market inventory](../notebooks/02_mentions/00_submarket_eda/em_01_market_inventory.html) · [Pricing study](../notebooks/02_mentions/00_submarket_eda/em_02_pricing_and_execution.html) · [EM-01 notebook](../notebooks/02_mentions/00_submarket_eda/em_01_market_inventory.ipynb) · [EM-02 notebook](../notebooks/02_mentions/00_submarket_eda/em_02_pricing_and_execution.ipynb) · [Test results](results.json)

## Decision

Keep Strategy 02 in research. The 2,527 eligible contracts map to an estimated 156 broadcasts across 12 groups. The largest group covers 27 episodes. The first full hourly midpoint exceeded the YES rate in 11 groups, yet buying NO lost money in all 12. None of the positive net results passed the adjusted 5% threshold.

| Six hours after opening | Episodes | Weeks | Net NO per contract | Weekly 95% interval |
|---|---:|---:|---:|---:|
| Survivor host | 24 | 22 | −4.52¢ | −11.14¢ to +1.84¢ |
| Love Island cast | 25 | 7 | +2.77¢ | −0.73¢ to +5.64¢ |

Survivor’s 11.56-point midpoint gap passed the adjustment (p = 0.027). On the matched NO sample, half the spread exceeded the gap. Love Island merits a check on new episodes with timestamped releases and quote size. Its estimate fell to +0.88¢ at 3¢ slippage on the matched stress sample. We cannot attribute either result to retail behavior.

## Research proposal

Test a single claim first. Do traders pay more for a listed YES than its observed chance of winning, by enough to buy NO at the ask? Compare programs separately and give each broadcast equal weight. Treat the first complete hour as the main diagnostic. Report six and 24 hours even when they look worse. All three are exploratory. No final holdout was used or claimed.

The four audits informed this design.

- **Architecture.** Phase 6 separated selection, sizing, fees and execution. Keep that separation. Reuse the existing HTML stylesheet and rounded single-contract fee convention. Do not run RT publisher, scanner, portfolio or ledger code. No RT thresholds or exits carry over.
- **Coverage.** Phase 0.5b’s six eligible media events covered three weeks. Its 4.006¢ estimate had an adjusted p-value of 0.7386. The collector took the first 35 non-earnings series, limited pages and used final volume. Most of the local media records concerned politics or news. They are unsuitable as an entertainment benchmark.
- **Language.** Count whether any eligible speaker used any allowed alternative at least once. “Trump” and “Trump (5+ times)” have different outcomes of interest. A recap may qualify twice across episodes. Final rules and titles support a retrospective audit only. Historical revisions can change them.
- **Statistics.** Many phrases can settle together. Keep broadcast groups intact. Calendar clustering also matters for repeated casts, vocabulary and shared news. Treat evidence from a handful of weeks as weak even when a bootstrap interval looks precise.

## Reproduce from the repository root

Use Python 3.12 with pandas 3, NumPy 2, Matplotlib 3.10 or later, tzdata, IPython 9 and a Jupyter Python kernel for interactive use. No credentials are required. The following commands write reports and local data here and notebooks in the Strategy 02 folder.

~~~sh
python mentions/collect.py
python mentions/discovery.py
python mentions/collect.py bars
python mentions/complete.py
python mentions/trades.py
python mentions/test_study.py
python mentions/build.py
python mentions/eda.py
python mentions/verify.py
~~~

Run the collectors sequentially to limit throttling. Repeat an interrupted command to fill cache gaps. Successful responses stay cached. For a new vintage use a fresh checkout without the local cache. A new query can yield revised rules, different feed boundaries and additional listings. Review the classification and prose before releasing another vintage. Run both notebooks from their notebook folder or the repository root after acquisition. Each report executes its own cells. The study modules contain the calculations.

- `raw/` contains gzip JSON responses, request paths and UTC collection times. `results.json` records a digest of the exact local cache and aggregate tests. Public API access does not confer redistribution rights. Keep raw data and row extracts local under the applicable [Kalshi terms](https://kalshi.com/terms).
- `processed/contracts.csv` preserves the title, rules, speaker proxy, result, timestamps, feed, volume and flags. `events.csv` contains one row per venue event. `series.csv` includes empty series. `unmatched.csv` lists indexed events with no market. `discovery.csv` and `followup.csv` keep the supplemental search separate.
- `snapshots.csv` includes pilot rows outside scope. Filter on eligible before analysis. Use ticker and h as the key. Price columns use cents, yes is 0 or 1, decision is Unix seconds. The raw quote data covers the opening 25 hours. Later close and settlement fields describe outcomes only.
- `tests.csv`, `comparisons.csv`, `paired.csv`, `availability.csv`, `trade_check.csv`, `stress.csv` and the subgroup tables support the report. Missing values mean unavailable estimates or skipped orders.

## Data audit

| Source | What we can measure | What remains unknown |
|---|---|---|
| [Kalshi live and historical](https://docs.kalshi.com/getting_started/historical_data) | 40 targeted series from the series catalog. Both market feeds paginated without status or volume filters. 4,032 archive and 45 live records. Separate event index, settlement, rules, hourly bid and ask closes, bar volume and a small transaction check. | Permanently removed listings, historical rule versions, queue position, size at the quote, recording dates and leaks. |
| [Becker](https://github.com/Jon-Becker/prediction-market-analysis/blob/main/docs/SCHEMAS.md) | Trade IDs, execution timestamps, price in cents, size and taker side. Market snapshots have results and fetch times. The [local audit](../BECKER.md) found a 36 GB archive dated February 5, 2026. | No local parquet or verified entertainment counts. No comparison of exact overlaps, missing records or settlement discrepancies was possible. A fetch-time bid cannot supply earlier quotes. The snapshot predates the summer shows. |
| Local Phase 0.5 | 110 media contracts across 22 listings before the timing screen. The seven earlier studies and HTML reports remain unchanged. | The filtered extract cannot estimate the missing zero-volume or inactive population. |

The catalog contained 18,448 series. We selected plausible show, speaker and mixed series for review. Some are controls for false matches, such as All In with Chris Hayes and Microsoft Ignite. No earnings-call strategy enters this test. KXENTMENTION contains Survivor and SNL alongside sports. KXROGANMENTION includes UFC. KXOSCARMENTION sits outside the Mentions category. The supplemental eight-series scan occurred after the pilot. Its five event matches are neither validation nor part of the initial denominator.

## Timing and scope

Classify by the contract title and speaker, with rule checks for blank templates, count thresholds and non-occurrence options. The 12 groups distinguish host from cast, individual guests by show, a sports-themed late show, creator videos and SNL segments. SNL 2025 uses broader episode wording. A monologue is a distinct scope. Episode keys merge Survivor season and episode across series, SNL Saturday and Sunday segments by week, and Colbert guests by ticker date. MrBeast next-video IDs remain proxies. Duplicate uploads or changed release dates could reduce the count. Scripted South Park, mixed awards ceremonies and thin podcast histories remain inventory only.

[CBS season 49](https://www.cbs.com/shows/survivor/episodes/49/) and [50](https://www.cbs.com/shows/survivor/episodes/50/) list weekly air dates. We check the start of the air date in New York, a conservative bound when exact release times are absent. [Peacock’s schedule](https://www.peacocktv.com/blog/love-island-usa-season-8-release-date-cast-application-host-details) and [episode dates](https://en.wikipedia.org/wiki/Love_Island_USA_season_8#Episodes) give a scheduled 9 p.m. Eastern cutoff. Filming precedes release by one to two days. Schedules are retrospective checks only. Neither a live program name nor a market close establishes first public access.

## Estimation

- Use the first UTC hour boundary at least h hours after opening. Require that exact completed bar before close and 0 < bid < ask < $1. No last trade substitution or future bar. The pilot takes up to four binary tickers per selected event by ascending SHA-256 digest. The main sample uses every eligible binary occurrence listing in scope, including the pilot. Their estimates are dependent.
- With prices in cents, YES pays 100y and NO pays 100(1−y). The NO ask is 100 minus YES bid. Subtract ask, slippage and the [general fee](https://kalshi.com/docs/kalshi-fee-schedule.pdf), rounded up to cents at the slipped price. The catalog lists quadratic fees with multiplier one. Historic fee changes remain unverified. A one-contract fill is hypothetical. The half-fill column randomly misses half in expectation, independent of outcome. The midpoint scenario assumes free execution with no adverse selection. Neither models a patient order queue.
- For each metric average available contracts within a broadcast, then average broadcasts within a group. Bucket tables repeat that weighting within each bucket. Brier score averages squared probability errors. Log loss uses natural logs. Both scores are identical for complementary NO probabilities. Positive gap equals midpoint minus realized YES in percentage points. A wide, inactive book can produce a midpoint near 50% with little information.
- Pair agreement is the fraction of within-broadcast outcome pairs that match. Co-error divides average pairwise residual products by mean squared residuals across broadcasts with at least two quotes. It measures shared errors and can reflect common bias. It is not a causal correlation estimate.
- Bootstrap whole events or entry weeks with replacement. Assign multiweek broadcasts to the earliest included decision week. Retain event counts in each week. Use percentile intervals and two-sided sign flips of weekly sums, exact for every group in this study. The tests assume independent symmetric weekly sums. Bonferroni covers 12 scopes × 3 horizons × 3 tests (gap, NO, YES). Intervals are pointwise. Week dependence, sparse clusters and retrospective design limit inference. Subgroups, hand-selected names, timing, fee sensitivity and removal of winners are descriptive only.
- We cannot isolate a network effect from show identity or cultural popularity from the exchange’s listing decisions. Repeat means the same exact label opened earlier in this group. It does not measure word frequency or a trend. Hand labels in study.py cover only selected names and common terms. No current LLM or later transcript contributes predictions.

## Next research gate

M1 should begin with prior resolved listings of the same phrase and scope, using (wins + 1)/(settled + 2) as a transparent benchmark. Separately count comparable broadcasts with at least one qualifying mention, including episodes without markets. Missing coverage stays unknown. Test a Poisson approximation against observed zero counts and speaker variation. Store source, availability timestamp, rule version, permitted use and hashes before any text processing.

The [Academy archive](https://www.oscars.org/oscars/awards-databases) covers acceptance speeches, which cannot stand in for hosts. [Apple Podcasts](https://podcasters.apple.com/support/5316-transcripts-on-apple-podcasts) describes creator transcripts. [YouTube](https://developers.google.com/youtube/data/reference/rest/v3/captions/download) requires edit permission for caption downloads. No verified complete licensed corpus was found or copied.

Only after the timing and coverage audit, compare M2 forecasts on expanding windows of already settled labels. Group broadcasts, fit preprocessing inside each fold, reserve new dates and test unseen speakers separately. M3 would compare the simple fade, filters, fundamental and ML selection with identical sizing before varying capital ($2,500 and $10,000). M4 would test calendar risk, fills, selection versus sizing and RT overlap. M5 requires independent evidence before paper integration. No model training, portfolio replay or paper trading occurred here.



