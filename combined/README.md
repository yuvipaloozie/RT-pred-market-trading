# Strategy 02 · Mentions · Combined research

[Previous stage · EM-02](../notebooks/02_mentions/00_submarket_eda/em_02_pricing_and_execution.html)

[Start with MN-01](../notebooks/02_mentions/01_combined_research/mn_01_market_audit.html) · [Probability models](../notebooks/02_mentions/01_combined_research/mn_02_probability_models.html) · [Language and attention](../notebooks/02_mentions/01_combined_research/mn_03_language_and_attention.html) · [Trading](../notebooks/02_mentions/01_combined_research/mn_04_trading_tests.html) · [Validation](../notebooks/02_mentions/01_combined_research/mn_05_validation.html)

## What happened to the 25¢ NO result?

[MN-01](../notebooks/02_mentions/01_combined_research/mn_01_market_audit.html#s9) reconstructs the ranking. [MN-04](../notebooks/02_mentions/01_combined_research/mn_04_trading_tests.html#s11) reprices the alternatives on the same 21 earnings calls. Final close was unknown at entry. Even a few seconds of variation mattered because the screen kept the latest five qualifying contracts. The original picks settled YES only 11.43% of the time.

| Retrospective NO test | Priced phrases | Net cents per contract, equal call weights |
|---|---:|---:|
| Original EDA | 101 | +25.19 |
| Refetched picks | 104 | +25.21 |
| Include every priced phrase with final volume ≥300 | 302 | +0.76 |
| Also remove the volume requirement | 313 | +0.81 |

All 101 original bids, asks and returns match. Across eight closing weeks the bootstrap interval for the wider volume-qualified set is −3.80¢ to +5.92¢. Random five-phrase samples average +0.75¢. Selection by final close explains most of the discrepancy even before changing clocks. In a separate subset of 47 phrases priced at both times, moving to six hours after rounded open takes NO from +1.50¢ to −25.50¢. Half the spread increases from 3.04¢ to 20.86¢. This subset covers just 11 calls. Both pre-close screens rely on hindsight.

## Decision

**Keep both markets in research.** Earnings YES prices exceeded realized frequency by 1.83 percentage points in earlier rolling forecasts and by 0.70 points in the late sample. The simpler NO-only correction earned +0.37¢ per opportunity with an interval spanning zero. The Joint model lost 7.35¢ per purchase. Simulated results use one share per event. Nothing connects to the scanner or the paper accounts.

| Six hours after rounded open | Opportunities | Orders | YES / NO | Total | Cents per event | Weekly 95% interval in cents |
|---|---:|---:|---:|---:|---:|---:|
| Earnings · Always NO | 494 | 376 | 0 / 376 | −$65.13 | −13.18 | −17.19 to −8.32 |
| Earnings · intercept correction, NO only | 494 | 62 | 0 / 62 | +$1.84 | +0.37 | −1.44 to +2.40 |
| Earnings · price-free Base | 494 | 243 | 79 / 164 | −$13.25 | −2.68 | −5.84 to +0.10 |
| Earnings · Joint | 494 | 83 | 0 / 83 | −$6.10 | −1.23 | −3.78 to +0.83 |
| Earnings · Joint with dated transcripts | 494 | 85 | 0 / 85 | −$7.43 | −1.50 | −3.67 to +0.37 |
| Entertainment · Joint | 120 | 66 | 0 / 66 | +$10.01 | +8.34 | +0.91 to +15.54 |

Of 113 late earnings opportunities, 60 had six-hour quotes and two cleared the Joint threshold, losing $1.12 in total. The median late spread was 39.5¢. Two purchases give little information about future performance. Entertainment’s Holm-adjusted two-sided probability was 0.311 for Joint. Delaying one hour left 40 simulated fills and +$6.22 with a per-event interval spanning zero. EM data had already been explored. Neither the episodes nor the contract rules are pristine prospective observations.

## What to measure first

A statement must be uttered by a qualifying speaker during the eligible interval. Any allowed alternative can win. Estimate the frequency of listed outcomes across events, then measure use in archived calls, which also cover words the exchange did not list. A trader can use the market as an informative prior. The price-free challenger is a test of what language alone can add.

* [Mayew and Zhu](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6725999) motivate the disclosure baseline. [Kim et al.](https://arxiv.org/abs/2602.21229) motivate combining language with price. [Deng and Whelan](https://www.karlwhelan.com/Papers/Kalshi.pdf) motivate separating calibration from spread and execution. The studies measure different samples and metrics. These notebooks test the ideas independently.
* The [transcript archive](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/tree/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c) ends May 15, 2025. Its pinned revision was published December 17, 2025 at 11:34:30 UTC. The main text challenger requires both the publication gate and a call date more than 14 days before first listing. Four qualifying older calls exist for 5,223 eligible contracts. Text includes analysts, and word-boundary matching only approximates venue grammar.
* On 614 publication-eligible quoted phrases from 214 calls, the transcript variant reduced Brier loss by 0.00629 compared with the same coverage indicator alone. Versus midpoint, the gain was 0.00406 with a weekly interval of −0.00184 to +0.01042. These are exploratory contrasts. The model can benefit from language without beating a liquid price.
* [Wikipedia user pageviews](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/concepts/page-views.html) cover 206 quoted rows across 159 calls. A seven-day change relative to the preceding 28 days made loss 0.00062 worse than the matched mapping indicator. No evidence here establishes that social or video data cannot help. An original newswire feed, captions, press releases or social snapshots need collection UTC, publication UTC, version and counts as actually visible before the decision. Current total views would leak the future.

## Data boundary and replication

See the [design record](DESIGN.md), [input digest](vintage.json) and [notebook style guide](../notebooks/STYLE_GUIDE.md). Existing EM files and the December 28 series catalog are dependencies. The December 31 earnings inventory covers 216 series on the live and historical market feeds. Of 11,127 listings, 8,106 settled YES or NO. Remove occurrence-count contracts and a non-earnings call to retain 7,985 phrases in 582 calls. Final terms may have changed. The catalog may omit retired series. The data do not validate historical depth, the actual event clock or original availability of every label.

The target is up to four binary listings per event ranked by SHA-256 of ticker, then downloaded in ascending SHA-256 order of ticker concatenated with the literal string "order". All **2,332 of 2,332** planned histories contain candles. After phrase exclusions 2,300 histories remain across 582 calls. At the six-hour clock 1,137 have valid quotes across 404 calls, 1,140 lack the exact bar, 19 have invalid books and four were closed. The rolling model starts after warmup. An event without a qualifying trade earns zero. The date audit is separate. Only 47 series have schedule responses, collected alphabetically plus an NVIDIA pilot. After linking, 67 of 83 Joint orders lack a verified exchange schedule match. No schedule field selects orders. This is a listing-relative replay.

For a clean rebuild from the repository root use Python 3.12 with pandas 3, NumPy 2, Matplotlib 3.10+, IPython, tzdata, Pillow and DuckDB 2. The current project-local install is under .venv/plot_libs. For PowerShell with the bundled interpreter set the following session variables.

~~~powershell
$env:PYTHONPATH = "$PWD\.venv\plot_libs;$PWD"
$py = "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$env:MPLBACKEND = "Agg"
~~~

Use the existing local cache for an offline rerun. The transcript extraction only needs repeating if the language inputs change. Keep the raw archive outside OneDrive under LOCALAPPDATA/mentions_research. The hashed input manifest refers to the exact local vintage, including raw HTTP capture times.

~~~powershell
& $py -m combined.pipeline
& $py -m combined.test_replay
& $py -m combined.test_bridge
& $py -m combined.books
& $py -m combined.verify
& $py scripts/check_notebooks.py
& $py scripts/serve_reports.py
~~~

To acquire a new vintage, run these modules in a separate checkout with the [EM dependencies](../mentions/README.md). The collectors reuse successful responses on retry. Running the unrestricted pipeline rebuilds all results. Recheck the sample, source metadata, cutoffs, public revision, text and guide before publishing. Additional data are a follow-up analysis once the initial results are known.

~~~powershell
& $py -m combined.acquire
& $py -m combined.acquire bars 4
& $py -m combined.compare_collect daily
& $py -m combined.compare_collect open
& $py -m combined.timing
& $py -m combined.attention
& $py -m combined.corpus
& $py -m combined.language
& $py -m combined.pipeline
~~~

Raw responses and row-level extracts stay local. The notebook inputs are generated under processed. The universe file includes exclusions. History includes only eligible rows. Quotes records the exact bar and next-hour book. Forecast holds predictions by ticker, horizon and freeze flag. Orders holds the one-unit simulated ledger by policy. Reference timestamps are UTC, prices are in cents and probability fields range from zero to one. Run notebooks from their folder or the repository root. The HTML reports embed every figure for offline viewing. Review the [historical candle schema](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) and [fee assumptions](https://kalshi.com/docs/kalshi-fee-schedule.pdf) before any prospective study.
