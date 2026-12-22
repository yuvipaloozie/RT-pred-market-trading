# RT Quant research decision · 21 December 2026

**Keep the strategy in paper research.** The existing evidence supports testing a pre-embargo NO bias. It does not establish an incremental ML edge or an executable return. The first experiment should compare filtered NO, calibrated market probabilities and the full model on the same opportunities.

## Which record is current?

| Source | T−14 all-listed trades | Wins | Ending equity on $10,000 |
|---|---:|---:|---:|
| GitHub main, Phase 3 cell 23 | 40 | 31 | $14,941 |
| Local main, same cell | 39 | 31 | $15,194 |
| Running OOS Backtest | 40 | 31 | $14,940.83 |

The GitHub connector returned main at 2e66d47eed7cc0a098998f8a821cd293c91cefe9, identical to the local tracking ref. Git comparison against that object showed one local commit, 13282a8, changing eight files. These cover Phase 3 notebook, HTML and builder, scanner, ledger, EB features, live scoring and Phase 4 tests. Six further working edits change the API, overview, scanner and ledger views, formatting and types. They expose comparison portfolios. The [inventory](audit_inventory.csv) identifies each of 133 tracked files and both change layers. GitHub cannot reconstruct the local ignored raw dumps, databases, Parquet and model caches from the tracked summaries alone.

The API reads s3_t14_trades.parquet for the historical series and contains literal Phase 3 statistics at src/rt_quant/app/api_server.py lines 515 onward, including Sharpe 2.13. The file predates the local commit. No tracked Python or notebook writer references this exact filename. The 26.6% display is mean trade ROI, while 49.4% is compounded account return. Neither measures live performance. The local 51.94% snapshot also differs from the proposed live strategy. Do not substitute one headline for another. Publish a single run manifest with source revision, data hashes, as-of rules, filters, sleeve, fee and risk configuration. Derive every metric from its trade ledger and reject missing or mismatched inputs.

## Decision gates in order

1. **Rebuild predictions by entry time.** [Model audit and SQL](audit_model.md). A seven-day feature cutoff admits later pageviews for 58/59 eligible nonfestival T−14 films and 60/61 T−10 films. At T−7, 15/62 have intervening labeled releases. These counts describe exposure before trade selection. The P&L effect is unknown. Require availability timestamps for every feature, label and order book. Refit all stages on prior available labels only. Change every future input in a test fixture and require identical earlier predictions and orders.
2. **Reconcile the research and live scorer.** Replay captured scanner inputs through both paths with the same score definition, model bundle, review gate and missing-value policy. Require exact strike and side agreement and explain every probability difference. Retain abstentions. The 83-film market CRPS of 7.048 beats Regime A at 7.324 on average, with considerable uncertainty. Better standalone film forecasts need not improve contract selection.
3. **Replay cash and fills.** [Execution audit](audit_live.md). Process quotes, orders, partial fills and settlements in timestamp order. Reserve cash across films and strikes. Reprice each depth level, disallow unknown or empty depth and separate hypothetical maker prices. Reconcile filled quantity, cost, fees and P&L to each ticket. Keep the 12 legacy open tickets in their own cohort. Zero settlements provide no realized evidence.
4. **Measure incremental value.** [Notebook review](audit_notebooks.md). Freeze a single primary horizon and a fixed risk budget. For each eligible film compute full-model net dollars minus calibrated-market net dollars, with zero for abstention. Repeat against filtered NO. Report equal-risk and actual-sizing results separately, plus fill rate, capital-days, maximum concurrent exposure and drawdown. Resample release weeks with all strikes together. Preserve an untouched forward cohort. A matched T−7 mean ROI tie at 35.03% and a T−14 interval touching zero do not establish a model premium.
5. **Set a prospective decision rule.** Predeclare the economically meaningful minimum gain and stopping date using pilot variance. Require a positive lower confidence bound after costs versus the simpler benchmark, stable conclusions under worse fills and no unresolved timestamp or reconciliation failures. Avoid tuning on the forward cohort. Until then show historical results as exploratory.

## Verification and boundaries

Opened all six HTML files in headless Edge via Playwright (Browser plugin not available), inspected stored notebook content and compared Phase 3 outputs across Git revisions. Reviewed seven notebook files including the duplicate. No full ingestion, retraining, corrected replay or exhaustive visual inspection of every figure. Inventory checks include hashes and Python/JSON parsing. Review depth focused on decision-critical code and data, with no dependency or binary audit.

At 127.0.0.1:3000, Live Desk showed $1,000 equity and 12% deployed, Scanner showed 16 events and four eligible, Paper Ledger showed eight primary positions, and OOS Backtest showed the older series. Overview, historical trades, research and a candle request returned HTTP 200. The API on 8010 used a temporary copy of the ledger. No scan or settlement was initiated. Both temporary servers were stopped.

All 32 unittest cases passed with Python 3.12 and compatible dependencies staged in a temporary directory. Local .pylibs contains Python 3.13 native builds, so startup failed initially. Pin and test one clean environment. TypeScript passed with no emit. ESLint reported react-hooks/set-state-in-effect at page.tsx 54, HistoricalTradesView.tsx 103 and 109, TopNav.tsx 39 and a font warning at layout.tsx 30. CI runs Python tests only. Add frontend checks and regression fixtures for cutoff, cache invalidation, zero depth, overlap and API-to-notebook parity.
