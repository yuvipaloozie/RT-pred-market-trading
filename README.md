# Rotten Tomatoes Prediction Market Quant Strategy

## Prospective paper comparison

Open the [local dashboard](http://127.0.0.1:3000). The three independent simulated accounts start at $10,000 each. No exchange credentials or real orders are involved.

| Account | Entry and allocation | Exit |
| --- | --- | --- |
| A2 Control | Up to two NO strikes closest to 50¢, flat 3% film budget | Settlement |
| A2 Protected | Same signals and budget as the control | 60% decline per strike |
| S3-NO Protected | Rank NO by expected profit per dollar after fees, require 3¢ of edge, use half Kelly capped at 3% per film | 60% decline per strike |

The scanner uses the first eligible observation from 14 through 5 days before close, a 35–92¢ NO ask and at most 6¢ spread. The live gate requires an explicit zero critic count on a matching Rotten Tomatoes page and rejects known festivals. The existing live safeguard skips a film when its implied score has moved at least eight points from the first in-window observation. Positions share each film budget. There is no borrowing or extra 10% portfolio cap. Order sizes include entry fees and assume sufficient depth. A film can enter only once per account.

A positive NO bid at or below 40% of entry triggers a protected sale. The next distinct scan with a later positive bid before close executes it, including a selling fee. This can be worse than the trigger. No profit target applies. Unfilled positions await a confirmed settlement. Bid marks show open P&L. Realized proceeds can fund later entries. The paper cadence depends on actual scans. The historical study generally had daily quotes.

Use **Scan Kalshi** to record observations. No schedule is installed. Missed dates are never backfilled. First successful scan starts the history. Failed scans do not fabricate outcomes. The CLI also supports `python scripts/three_scanner.py report`, `preview`, `scan` and `daily`. The last command skips an already scanned UTC date. S3 uses the existing local frozen training archives, which are excluded from Git. Without them, S3 abstains and the scanner reports a warning.

The API serves `GET /api/prospective` and `POST /api/prospective/scan`. Back up `data/prospective_paper.sqlite3` locally. The original four-account ledger remains separate at `data/four_paper.sqlite3` with read-only dashboard access through `GET /api/four`. Prior performance stays out of the new comparison.

The research cutoff is pinned by [the exit study](data/exit_study.json), [the final downside sweep](data/final_stops.json) and [the matched sizing study](data/stop_caps.json). The historical comparisons informed the choice of rules. Only subsequent observations belong in this prospective evaluation. See also the [earlier four-account stress tests](FOUR_STRESS.md).

**[Start here · Seven reports and a visual guide](research_guide.html)** · [Current study](phase6_independent_validation.html) · [Local dashboard](http://127.0.0.1:3000)

## Matched $10,000 accounts

Open [Notebook 6](phase6_independent_validation.html#s15) or Backtest → Tearsheets. Each account starts with $10,000. A2 buys NO near 50¢. S3-NO uses the reconstructed forecast for NO and S3-2 can also buy YES. The two-sided comparison is historical only.

- Per film combines strikes and counts a movie once.
- Calendar includes idle days and values open contracts at the last observed midpoint each UTC day. The bid path excludes exit costs and assumes sufficient depth.
- Frequency assigns eventual profit to the first scan, including skips. Busy periods had more than seven other film listings over the prior 28 complete days. This historical split never controls trades.

After rebuilding the dynamic and early studies with the local archive, run the following from the repository root with the project environment active.

```sh
python scripts/daily_marks.py
python scripts/edge_frequency.py
python scripts/tearsheets.py
python scripts/sizing_grid.py
python scripts/side_calibration.py
python scripts/common_stress.py
python scripts/size_fill_stress.py
python scripts/read_risk.py
python scripts/exit_study.py
python scripts/read_exits.py
python scripts/final_stops.py
python scripts/stop_caps.py
python scripts/publish_research.py
python scripts/check_phase6.py
```

[Calibration and risk](phase6_independent_validation.html#s19) compares 57 threshold accounts, 432 sizing combinations, 19 shared stress scenarios and 60 sizing and fill combinations. The same studies appear in Backtest under Calibration & risk. Forecasts use the first qualifying observation per strike. Account returns reflect portfolio selection, whole contracts, rounded fees and skipped opportunities. These retrospective sweeps share a sample and need forward validation.

The dashboard reads the published reports without raw quotes. Rebuild after changing a hashed input.

### Selling before settlement

[Notebook 6, sections 24–28](phase6_independent_validation.html#s24) and Backtest → Exits compare 26 sale rules with holding. Entry dates, strikes, sides and prices stay fixed. Recycled sizing releases proceeds for later entries and changes quantities using the original budgets. The frozen control holds quantities fixed.

Price triggers use the next positive bid before close. Scheduled exits can use the first bid at or after the planned time. Most observations are a day apart. Actual depth and intraday execution remain unknown. S3 probability updates end at T−5. Fees apply at entry and sale. Unfilled contracts settle once. The 60% decline rule led this historical sweep, but no profit improvement survived adjustment across all 78 comparisons.

To reconcile all 81 standard account paths against orders and payouts and export six CSVs, run `python scripts/audit_exits.py exit_study.zip` with the local candle archive.

[Final downside check](phase6_independent_validation.html#s29) extends the relative triggers through a 90% decline. The notebook compares nine settings and settlement under six execution assumptions, then fixes the trigger at 60% across 14 pairs of portfolio settings. In the results, 100 denotes holding. The 10% portfolio limit can change entry timing and eligibility. The 96 adjusted comparisons count each strategy and exit rule once across both exit sweeps. Sizing comparisons are descriptive. Live rules remain unchanged.

## Does earlier film information help predict YES overpricing?

A YES contract that pays $1 above a score of 70 expires worthless at exactly 70. The direct model learns the difference between the quoted YES midpoint and the eventual payout. It predicts this gap using price alone or price and five measures of film coverage from [dated Wikipedia snapshots](data/early/features.json). T21 and T30 mean 21 and 30 days before market close. The trading window remains 14 to 5 days before close.

Each rule starts with $10,000. A2 splits up to 3% of the account across the two NO offers nearest 50¢. The direct rules start with A2, then require a predicted edge of at least 3¢ after estimated fees and the cost of crossing the spread once 20 earlier films have settled. Ridge regression uses a fixed penalty of 20 and scales inputs from training data only. Each training film has equal total weight across days and strikes. The price-only comparison isolates the value of the article features. See the [results and order history](data/early.json).

The [revision audit](data/early/identities.json) identified links to earlier versions of Nosferatu and I Know What You Did Last Summer. The early snapshots use the correct films. Historical A2 and S3-NO results remain frozen for comparison. These are historical tests, with no untouched strategy-level holdout. Market candles do not verify actual fills or review status.

After generating the expanded replay and its overlays, run `python scripts/early_features.py` to collect dated inputs or reuse the saved snapshots. Run `python scripts/early_study.py`, then `python scripts/publish_research.py` and `python scripts/check_phase6.py`. For an offline replay, `python scripts/rebuild_research.py` uses the saved snapshots.

## Can the film forecast improve A2?

The earlier A2 experiment tested three sizing rules. Light, Half and Steps only change order size. S3-NO can choose different strikes and dates because it screens for NO before entry. The [replay](data/overlays.json) includes constant-size controls and an S3-NO refit without film inputs.

The [forecast audit](data/overlay_metrics.json) evaluates the same A2 trades for every model, giving each film equal weight. Training uses earlier settlements. We reused this historical sample to develop rules, so the strategy comparisons remain exploratory. No live order settings changed.

After the daily replay, run `python scripts/overlay_forecasts.py`, `python scripts/run_overlays.py`, `python scripts/publish_research.py` and `python scripts/check_phase6.py` in order. The research rebuild runs these steps automatically.

## Daily S3-Pure reconstruction

Start with the [notebook and strategy key](phase6_independent_validation.html) or the [dashboard](http://127.0.0.1:3000) under OOS Backtest. The [five ledgers](data/dynamic.json) use the first qualifying daily scan from T−14 through T−5, one entry per film and a $10,000 starting balance each. All require 35–92¢ execution prices and a spread no wider than 6¢. We assume sufficient liquidity at the quoted price.

| Key | Contract choice | Per-film risk |
|---|---|---|
| A1 | NO nearest 50¢ | 3% |
| A2 | Up to two nearest NO strikes | 3% shared equally |
| S3-1 | Highest estimated return after fees, either side | 0.15 Kelly, capped at 3% |
| S3-2 | Up to two ranked strikes | 0.15 Kelly per strike, scaled to 3% combined |
| S3-L | Same ranking, leverage stress test | Independent 3% caps, up to 6% combined |

S3 requires at least 3¢ of estimated edge after fees. Historical review checks are unavailable. The [input audit](data/dynamic_inputs.json) documents the proxy and omitted features. The live scanner still requires verified review status. To rerun this study with the local datasets, run `python scripts/dynamic_inputs.py`, `python scripts/run_dynamic.py`, `python scripts/publish_research.py` and `python scripts/check_phase6.py` in order.

### 2026 historical coverage

The five daily strategies use a [separate Kalshi archive](data/backfill/kalshi/README.md). The [earlier ledger](data/backfill/before/dynamic.json) preserves the pre-recovery comparison. The older fixed-horizon experiments and prospective paper cohort retain their original inputs. See [source and festival checks](BECKER.md).

To collect the supplement from scratch, run the scripts in this order with the research environment activated.

1. `python scripts/backfill_kalshi.py`
2. `python scripts/backfill_festivals.py`
3. `python scripts/backfill_production.py`
4. `python scripts/backfill_revisions.py`

Keep the local pre-recovery parquet in `data/backfill/before` for the monthly comparison. The API partition changes with time. Use the saved exports and hashes for an exact replay.

## Size the same NO trades at $10,000

The [Phase 6 report](phase6_independent_validation.html) starts with the original fade. The [first backtest](https://github.com/yuvipaloozie/RT-pred-market-trading/blob/ca0865a/scripts/phase0_analysis.py#L434-L539) divided $1 across a film’s eligible strikes. The midrange rule used 30–70¢ YES midpoints. Phase 3’s blind benchmark picked one midpoint nearest 50¢. The separate Portfolio A from commit `13282a8` picks a NO ask nearest 50¢ in the 35–92¢ range with a 6¢ spread limit. The later S3-Pure model could trade either side. The sizing study keeps A’s contracts and entry times fixed.

Run `python scripts/sizing_study.py` after the veto study and before publishing. The [results](data/sizing.json) compare 3% per film with three cuts based on the model’s disagreement. The flat comparisons use the observed average fraction afterward. They help separate model timing from a smaller risk budget. No change to paper orders.

## Strategy A and the film model at $10,000

Open the [Phase 6 notebook](notebooks/phase6_independent_validation.ipynb), [HTML report](phase6_independent_validation.html) or **OOS Backtest**. The [veto study](data/veto.json) asks whether the film model should skip a trade when it values NO more than 0¢, 10¢, 20¢, 30¢ or 40¢ below the estimated cost including fees. The model cannot switch contracts. A cold start always passes.

With seven days to close, A ended at $14,914.53. The 20¢ filter ended at $12,609.72. It skipped ten winners and two losses. All orders in this simulation filled at the quoted price with a 3% risk ceiling per film. We have no historical evidence that staggered orders could achieve that price. The notebook compares the 20¢ filter with random skips and repeats the comparison after dropping each film in turn. All results reuse historical data.

Run `python scripts/veto_study.py` against the existing point-in-time forecasts, followed by `python scripts/sizing_study.py`, `python scripts/publish_research.py` and `python scripts/check_phase6.py` to refresh and verify the report.

## Earlier four strategies at $10,000 with a 100-contract cap

Open [the comparison](phase6_independent_validation.html) or select **OOS Backtest** on the dashboard. All four accounts consider the same NO contract. A buys it. B needs a 3¢ edge after fees using past market calibration. C and D let the independent film model veto A or B. The earlier Phase 6 research and its registered forward paper study remain separate.

The [decision and trade file](data/variants.json) records all four horizons, vetoes, fills and weekly comparisons. The [film forecasts](data/fundamental_pit.json) include the training cutoff and feature coverage. The replay assumes up to 100 contracts at the quoted price. It does not use order flow as a signal.

## Current research · Phase 6

[Read the before-and-after comparison](PHASE6.md) or open [the latest replay](phase6_independent_validation.html). The [Becker coverage note](BECKER.md) explains which questions trade prints can answer.

The dashboard reads `data/phase6.json` and the separate forward paper report. The $2,500 replay uses simulated liquidity. The forward study uses $1,000 paper accounts. Neither sends real orders. No strategy has cleared the prospective test.

With the local research inputs present, install the package with `python -m pip install -e ".[research,dev]"`. Run `python scripts/rebuild_research.py` for the replay and ML checks. Add `--full` to rebuild the older research from the stored snapshots and publish every notebook. The public checkout omits raw datasets. Preserve the frozen inputs and code during the prospective study.

Start the API with `python scripts/run_api_server.py`. In `dashboard`, run `npm ci` and `npm run dev -- --hostname 127.0.0.1`. Open [the local desk](http://127.0.0.1:3000). Manual scans now update the four-account ledger. The earlier registered study uses `scripts/phase6_forward.py` and a separate database. Run `python scripts/phase6_forward.py report` to refresh that summary without a new scan.

## Earlier research · Phases 0 through 5

The sections below preserve the earlier research record. Their performance claims, model descriptions and capital assumptions have been superseded by Phase 6.

A point-in-time research and trading framework for Rotten Tomatoes (RT) Tomatometer prediction markets on Kalshi and Polymarket. It reconstructs market-implied score distributions from binary strike ladders, models pre-embargo fundamental priors and post-embargo Bayesian updates, and evaluates net-of-fee expected value (EV) under movie-clustered inference.

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C?style=for-the-badge)

![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

![Term structure of pre-embargo YES overpricing on Kalshi Rotten Tomatoes markets](assets/phase0_term_structure.png)

## Background and motivation

Prediction markets are well calibrated in aggregate, yet retail-heavy entertainment markets remain thin enough that institutional desks rarely price them.

- **The behavioral bias:** studios routinely withhold press screenings or delay review embargoes on weak films (*Brown, Camerer & Lovallo, 2012*), while retail takers disproportionately lift YES asks on hyped releases (*Becker, 2025/2026*; *Bürgi, Deng & Whelan, 2025*).
- **The strike ladder:** multiple Kalshi thresholds (`>40%`, `>50%`, ..., `>90%`) on the same movie are comonotonic digital options on one score $S_m \in [0, 100]$, so they resolve together. Integrating the ladder recovers the market-implied survival curve $G_{\text{mkt}}(K) = P(S_m > K)$ and expected score $\mathbb{E}_{\text{mkt}}[S_m] = \int_0^{100} G_{\text{mkt}}(s)\,ds$.
- **The engineering premise:** keep every film credit, Wikimedia pageview series, and market candle strictly point-in-time (`PIT`), cluster all bootstrap inference and risk caps at the movie level, and measure every signal net of historical bid-ask spreads and Kalshi's taker fee $0.07\,p(1-p)$.

```text
[ T - 14d ] --------------------> [ t_0: Embargo Lifts ] --------------------> [ T_settle ]
|         REGIME A (Pre-Embargo)          |          REGIME B (Post-Embargo)          |
|  0 critic reviews exist (k = 0)         |  First 15-40 reviews drop (k > 0)         |
|  Prior: Hype vs. Critic Base Rates      |  Posterior: Early-Review Selection Drift  |
```

## What the system does

1. Pulls finalized Kalshi RT series (`92` films, `1,111` strikes, `70.76M` volume), daily OHLC and bid/ask candles, pre-embargo tick-level `taker_side` order flow (`200` contracts), and Polymarket's closed RT universe (`169` events, giving `210` deduplicated unique films across both venues).
2. Builds a DuckDB and Parquet `PITStore` (`2,323` historical films from 2011 to 2026, `20,444` pre-release Wikimedia daily pageview rows, and `263,340` critic-review trajectory rows) with automated anti-lookahead checks.
3. Benchmarks 10 distributional base-rate models (Ridge Beta, Hierarchical Empirical Bayes, HistGBDT, ExtraTrees, MLP, Quantile GBDT, LightGBM, XGBoost, CatBoost, and a Super-Ensemble) trained chronologically on Empirical-Bayes director, writer, studio, and franchise priors, festival flags, and pre-release Wikimedia pageviews.
4. Combines the base-rate prior with a market-anchored Regime A posterior and a Regime B Beta-Binomial Bayesian updater.
5. Evaluates movie-level equal-risk and Quarter-Kelly sizing across mid, passive maker, and aggressive taker execution using movie-clustered block bootstrapping, leave-top-$K$-winners-out checks, slippage breakeven curves, and comonotonic calibrated null simulations.

## Empirical results

### Phase 0: Kalshi market audit (Apr 2024 to Dec 2026)

| Diagnostic or stress test | Result | Statistical verification |
| :--- | :--- | :--- |
| Term structure (`T-14d` to `T-1d`) | `T-14d`: `-10.1%` bias (`+17.0%` net ROI)<br>`T-7d`: `-6.1%` bias (`+19.6%` net ROI)<br>`T-3d`: `-0.1%` bias (`-1.0%` net ROI) | Movie-clustered `p = 0.000` (`T-14d`), `p = 0.002` (`T-7d`), `p = 0.906` (`T-3d`) |
| Nonlinear implied-score split (`T-7d`, `N=51`) | `Implied < 75%`: `-6.83` pts error, `+38.4%` net ROI<br>`Implied >= 75%`: `+1.87` pts error, `-13.7%` net ROI | `p = 0.007` (error), `p = 0.001` (ROI, `73.3%` overestimated) vs. `p = 0.438` |
| Year-by-year stability (2024 to 2026) | `2024`: `+25.9%`, `2025`: `+15.2%`, `2026`: `+21.2%` | `73%` to `81%` movie win rate each year (raw YES bias compressed from `-8.1%` to `-4.2%` as volume grew 8x) |
| Adversarial stress suite (`5-70c` NO, `T-7d`) | Leave-Top-5-Out: `+10.5%` net ROI<br>Slippage breakeven: `14.87c` extra slip | Comonotonic calibrated null (`1,500` sims): `+19.6%` vs. `-7.1%` (`p = 0.0020`) |
| Tick order flow and cross-venue universe | `57.9%` pre-embargo YES taker share (`200` strikes)<br>`210` unique films (`92` Kalshi + `166` Polymarket, `48` overlap) | Balanced OFI (`+31.5%`) vs. YES-heavy (`+14.8%`): `+16.7 pp` (`p = 0.288`) |

![Nonlinear implied-score split: Kalshi overestimation concentrates strictly in Implied < 75% releases](assets/phase0_nonlinear_split.png)

![Adversarial stress tests: leave-top-K-out, 14.87c slippage breakeven, 1,500-sim comonotonic null, and sizing frontier](assets/phase0_stress_tests.png)

### Phase 1, 2, and 2b: historical corpus (2,323 films) and Base-Rate v2 (`v2_super_stack`)

On 83 out-of-sample Kalshi films without market inputs, the Phase 2b **Base-Rate v2 (`v2_super_stack`)** — a 5-family stack (`0.27 CatBoost + 0.18 Logit-Ridge + 0.30 ExtraTrees + 0.15 XGBoost + 0.10 ElasticNet`) over 75 PIT numeric + 7 categorical features — achieves **`CRPS = 11.05`**, **`r = +0.532`**, **`MAE = 16.37 pts`** (`-1.74 pts` vs. v1, `p = 0.007`), and **Fresh `ROC-AUC = 0.816`** with zero lookahead violations. Standalone metadata still trails Kalshi's `T-7d` implied CDF (`CRPS = 7.05`), so Regime A anchors on the market price and models the residual.

### Phase 3 and 4: S3-Pure dual-sleeve paper trading & Next.js dashboard

Restricting Regime A calibration and trading strictly to non-festival, zero-review pre-embargo films (`S3-Pure`, `5 <= DTE <= 14`, `35–92c`, `edge >= 3c`, `spread <= 6c`) eliminates festival-review contamination (`Holm-4 p = 0.032` at both `T-14d` and `T-7d`). Budget-neutral 2-strike laddering (`S3_PURE_2STRIKE`, `0.15x` Kelly / `3%` per-movie cap split across top 2 EV-ranked strikes) lifts `T-14d` Sharpe to **`2.55`** (`MaxDD 5.39%`, `Calmar 7.40`, `Holm-4 p = 0.036`) and `T-7d` Sharpe to **`2.93`** (`MaxDD 5.81%`, `Calmar 9.34`, `Holm-4 p = 0.012`).

Phase 4 runs `S3_PURE_2STRIKE` (primary) and `S3_PURE_1STRIKE` (shadow) concurrently in `data/paper_ledger.duckdb` with live Rotten Tomatoes critic review-count gating (`rt_live.py`), PIT YouTube trailer logging (`youtube_trailers.py`), automatic Kalshi settlement tracking, a local JSON API (`scripts/run_api_server.py`, port `8010`), and a Next.js 16 dashboard (`dashboard/`, port `3000`).

Under `0.25x` Kelly sizing, the market-anchored Regime A model posts positive Brier Skill Scores in the pre-embargo window at `T-14d` (`BSS +10.0%`, taker `+55.2%`, Sharpe `1.89`) and `T-7d` (`BSS +7.5%`, taker `+38.8%`, Sharpe `1.41`), then turns negative once embargoes lift at `T-5d` (`BSS -4.6%`, taker `-21.8%`).

For Regime B (`k = 15, 25, 40` early reviews), Bayesian shrinkage cuts simulated early-review bias from `+5.07` to `+1.34` points (`CRPS +17.1%`, `p = 0.041` at `k = 15`). Because those trajectories use an empirical arrival generator rather than scraped historical timestamps, Regime B currently serves as a synthetic selection-bias stress test until real RT `creationDate` archives are added.

## Repository structure

```text
RT-pred-market-trading/
├── .github/workflows/ci.yml        # Automated unittest CI on push / PR
├── pyproject.toml                  # Package metadata, optional research/dev deps, ruff/pytest
├── assets/                         # Exported high-DPI charts rendered in this README
├── data/                           # Summary JSONs & PIT store manifest (raw dumps gitignored)
├── literature/                     # 5-paper annotated literature review, BibTeX & open-access PDF
├── dashboard/                      # Next.js 16 + Tailwind v4 + Recharts live paper-trading UI
├── notebooks/
│   ├── phase0_rt_market_audit.ipynb               # 13-plot institutional market & stress-test audit
│   ├── phase1_2_distributional_model.ipynb        # 2,323-film PIT warehouse, 10-model benchmark & Regime A/B
│   ├── phase2b_baserate_v2_research.ipynb         # Base-Rate v2 (v2_super_stack, 75 PIT features, r=+0.532)
│   └── phase3_trading_validation_stress_tests.ipynb # S3-Pure & multi-strike ladder validation suite
├── scripts/                        # Kalshi/Polymarket API collectors, PIT builders, scanner & API runner
├── src/rt_quant/
│   ├── app/                        # api_server.py (local JSON API for paper ledger & OOS research)
│   ├── ingestion/                  # tmdb.py, wikimedia.py, rt_reviews.py, rt_live.py, kalshi_live.py, youtube_trailers.py
│   ├── store/                      # pit_store.py (DuckDB + Parquet anti-lookahead warehouse)
│   ├── features/                   # eb_features.py (Empirical-Bayes career, franchise & hype features)
│   ├── models/                     # cdf.py, prior.py, distributional_gbdt.py, gradient_boosted_priors.py, baserate_v2.py, live_s3.py, updater.py
│   ├── backtest/                   # friction.py, bootstrap.py, metrics.py, kelly.py
│   └── execution/                  # broker.py, paper_ledger.py (DuckDB dual-sleeve ledger), scanner.py
└── tests/
    ├── test_rt_quant.py            # Core friction, CDF monotonicity, bootstrap & risk-cap tests
    ├── test_phase1_2.py            # PIT anti-lookahead, feature engineering & model unit tests
    └── test_phase4.py              # Live Kalshi parser, RT gate, S3-Pure & 2-strike ladder tests
```

## Running tests & live dashboard

```bash
# Run offline tests
PYTHONPATH=src python -m pytest tests -q

# Start the local API
python scripts/run_api_server.py --port 8010

# In another terminal, start the dashboard
cd dashboard && npm ci && npm run dev
```

Full citations, BibTeX entries, official DOIs, and the open-access MPRA working paper PDF for *Bürgi, Deng & Whelan (2025)* are in [literature/README.md](literature/README.md).
