# Rotten Tomatoes Prediction Market Quant Strategy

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
# Run the full unit test suite (28 tests)
PYTHONPATH=src python -m unittest discover -s tests -v

# Run a live Kalshi scan + start API (port 8010) and Next.js dashboard (port 3000)
python scripts/run_paper_scanner.py
python scripts/run_api_server.py --port 8010
cd dashboard && npm run dev
```

Full citations, BibTeX entries, official DOIs, and the open-access MPRA working paper PDF for *Bürgi, Deng & Whelan (2025)* are in [literature/README.md](literature/README.md).
