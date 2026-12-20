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

### Phase 1 and 2: historical corpus (2,323 films) and distributional models

On 83 out-of-sample Kalshi films without market inputs, CatBoost (`CRPS = 12.57`, `r = 0.410`), Ridge Beta (`r = 0.421`, `ROC-AUC = 0.770`), and the Super-Ensemble (`CRPS = 12.44`) improve over the earlier 250-film baseline (`CRPS = 14.2`). Standalone metadata still trails Kalshi's `T-7d` implied CDF (`CRPS = 7.05`), so Regime A anchors on the market price and models the residual.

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
├── notebooks/
│   ├── phase0_rt_market_audit.ipynb               # 13-plot institutional market & stress-test audit
│   ├── phase1_2_distributional_model.ipynb        # 2,323-film PIT warehouse, 10-model benchmark & Regime A/B
│   └── phase3_trading_validation_stress_tests.ipynb # Execution & trading validation suite
├── scripts/                        # Kalshi/Polymarket API collectors, PIT builders & notebook runners
├── src/rt_quant/
│   ├── ingestion/                  # tmdb.py, wikimedia.py, rt_reviews.py, polymarket_jb.py, historical_corpus.py
│   ├── store/                      # pit_store.py (DuckDB + Parquet anti-lookahead warehouse)
│   ├── features/                   # eb_features.py (Empirical-Bayes career, franchise & hype features)
│   ├── models/                     # cdf.py, prior.py, distributional_gbdt.py, gradient_boosted_priors.py, updater.py
│   ├── backtest/                   # friction.py, bootstrap.py, metrics.py, kelly.py
│   └── execution/                  # broker.py (BrokerInterface + PaperBroker with per-movie risk caps)
└── tests/
    ├── test_rt_quant.py            # Core friction, CDF monotonicity, bootstrap & risk-cap tests
    └── test_phase1_2.py            # PIT anti-lookahead, feature engineering & model unit tests
```

## Running tests

```bash
# Run the full unit test suite (20 tests: friction, CDF monotonicity, PIT anti-lookahead, risk caps)
PYTHONPATH=src python -m unittest discover -s tests -v
```

Full citations, BibTeX entries, official DOIs, and the open-access MPRA working paper PDF for *Bürgi, Deng & Whelan (2025)* are in [literature/README.md](literature/README.md).
