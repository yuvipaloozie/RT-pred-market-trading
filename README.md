# Rotten Tomatoes Prediction Market Quant Strategy

A point-in-time quantitative research and trading framework for **Rotten Tomatoes (RT) Tomatometer prediction markets** on Kalshi and Polymarket. Reconstructs market-implied score distributions from binary strike ladders, models pre-embargo fundamental priors and post-embargo Bayesian updates, and evaluates net-of-fee Expected Value (EV) under movie-clustered inference.

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost%20%7C%20LightGBM-Distributional-00C805?style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C?style=for-the-badge)

![CI](https://github.com/yuvipaloozie/RT-pred-market-trading/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

![Term structure of pre-embargo YES overpricing on Kalshi Rotten Tomatoes markets](assets/phase0_term_structure.png)

---

## Background and Motivation

Prediction markets are macro-calibrated in aggregate, yet remain micro-inefficient in retail-dominated entertainment verticals where capacity constraints deter institutional desks.

* **The behavioral mechanism:** Studios routinely withhold press screenings or hold review embargoes on weak films (*Brown, Camerer & Lovallo, 2012*), while retail takers disproportionately lift affirmative YES asks on hyped releases (*Becker, 2025/2026*; *Bürgi, Deng & Whelan, 2025*).
* **The structural framing:** Multiple Kalshi thresholds (`>40%`, `>50%`, …, `>90%`) on the same film are **comonotonic digital options** on one latent scalar $S_m \in [0, 100]$, not independent bets. Integrating the strike ladder recovers the **market-implied survival curve** $G_{\text{mkt}}(K) = P(S_m > K)$ and expected score $\mathbb{E}_{\text{mkt}}[S_m] = \int_0^{100} G_{\text{mkt}}(s)\,ds$.
* **The engineering premise:** Enforce strict point-in-time (`PIT`) hygiene across all film credits, Wikimedia pre-release attention, and market candles; cluster all bootstrap inference and risk caps at the **movie level**; and evaluate every signal net of empirical bid-ask spreads and Kalshi's taker fee $0.07\,p(1-p)$.

```text
[ T - 14d ] --------------------> [ t_0: Embargo Lifts ] --------------------> [ T_settle ]
|         REGIME A (Pre-Embargo)          |          REGIME B (Post-Embargo)          |
|  0 critic reviews exist (k = 0)         |  First 15–40 reviews drop (k > 0)         |
|  Prior: Hype vs. Critic Base Rates      |  Posterior: Early-Review Selection Drift  |
```

---

## What the System Does

1. **Market Ingestion & Implied-CDF Extraction (`Phase 0`):** Pulls finalized Kalshi RT series (`92` films, `1,111` strikes, `70.76M` volume), daily OHLC + bid/ask candles, pre-embargo tick-level `taker_side` order flow (`200` contracts), and Polymarket's closed RT universe (`169` events → **`210` deduplicated unique films** across both exchanges).
2. **Point-in-Time Film Warehouse (`Phase 1`):** Builds a DuckDB + Parquet `PITStore` (`2,323` historical films from `2011–2026`, `20,444` strictly pre-release Wikimedia daily pageview rows, and `263,340` critic-review trajectory rows) with automated anti-lookahead assertions.
3. **Distributional Modeling (`Phase 1–2`):** Benchmarks **10 distributional base-rate models** (Ridge Beta, Hierarchical Empirical Bayes, HistGBDT, ExtraTrees, MLP, Quantile GBDT, LightGBM, XGBoost, CatBoost, Super-Ensemble) trained chronologically on Empirical-Bayes director/writer/studio/franchise priors, festival flags, and pre-release Wikimedia hype, then combines them with a **Market-Anchored Regime A Posterior** and a **Regime B Beta-Binomial Bayesian Updater**.
4. **Fractional-Kelly Backtesting & Stress Testing (`Phase 3`):** Evaluates movie-level equal-risk and Quarter-Kelly execution across **Gross Mid**, **Passive Maker**, and **Aggressive Taker** regimes with movie-clustered block bootstrapping, leave-top-$K$-winners-out tests, slippage breakeven curves, and comonotonic calibrated null simulations.

---

## Key Empirical Results

### Phase 0 — Market-Side Institutional Audit (Kalshi Live Data, Apr 2024 – Dec 2026)

| Diagnostic / Stress Test | Result | Statistical Verification |
| :--- | :--- | :--- |
| **7-Horizon Term Structure (`T-14d → T-1d`)** | `T-14d`: `-10.1%` bias (`+17.0%` net ROI)<br>`T-7d`: `-6.1%` bias (`+19.6%` net ROI)<br>`T-3d`: `-0.1%` bias (`-1.0%` net ROI) | Movie-clustered `p = 0.000` (`T-14d`), `p = 0.002` (`T-7d`), `p = 0.906` (`T-3d`) |
| **Nonlinear Implied-Score Split (`T-7d`, `N=51`)** | **`Implied < 75%`:** `-6.83` pts err · **`+38.4%`** net ROI<br>**`Implied >= 75%`:** `+1.87` pts err · `-13.7%` net ROI | **`p = 0.007`** (err), **`p = 0.001`** (ROI, `73.3%` overest.) vs. `p = 0.438` |
| **Year-by-Year Stability (`2024–2026`)** | `2024`: `+25.9%` · `2025`: `+15.2%` · `2026`: `+21.2%` | `73%–81%` movie win rate every year *(note: raw YES bias compressed `-8.1% → -4.2%` as vol grew 8×)* |
| **Adversarial Stress Suite (`5–70¢` NO, `T-7d`)** | Leave-Top-5-Out: **`+10.5%`** net ROI<br>Slippage Breakeven: **`14.87¢`** extra slip | Comonotonic Calibrated Null (`1,500` sims): **`+19.6%` vs. `-7.1%` (`p = 0.0020`)** |
| **Tick-Level Order Flow & Cross-Venue** | **`57.9%`** pre-embargo YES taker share (`200` strikes)<br>**`210`** unique films (`92` Kalshi + `166` Poly − `48` overlap) | Balanced OFI (`+31.5%`) vs. YES-Heavy (`+14.8%`): `+16.7 pp` (`p = 0.288`) |

![Nonlinear implied-score split: Kalshi overestimation concentrates strictly in Implied < 75% releases](assets/phase0_nonlinear_split.png)

![Adversarial stress tests: leave-top-K-out, 14.87c slippage breakeven, 1,500-sim comonotonic null, and sizing frontier](assets/phase0_stress_tests.png)

### Phase 1–2 — Scaled PIT Corpus (`2,323` Films) & Distributional Models

* **Pure Base-Rate Models (No Market Input, `83` OOS Kalshi Films):** CatBoost (`CRPS = 12.57`, `r = 0.410`), Ridge Beta (`r = 0.421`, `ROC-AUC = 0.770`), and Super-Ensemble (`CRPS = 12.44`) substantially outperform the 250-film baseline (`CRPS = 14.2`), though standalone metadata cannot beat Kalshi's `T-7d` crowd CDF (`CRPS = 7.05`)—validating a **market-anchored residual architecture**.
* **Market-Anchored Regime A (`0.25x` Kelly):** Positive Brier Skill Score across pre-embargo horizons—**`T-14d` (`BSS +10.0%`, Taker `+55.2%`, Sharpe `1.89`)**, **`T-7d` (`BSS +7.5%`, Taker `+38.8%`, Sharpe `1.41`)**—and negative once embargoes lift at `T-5d` (`BSS -4.6%`, Taker `-21.8%`).
* **Regime B Synthetic Selection-Bias Stress Test:** Under empirically calibrated early-review trajectories (`k = 15, 25, 40`), Bayesian shrinkage reduces early bias from `+5.07` → `+1.34` pts (`CRPS +17.1%`, `p = 0.041` at `k = 15`)—flagged for de-circularization against live scraped RT `creationDate` timestamps in future work.

---

## Repository Structure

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

---

## Quickstart & Testing

```bash
# Run the full unit test suite (20 tests: friction, CDF monotonicity, PIT anti-lookahead, risk caps)
PYTHONPATH=src python -m unittest discover -s tests -v
```

For full academic citations (BibTeX, official DOIs, and the open-access MPRA working paper PDF for *Bürgi, Deng & Whelan, 2025*), see [literature/README.md](literature/README.md).
