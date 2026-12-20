# RT-pred-market-trading

A quantitative research and trading framework for **Rotten Tomatoes (RT) Tomatometer prediction markets** on Kalshi and Polymarket.

Rather than treating RT score thresholds (`>50%`, `>60%`, `>70%`, `>80%`) as isolated binary bets, this project models each movie's final score $S_m \in [0, 100]$ as a full predictive distribution $\hat{F}_m(s)$, extracts the **market-implied CDF** $F^{\text{mkt}}_m(s)$ from exchange strike ladders, and evaluates out-of-sample Expected Value (EV) net of empirical bid-ask spreads and exchange fees.

---

## Core Thesis: Two-Stage Probabilistic Regimes

```text
[ T - 14d ] --------------------> [ t_0: Embargo Lifts ] --------------------> [ T_settle ]
|         REGIME A (Pre-Embargo)          |          REGIME B (Post-Embargo)          |
|  0 critic reviews exist (k = 0)         |  First 15–50 reviews drop (k > 0)         |
|  Prior: Hype vs. Critic Base Rates      |  Posterior: Early-Review Selection Drift  |
```

1. **Regime A — Pre-Embargo Prior ($k = 0$):** Retail traders price fan/franchise hype while underweighting critic base rates (director/writer/studio Empirical-Bayes priors, genre, release window, embargo timing).
2. **Regime B — Post-Embargo Sequential Updater ($k > 0$):** Early reviews come disproportionately from festivals and studio-selected press; traders anchor to noisy early scores instead of shrinking toward the prior.

---

## Phase 0 Empirical Audit (Live Kalshi Data: Apr 2024 – Dec 2026)

Evaluated across **92 finalized movies/shows** (`1,111` strike contracts, `70.76M` contracts traded, median bid-ask spread `3.0¢`) using **movie-clustered block bootstrapping** (2,000 resamples of entire movies to respect comonotonic strike ladders):

| Diagnostic / Strategy | Finding | Movie-Clustered Significance |
| :--- | :--- | :--- |
| **T-7d Calibration Bias (`Y - P`)** | **`-6.06%`** (`α = -0.92`, `β = 1.58`) | 95% CI `[-9.88%, -2.13%]`, **`p = 0.001`** |
| **T-3d Calibration Bias (`Y - P`)** | `-0.12%` (bias disappears post-embargo) | `p = 0.917` |
| **T-7d Market-Implied Score Error** | **`-3.25` RT pts** (`Actual - Implied`) | `t = -2.04`, **`p = 0.041`** (`0/176` mono violations) |
| **T-7d → T-1d Price Drift** | **`-4.95%`** downward drift | **`p = 0.012`** (martingale violation) |
| **Fade ≥+12¢ Up-Spike (Buy NO)** | **`+10.2¢` Mid** / **`+2.5¢` Net Taker** | **`p = 0.009`** (hype mean-reverts) |
| **Fade ≤-12¢ Down-Spike (Buy YES)** | `-6.7¢` Mid / `-11.7¢` Net Taker | `p = 0.052` (crashes are informed) |
| **S2: Fade Longshot YES (`5–30¢`, T-7d)** | `+13.4%` Mid / **`+9.4%` Net Taker** | **`p = 0.009`** (48 movies, `$1`/movie) |
| **S3: Fade Mid-Range YES (`30–70¢`, T-7d)** | `+50.9%` Mid / **`+31.0%` Net Taker** | **`p = 0.046`** (45 movies, `$1`/movie) |
| **Pre-Embargo Taker Skew (Tick OFI)** | **`57.9%` YES taker share** (`+31.5%` ROI on Balanced flow) | `200` contracts / `78` movies (Optimism Tax + VPIN toxicity) |
| **Cross-Venue Universe (Kalshi + Polymarket)** | **`261` resolved movie-events** (`92` Kalshi + `169` Polymarket) | `$13.15M` Polymarket vol; majority of `>=60`–`>=90` strikes resolve NO |

See [phase0_rt_market_audit.ipynb](phase0_rt_market_audit.ipynb) for the full 12-plot institutional audit and [literature/README.md](literature/README.md) for the 5-paper research foundation.

---

## Repository Architecture

```text
RT-pred-market-trading/
├── pyproject.toml                  # Installable package + ruff/pytest config
├── .github/workflows/ci.yml        # Automated unit tests
├── data/                           # Phase 0 summary JSON (raw API dumps gitignored)
├── notebooks/
│   └── phase0_rt_market_audit.ipynb
├── scripts/                        # Kalshi API collectors & tearsheet builder
├── src/rt_quant/
│   ├── backtest/                   # friction.py, bootstrap.py
│   ├── models/                     # cdf.py (+ Phase 1 prior.py, Phase 2 updater.py)
│   ├── execution/                  # broker.py (BrokerInterface + PaperBroker)
│   ├── ingestion/                  # Phase 1 PIT collectors (TMDB, RT reviews, Wikimedia)
│   ├── store/                      # DuckDB + Parquet PIT store
│   ├── features/                   # Empirical-Bayes career & hype features
│   └── app/                        # Minimalist live CDF & paper-trading tearsheet
└── tests/
    └── test_rt_quant.py
```

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
