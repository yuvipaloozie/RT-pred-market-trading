# Rotten Tomatoes prediction markets

Do buyers pay too much for YES before critics weigh in? This project tests that question on Kalshi movie markets, then tracks three paper portfolios on new observations.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-E87500?style=for-the-badge)
![DuckDB](https://img.shields.io/badge/DuckDB-191919?style=for-the-badge&logo=duckdb&logoColor=FFEF00)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
[![CI](https://img.shields.io/github/actions/workflow/status/yuvipaloozie/RT-pred-market-trading/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/yuvipaloozie/RT-pred-market-trading/actions/workflows/ci.yml)

[Performance](#performance) · [Stress tests](#stress-tests) · [Paper portfolios](#paper-portfolios) · [Seven notebooks](#seven-notebooks) · [Run locally](#run-locally)

**The simple NO rule earned the most in the hold-to-settlement test.** A2 turned $10,000 into $15,886.91 after fees. The model traded fewer films and reduced drawdown. Adding a stop and increasing model-based sizing changed the ranking. The paper study tests whether that result holds on new films.

## Performance

**March 25, 2024 to December 7, 2026** · 118 eligible films · $10,000 per strategy · Simulated full fills · Hold to settlement

| Metric | A2 | S3-NO | S3-2 |
|---|---:|---:|---:|
| Entry rule | NO nearest 50¢ | Model, NO only | Model, either side |
| Films traded / orders | 108 / 176 | 89 / 138 | 91 / 143 |
| Profitable films | 70 of 108 | 61 of 89 | 60 of 91 |
| Fees | $1,077.33 | $717.68 | $705.48 |
| **Net profit** | **$5,886.91** | **$4,187.70** | **$3,069.02** |
| Total return | 58.87% | 41.88% | 30.69% |
| Annualized growth | 18.66% | 13.80% | 10.40% |
| Annualized volatility | 15.14% | 11.71% | 11.90% |
| Sharpe, daily / weekly | 1.21 / 1.22 | 1.16 / 1.13 | 0.89 / 0.86 |
| Sortino / Calmar | 1.95 / 1.39 | 1.87 / 1.17 | 1.39 / 0.59 |
| Maximum drawdown | 13.42% | 11.80% | 17.65% |
| Net per eligible film, including skips | $49.89 | $35.49 | $26.01 |

![Historical account balances and drawdowns for the three settlement strategies](assets/tear_calendar.png)

**How to read the numbers.** A contract on a score above 70% pays YES at 71% and NO at 70%. A 60¢ NO purchase earns 40¢ if it wins and loses 60¢ otherwise, before fees. Each threshold is a strike. Two strikes on one film depend on the same score, so the win count combines them.

A2 splits 3% of equity across up to two strikes. The historical S3 rules use 15% of the Kelly stake, capped at 3% per film. Kelly sizes a trade from its forecast odds and payout. Both S3 rules require at least 3¢ of estimated profit per contract after fees. Allowing YES changed five films and reduced net profit by $1,118.68. Only nine YES orders qualified.

[Daily marks](data/daily_marks.json) use the last valid midpoint at UTC day-end, carry stale quotes and fall back to entry price when needed. Annualized Sharpe includes idle days. Valuing A2 at the bid lowers its daily Sharpe to 1.16 before sale fees. [Film-level results](data/tearsheets.json) count each film once.

## Stress tests

| What could explain A2's result? | What the replay found |
|---|---|
| Favorable fills | Return fell from 58.87% to 40.09% with 2¢ of slippage and to 11.55% with 2¢ plus a 100-contract limit. |
| A few big wins | Removing the five best films left 28.67% total return. This test uses hindsight. |
| A narrow price window | Restricting entry to 40–85¢ left 32.34%. At 45–75¢ it fell to 14.26%. |
| Strike selection | Randomizing strikes while preserving dates, sides and budgets gave a mean $3,611 profit. Only 68 films allowed a different selection. |
| More listings later | 2026 contributed $4,501.51 of A2's profit. After adjusting for time, busy periods earned $1.53 less per eligible film, with a 95% interval from −$134 to +$132. |

**Uncertainty remains material.** Resampling 28-day groups gave A2 a 95% interval of $8.32 to $89.79 per eligible film. A separate sign-flip test gave an adjusted p-value of 0.102 across three strategies. The strike shuffle tests a different question and uses fixed budgets. Neither test covers every strategy tried during development.

[Shared stress tests](data/common_stress.json) · [Market frequency](data/edge_frequency.json) · [Forecast calibration](data/side_calibration.json) · [Earlier shuffle tests](FOUR_STRESS.md)

## Paper portfolios

The three accounts below each start with $10,000. **The figures in this table are historical simulations of the selected rules.** Live paper balances start separately and change only when the scanner runs.

| Paper account | Entry and exit | Replay return | Daily Sharpe | Max drawdown |
|---|---|---:|---:|---:|
| 🟢 A2 Control | Fixed 3% film budget, hold to settlement | 58.87% | 1.21 | 13.42% |
| 🔵 A2 Protected | Same entry, 60% loss trigger per strike | 72.45% | 1.57 | 10.33% |
| 🟣 S3-NO Protected | NO only, half Kelly, 3% film cap, same trigger | 74.44% | 1.82 | 9.34% |

**What changed?** At half Kelly, holding S3-NO to settlement returned 54.23%. The 60% trigger raised that replay to 74.44%. The protected model finished only $199.70 ahead of protected A2. That comparison changes both selection and sizing, so it cannot isolate the model's contribution. [Matched sizing and stops](data/stop_caps.json) · [Exit tests](data/exit_study.json) · [Stop sensitivity](data/final_stops.json)

- **Entry.** Take the first eligible scan 14 to 5 days before close. Require a 35–92¢ NO ask, spread of at most 6¢, zero verified critic reviews and no known festival flag. Skip a move of eight or more implied score points since the first in-window scan. Enter once per film per account, with no borrowing.
- **Exit.** A positive bid at or below 40% of entry triggers a stop. Sell on the next distinct scan with a later positive bid before close. A 50¢ entry triggers at 20¢, but the sale can be lower. There is no profit target. Unsold contracts await settlement.
- **Execution.** The simulator assumes full fills. The ledger flags orders larger than the displayed quote. A later quote cannot prove a prior fill. Historical review counts and available depth are incomplete. The live scanner checks reviews separately.

## Seven notebooks

Each title opens the executed notebook. Download the HTML files together with the [reader's guide](research_guide.html) for local browsing.

| Phase | Question and finding | Report |
|---|---|---|
| [0 · Market audit](notebooks/phase0_rt_market_audit.ipynb) | Did YES win as often as prices implied? The gap was −12.19 percentage points at 14 days and −1.75 at five days. The film samples differ. | [HTML](phase0_rt_market_audit.html) |
| [0.5 · Other markets](notebooks/phase0_5_cross_vertical_screener.ipynb) | Earnings mentions showed a large pricing gap, but 21 events covered just eight weeks. | [HTML](phase0_5_cross_vertical_screener.html) |
| [0.5b · Trading costs](notebooks/phase0_5b_companion_verticals_eda.ipynb) | After fees and an extra cent, the earnings estimate stayed positive. Media mentions had only three weeks of evidence. | [HTML](phase0_5b_companion_verticals_eda.html) |
| [1–2 · Score distributions](notebooks/phase1_2_distributional_model.ipynb) | The combined film and market forecast came closest to market accuracy. Its uncertainty interval allowed either to win. | [HTML](phase1_2_distributional_model.html) |
| [2b · Film base rate](notebooks/phase2b_baserate_v2_research.ipynb) | Version 2 lowered average absolute score error by 1.74 points across 83 films. Better scores changed few trading decisions. | [HTML](phase2b_baserate_v2_research.html) |
| [3 · Trading validation](notebooks/phase3_trading_validation_stress_tests.ipynb) | Adding film inputs to calibrated prices showed no clear forecast improvement. Timing, trade selection and sizing affected returns. | [HTML](phase3_trading_validation_stress_tests.html) |
| [6 · Independent validation](notebooks/phase6_independent_validation.ipynb) | Rebuilt dated inputs, replayed cash and settlements, and tested both sides, vetoes, sizing, liquidity and exits. A2 remains the control. | [HTML](phase6_independent_validation.html) |

Phases 4 and 5 built the scanner, dashboard and execution checks. The historical sample informed strategy selection. Only new observations can evaluate the frozen rules prospectively.

<details>
<summary><strong>Data, model timing and reproducibility</strong></summary>

The [Kalshi backfill](data/backfill/kalshi/README.md) expanded 2026 coverage. The [source review](BECKER.md) explains the Becker comparison. The [input audit](data/dynamic_inputs.json) records omitted features and historical timing proxies.

The [early forecast experiment](data/early.json) used Wikipedia revisions from 30 and 21 days before close. The first 20 films followed A2. Later forecasts used prior settlements only, with equal training weight per film. A price-only correction beat the richer inputs on Brier score and log loss in that test. The live S3 model uses separate frozen training inputs.

The public checkout includes reports, figures and test fixtures. Raw archives, local ledgers and some training inputs stay local. S3 abstains if its required archive is missing. With the original snapshots, run `python scripts/rebuild_research.py --full` and `python scripts/check_phase6.py` in a separate research checkout.

[Audit](AUDIT.md) · [Phase 6 methods](PHASE6.md) · [Data](data/README.md) · [Scripts](scripts/README.md) · [Literature](literature/README.md)

</details>

## Run locally

Use Python 3.12 and Node.js 24, matching CI. Start the API from the repository root.

```sh
python -m pip install -e ".[research,dev]"
python -m pytest tests -q
python scripts/run_api_server.py --port 8010
```

Start Next.js in a second terminal.

```sh
cd dashboard
npm ci
npm run dev -- --hostname 127.0.0.1
```

Open the [dashboard](http://127.0.0.1:3000). **Scan Kalshi** records new paper observations. Scans are manual. Missed dates stay empty. No exchange credentials or real orders are involved.

<details>
<summary><strong>Scanner commands and storage</strong></summary>

Use `python scripts/three_scanner.py report` to read the ledger. Replace `report` with `preview` for a dry run, `scan` to record a scan, or `daily` to skip an already scanned UTC date. The API exposes `GET /api/prospective` and `POST /api/prospective/scan`.

Back up `data/prospective_paper.sqlite3` locally. The earlier four-account ledger is separate at `data/four_paper.sqlite3` and available through `GET /api/four`.

</details>
