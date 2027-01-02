# Rotten Tomatoes prediction markets

Do Kalshi traders overpay for YES before critics weigh in? Four $10,000 paper accounts test how model selection, stops and position size affect returns from buying NO.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-E87500?style=for-the-badge)
![DuckDB](https://img.shields.io/badge/DuckDB-191919?style=for-the-badge&logo=duckdb&logoColor=FFEF00)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
[![CI](https://img.shields.io/github/actions/workflow/status/yuvipaloozie/RT-pred-market-trading/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/yuvipaloozie/RT-pred-market-trading/actions/workflows/ci.yml)

[Dashboard](http://127.0.0.1:3000) · [Notebooks](#research-pipelines) · [Original three · CSV](data/paper_rules_replay.csv) · [S3-NO sizing · JSON](data/protected_sizing.json) · [Setup](#run-locally)

## Paper strategy tearsheet

**Historical simulation · March 25, 2024 to December 7, 2026 · $10,000 each · 118 eligible films**

The [timing audit](research_guide.html#timing-audit) refit the historical model. The paper accounts retain their original calibration. Among the original three at 100 contracts per entry, A2 Protected led with a 17.13% return.

| Metric | 🟢 A2 Control | 🔵 A2 Protected | 🟣 S3-NO Protected | 🟠 S3-NO Protected 6% |
|---|---:|---:|---:| ---: |
| Entry | NO nearest 50¢ | Same as control | Model-ranked NO | Model-ranked NO |
| Sizing | Fixed 3% | Fixed 3% | Half Kelly, 3% cap | Half Kelly, 6% cap |
| Exit | Settlement | 60% loss trigger | 60% loss trigger | 60% loss trigger |
| **Ending equity** | **$15,886.91** | **$17,244.53** | **$17,443.64** | **$27,248.25** |
| Net profit | $5,886.91 | $7,244.53 | $7,443.64 | $17,248.25 |
| Total return | 58.87% | 72.45% | 74.44% | 172.48% |
| Annualized growth | 18.66% | 22.32% | 22.84% | 44.86% |
| Annualized volatility | 15.14% | 13.44% | 11.70% | 22.58% |
| Sharpe, daily / weekly | 1.21 / 1.22 | 1.57 / 1.53 | 1.82 / 1.64 | 1.75 / 1.62 |
| Sortino / Calmar | 1.95 / 1.39 | 2.59 / 2.16 | 3.21 / 2.44 | 3.08 / 2.56 |
| Maximum drawdown | 13.42% | 10.33% | 9.34% | 17.52% |
| Films / entry orders | 108 / 176 | 108 / 176 | 89 / 138 | 89 / 138 |
| Early sales | 0 | 51 | 34 | 34 |

![Historical daily equity and drawdown for A2 Control, A2 Protected and both S3-NO caps](assets/paper_rules_replay.png)

A2’s stop added **$1,357.62** over holding. S3-NO at 3% earned another **$199.11** over A2 Protected. Raising the cap to 6% kept the same 138 entries. Peak exposure rose from 16.57% to 33.35% and drawdown nearly doubled. Larger orders assume full fills.

### ML selection vs half Kelly at 3%

| Historical replay · same 60% stop | Net profit | Change | Sharpe |
|---|---:|---:|---:|
| A2 Protected · fixed 3% | $7,244.53 | Baseline | 1.566 |
| S3-NO Fixed · same budget, model picks | $7,460.68 | +$216.15 | 1.818 |
| S3-NO Protected · same picks, half Kelly | $7,443.64 | −$17.04 | 1.816 |

S3-NO Fixed is a backtest only. Skipping 19 films saved $138.66. Shared films added $77.49, including timing and compounding. Half Kelly changed 11 of 138 order sizes. The 95% block-bootstrap interval for selection and timing spans **−$2,665 to +$2,949**, so the advantage remains uncertain. [Results](dashboard/src/lib/mlAttribution.json) · [Replay](scripts/ml_attribution.py)

## Trading rules

- **Entry.** First eligible scan 14 to 5 days before close. Buy up to two NO strikes at 35–92¢ with a spread of at most 6¢. The two strikes share one film budget, capped at 3% of realized equity for the original accounts and 6% for the fourth. S3-NO requires at least 3¢ of estimated edge after fees.
- **Exit.** A 50¢ purchase triggers protection at a positive bid of 20¢ or less. Sell at the next positive bid on a later scan before close. Losses can exceed 60%. Otherwise hold to settlement.
- **Execution.** The replay includes fees, reinvests proceeds and assumes full fills. Daily midpoint marks include idle days. The paper ledger flags orders above quoted size.

<details>
<summary><strong>Stress tests and limitations</strong></summary>

A2 Control returned 40.09% with 2¢ slippage, 11.55% with that slippage and a 100-contract limit, and 28.67% after removing its five best films. Its adjusted sign-flip p-value was 0.102. More listings did not clearly improve profit per opportunity after adjusting for time.

Historical review counts and available depth are incomplete. The live scanner requires zero verified critic reviews, excludes known festivals and skips moves of eight or more implied score points from the first in-window scan. The historical sample informed rule selection. Only future observations test those choices prospectively.

[Matched replays](data/stop_caps.json) · [Stop sensitivity](data/final_stops.json) · [Stress and shuffles](data/common_stress.json) · [Market frequency](data/edge_frequency.json) · [Earlier two-sided comparison](data/tearsheets.json)

</details>

## Research pipelines

[Notebook index](notebooks/README.md) · [HTML reading guide](research_guide.html) · [Notebook style guide](notebooks/STYLE_GUIDE.md)

| Pipeline | Reading order | Status |
|---|---|---|
| [Shared EDA](notebooks/00_shared_eda/eda_01_market_screen.ipynb) | EDA-01 → EDA-02 | Cross-market screening |
| [Rotten Tomatoes](notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb) | RT-01 → RT-05 | Paper trading |
| [Mentions](notebooks/02_mentions/00_submarket_eda/em_01_market_inventory.ipynb) | EM-01 → EM-02 → [MN-01](notebooks/02_mentions/01_combined_research/mn_01_market_audit.ipynb) → MN-05 | [Research only, all 2,332 planned histories collected](combined/README.md) |

<details><summary>Findings from the original seven studies</summary>

| Executed notebook | Main finding |
|---|---|
| [0 · Market audit](notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb) | YES won 12.19 percentage points less often than prices implied at 14 days. The gap narrowed near close across different samples. |
| [0.5 · Other markets](notebooks/00_shared_eda/eda_01_market_screen.ipynb) | Earnings mentions showed a large gap across just eight weeks. |
| [0.5b · Costs](notebooks/00_shared_eda/eda_02_trading_costs.ipynb) | The earnings estimate stayed positive after fees and 1¢ slippage. |
| [1–2 · Score forecasts](notebooks/01_rotten_tomatoes/rt_02_score_forecasts.ipynb) | Combining film and market data came closest to market accuracy. |
| [2b · Base rates](notebooks/01_rotten_tomatoes/rt_03_base_rates.ipynb) | The improved model cut absolute score error by 1.74 points but changed few trades. |
| [3 · Validation](notebooks/01_rotten_tomatoes/rt_04_trading_tests.ipynb) | Film features showed no clear forecast gain over calibrated prices. |
| [6 · Portfolio replay](notebooks/01_rotten_tomatoes/rt_05_independent_validation.ipynb) | A2 led the original settlement test. Sizing and stops changed the ranking. |

</details>

[Data sources](data/README.md) · [Backfill](BECKER.md) · [Methods](PHASE6.md) · [Literature](literature/README.md)

## Run locally

Use Python 3.12 and Node.js 24. Start the API from the repository root.

```sh
python -m pip install -e ".[research,dev]"
python -m pytest tests -q
python scripts/run_api_server.py --port 8010
```

In a second terminal, run `cd dashboard && npm ci && npm run dev`. Open the [dashboard](http://127.0.0.1:3000) and select **Scan Kalshi** to record a paper scan. The 6% account starts with $10,000 cash and no inherited trades. Compare the accounts from their first shared scan. Scans are manual. No real orders are sent.

<details>
<summary><strong>Research inputs and local storage</strong></summary>

The repository includes reports and test fixtures. Raw archives and paper ledgers stay local. S3 abstains without its frozen training data. Back up `data/prospective_paper.sqlite3` separately.

With the original research snapshots, run `python scripts/paper_rules_chart.py` to regenerate the chart, original three-account CSV and sizing JSON. See the [scripts guide](scripts/README.md) for the wider pipeline.

</details>
