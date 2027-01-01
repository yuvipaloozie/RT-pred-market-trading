# Research notebooks

[Open the HTML reading guide](../research_guide.html) · [Notebook style guide](STYLE_GUIDE.md) · [Project overview](../README.md)

Start with **EDA-01** and **EDA-02** to compare markets. Then choose a strategy. Each series starts at 01. The last column gives the original phase or the preceding notebook.

## Shared EDA

Which markets show a pricing gap, and can a buyer cover trading costs?

| ID | Notebook | Report | Original phase |
|---|---|---|---|
| EDA-01 | [Cross-market screen](00_shared_eda/eda_01_market_screen.ipynb) | [HTML](00_shared_eda/eda_01_market_screen.html) | 0.5 |
| EDA-02 | [Trading costs by market](00_shared_eda/eda_02_trading_costs.ipynb) | [HTML](00_shared_eda/eda_02_trading_costs.html) | 0.5b |

## 01 · Rotten Tomatoes

Paper trading. The film audit prompted the shared screen. RT-05 contains the independent validation.

| ID | Notebook | Report | Original phase |
|---|---|---|---|
| RT-01 | [Film market audit](01_rotten_tomatoes/rt_01_market_audit.ipynb) | [HTML](01_rotten_tomatoes/rt_01_market_audit.html) | 0 |
| RT-02 | [Score forecasts](01_rotten_tomatoes/rt_02_score_forecasts.ipynb) | [HTML](01_rotten_tomatoes/rt_02_score_forecasts.html) | 1–2 |
| RT-03 | [Film base rates](01_rotten_tomatoes/rt_03_base_rates.ipynb) | [HTML](01_rotten_tomatoes/rt_03_base_rates.html) | 2b |
| RT-04 | [Trading and stress tests](01_rotten_tomatoes/rt_04_trading_tests.ipynb) | [HTML](01_rotten_tomatoes/rt_04_trading_tests.html) | 3 |
| RT-05 | [Independent validation](01_rotten_tomatoes/rt_05_independent_validation.ipynb) | [HTML](01_rotten_tomatoes/rt_05_independent_validation.html) | 6 |

## 02 · Mentions

Follow EM-01 and EM-02 into MN-01 through MN-05. Both stages belong to the same research strategy.

### 00 · Submarket EDA

Research only. These studies cover entertainment broadcasts. Continue to MN-01 for earnings and the comparison across domains.

| ID | Notebook | Report | Original phase |
|---|---|---|---|
| EM-01 | [Market inventory](02_mentions/00_submarket_eda/em_01_market_inventory.ipynb) | [HTML](02_mentions/00_submarket_eda/em_01_market_inventory.html) | M0 |
| EM-02 | [Pricing and execution](02_mentions/00_submarket_eda/em_02_pricing_and_execution.ipynb) | [HTML](02_mentions/00_submarket_eda/em_02_pricing_and_execution.html) | M0.5 |

### 01 · Combined research

Research only. Study earnings and entertainment side by side after EDA-02. [MN-04 explains how final-close selection biased the original earnings result](02_mentions/01_combined_research/mn_04_trading_tests.html#s11). [Evidence, limitations and rebuild instructions](../combined/README.md) · [Study design](../combined/DESIGN.md)

| ID | Notebook | Report | Starting point |
|---|---|---|---|
| MN-01 | [Market audit](02_mentions/01_combined_research/mn_01_market_audit.ipynb) | [HTML](02_mentions/01_combined_research/mn_01_market_audit.html) | EM-02 |
| MN-02 | [Probability models](02_mentions/01_combined_research/mn_02_probability_models.ipynb) | [HTML](02_mentions/01_combined_research/mn_02_probability_models.html) | MN-01 |
| MN-03 | [Language and attention](02_mentions/01_combined_research/mn_03_language_and_attention.ipynb) | [HTML](02_mentions/01_combined_research/mn_03_language_and_attention.html) | MN-02 |
| MN-04 | [Trading tests](02_mentions/01_combined_research/mn_04_trading_tests.ipynb) | [HTML](02_mentions/01_combined_research/mn_04_trading_tests.html) | MN-03 |
| MN-05 | [Chronological validation](02_mentions/01_combined_research/mn_05_validation.ipynb) | [HTML](02_mentions/01_combined_research/mn_05_validation.html) | MN-04 |

RT phases 4 and 5 covered the dashboard and operational checks. They have no standalone notebooks. [Mentions data and rebuild instructions](../mentions/README.md)
