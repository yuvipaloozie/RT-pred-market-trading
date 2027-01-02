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

### 02 · Earnings Base Rate V2

[Design and cutoffs](../earnings_v2/DESIGN.md) · [Rebuild and audit](../earnings_v2/README.md)

| ID | Notebook | Report | Starting point |
|---|---|---|---|
| EB-01 | [Language and corpus coverage](02_mentions/02_earnings_base_rate/eb_01_language_corpus.ipynb) | [HTML](02_mentions/02_earnings_base_rate/eb_01_language_corpus.html) | MN-05 |
| EB-02 | [Base Rate V2 and attention](02_mentions/02_earnings_base_rate/eb_02_probability_models.ipynb) | [HTML](02_mentions/02_earnings_base_rate/eb_02_probability_models.html) | EB-01 |
| EB-03 | [Earnings validation and trading](02_mentions/02_earnings_base_rate/eb_03_validation.ipynb) | [HTML](02_mentions/02_earnings_base_rate/eb_03_validation.html) | EB-02 |

### 03 · Earnings replication

| ID | Notebook | Report | Starting point |
|---|---|---|---|
| NL-01 | [Speaker history and mention counts](02_mentions/03_earnings_replication/nl_01_speaker_history.ipynb) | [HTML](02_mentions/03_earnings_replication/nl_01_speaker_history.html) | EB-03 |
| NL-02 | [Language and price calibration](02_mentions/03_earnings_replication/nl_02_price_conditioning.ipynb) | [HTML](02_mentions/03_earnings_replication/nl_02_price_conditioning.html) 
### 03 · Earnings replication

| ID | Notebook | Report | Starting point |
|---|---|---|---|
| NL-01 |
| NL-03 | [First signals and execution](02_mentions/03_earnings_replication/nl_03_order_replay.ipynb) | [HTML](02_mentions/03_earnings_replication/nl_03_order_replay.html) | NL-02 |

### 04 · Optimism tax across mention markets

[Scope and checks](../optimism/README.md) · Start directly from EDA-02. No neural forecasts required.

| ID | Notebook | Report | Question |
|---|---|---|---|
| OT-01 | [Mention market structure](02_mentions/04_optimism_tax/ot_01_market_structure.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_01_market_structure.html) | Reconcile the catalog, batches and missing books. |
| OT-02 | [YES calibration and costs](02_mentions/04_optimism_tax/ot_02_calibration.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_02_calibration.html) | Separate the YES premium from execution costs. |
| OT-03 | [Conditional optimism](02_mentions/04_optimism_tax/ot_03_conditional_optimism.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_03_conditional_optimism.html) | Compare attention, novelty, spread and market structure. |
| OT-04 | [Price evolution](02_mentions/04_optimism_tax/ot_04_price_evolution.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_04_price_evolution.html) | Follow matched contracts through the first listing day. |
| OT-05 | [NO execution and stress tests](02_mentions/04_optimism_tax/ot_05_execution.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_05_execution.html) | Stress one-share orders and next-book crosses. |
| OT-06 | [Walk-forward validation](02_mentions/04_optimism_tax/ot_06_validation.ipynb) | [HTML](02_mentions/04_optimism_tax/ot_06_validation.html) | Audit monthly fits and simulated returns by event. |

### 05 · Point-in-time data and model evaluation

[Research design](../mentions_pit/DESIGN.md) · [Rebuild instructions](../mentions_pit/README.md)

| ID | Notebook | Report | Focus |
|---|---|---|---|
| MP-01 | [Lifecycle pricing coverage](02_mentions/05_point_in_time/mp_01_lifecycle_prices.ipynb) | [HTML](02_mentions/05_point_in_time/mp_01_lifecycle_prices.html) | Audit full-lifecycle hourly prices and gaps. |
| MP-02 | [Historical event clocks](02_mentions/05_point_in_time/mp_02_event_clocks.ipynb) | [HTML](02_mentions/05_point_in_time/mp_02_event_clocks.html) | Check schedule evidence, revisions and independent clocks. |
| MP-03 | [Chronological model evaluation](02_mentions/05_point_in_time/mp_03_train_validation_test.ipynb) | [HTML](02_mentions/05_point_in_time/mp_03_train_validation_test.html) | Review split membership and evaluate probability forecasts. |

RT phases 4 and 5 covered the dashboard and operational checks. They have no standalone notebooks. [Mentions data and rebuild instructions](../mentions/README.md)
