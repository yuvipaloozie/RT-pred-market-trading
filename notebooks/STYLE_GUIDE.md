# Research notebook style guide

[Notebook index](README.md) · [HTML reading guide](../research_guide.html) · [Shared layout](../scripts/research_layout.py)

Use [EDA-01](00_shared_eda/eda_01_market_screen.html) for a market comparison and [EM-02](02_mentions/00_submarket_eda/em_02_pricing_and_execution.html) for a pricing study. Each report should let a reader identify the question, the evidence and the next decision before opening the code.

## 1. Name and number the notebook

| Element | Convention | Example |
|---|---|---|
| Folder | Two-digit portfolio number and market name | `02_mentions/` |
| Notebook ID | Track abbreviation and two-digit reading order | `EM-02` |
| Filename | Lowercase abbreviation, number and short topic, separated by underscores | `em_02_pricing_and_execution.ipynb` |
| Page title | A question the study answers | Can a NO buyer capture the gap? |
| Section | Two-digit number, middle dot and question | 03 · Does timing change the result? |

Reserve folder 00 for shared EDA. Strategy 01 covers Rotten Tomatoes (RT). Strategy 02 covers Mentions. Within `02_mentions/`, keep the entertainment studies EM-01 and EM-02 in `00_submarket_eda/` and the combined earnings and entertainment studies MN-01 through MN-05 in `01_combined_research/`. Each stage has its own prefix and starts at 01. Use 02 for EB, 03 for NL, 04 for OT and 05 for MP within Mentions. Keep the market-wide OT sequence independent of the earnings forecasts. Number future verticals from 03.

Keep published IDs stable. Fix errors in place and record material revisions. Give a new study the next number. Keep dates, version labels and model names out of filenames unless they define the subject. Use the original phase numbers only when referring to historical runs, scripts or the [phase crosswalk](README.md).

Keep one executable copy of each notebook. Save the standalone HTML export beside its notebook with the same filename stem. Use relative links to the sibling files and preserve section anchors when moving a report.

## 2. Structure the argument

1. **Opening.** Ask one question in the H1. Answer it in one or two sentences. State whether the result warrants more research, a prospective test or a stop.
2. **Evidence.** Show up to four key figures. Include sample size and the independent unit, such as broadcasts or films. Label the horizon, currency and cost assumptions.
3. **Analysis.** Give each numbered section one question. Explain the test briefly, show the chart, then interpret the size and uncertainty of the effect. Put detailed tables and source code behind descriptive disclosure controls.
4. **Limitations.** Identify missing observations, selection effects and information that could have arrived before the quote. Distinguish observed prices from assumed fills.
5. **Decision.** Say what evidence would change the conclusion. Link to the next study if it exists. Keep inactive strategies out of paper accounts.

For example, “The YES midpoint exceeded the outcome rate by 11.56 percentage points. Buying NO still lost 4.52¢ per contract after costs.” The first number measures calibration. The second measures the trading result. Explain changes in the sample between the two.

## 3. Match the report design

Use `REPORT_CSS`, `top_bar()` and `intro_links()` from the shared layout. Reuse `CHART_THEME` and `chart_view()` from [report_charts.py](../scripts/report_charts.py) for Matplotlib figures. Export at 150 dpi with a tight bounding box. Store the same PNG in the notebook and its offline report. Give each figure a sentence explaining the main result and its limits. Include navigation and units in the notebook itself because Jupyter does not load the report stylesheet.

| Element | Treatment |
|---|---|
| Page | White background, centered content up to 1,030 px wide |
| Typography | Google Sans, Segoe UI, then system sans-serif. Use 30 px titles, 21 px section headings and 16 px body text. |
| Navigation | Black bar, white links and a light green active ID. Show the index and the current track. |
| Charts | Blue `#2563EB` for neutral estimates, green `#00C805` for positive marks, orange-red `#FF5000` for negative marks and gray `#6B7280` for context. |
| Labels | Use dark text, signed values and explicit units. Pair color with position, symbols or labels. Use tabular numerals. |
| Tables | Align numbers right, labels left. Keep column units visible. Scroll wide tables within the section. |
| Small screens | Wrap navigation and metrics. Keep tables and wide charts scrollable without moving the entire page sideways. |

Show a zero line for returns and a diagonal for reliability plots. Label confidence intervals with the resampling unit. Use percentage points for probability differences, cents per contract for trade profit and percentages for portfolio returns. Define the sign of each gap. The earlier EDA and later studies use opposite signs.

## 4. Publish and check

- Register the study in `BOOKS` in the shared layout. Use the next available ID and a unique report path. Update the [index](README.md) and the HTML reading guide.
- Keep analysis in importable modules. Resolve paths from the repository root or notebook folder. Run cells in order in a clean session. Preserve source timestamps, data versions, assumptions and random seeds.
- Include fees, spread and slippage in trading claims. Keep related contracts together. Report missing quotes, exclusions and the effect of testing several hypotheses.
- Save the executed notebook and offline HTML. Inspect the rendered page at desktop and narrow widths. Check chart labels, disclosure controls and download links.
- From the repository root, run `python scripts/check_notebooks.py`. This checks structure and links without running trading or research code. Run the relevant strategy checks separately when calculations change.
