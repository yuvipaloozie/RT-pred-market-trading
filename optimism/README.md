# OT · Optimism tax across Kalshi mentions

[Structure](../notebooks/02_mentions/04_optimism_tax/ot_01_market_structure.html) · [Calibration](../notebooks/02_mentions/04_optimism_tax/ot_02_calibration.html) · [Conditions](../notebooks/02_mentions/04_optimism_tax/ot_03_conditional_optimism.html) · [Evolution](../notebooks/02_mentions/04_optimism_tax/ot_04_price_evolution.html) · [Execution](../notebooks/02_mentions/04_optimism_tax/ot_05_execution.html) · [Validation](../notebooks/02_mentions/04_optimism_tax/ot_06_validation.html)

## All-contract results

All 76,457 candidate histories were retrieved. The six-hour screen has 44,932 contracts across 3,308 venue events and 97 opening weeks. The average YES midpoint was 49.49¢ against a 46.92% YES rate. The 2.57¢ premium (weekly 95% interval 1.76¢ to 3.40¢) was smaller than the 12.78¢ half-spread alone. With 1¢ of slippage and a 1.57¢ average modeled fee, net NO averaged −12.79¢ (−13.82¢ to −11.65¢). All eight domains and all ten price bands had negative immediate NO point estimates.

| Six hours from rounded opening | Venue events | Gross gap | Net NO |
|---|---:|---:|---:|
| Entertainment | 220 | +7.84¢ | −7.93¢ |
| Media | 233 | +7.50¢ | −3.18¢ |
| Public affairs | 1,101 | +2.95¢ | −10.16¢ |
| Sports | 1,086 | +0.87¢ | −17.09¢ |
| Earnings | 488 | −0.06¢ | −17.13¢ |

OT-03 finds that matching price, spread and quarter leaves a roughly five-point excess premium in media and entertainment versus other domains. None of the six individual conditional tests clears its adjusted threshold. A behavioral cause remains unidentified. The preliminary one-per-batch sample overstated the media slowdown. With all available contracts, the gross media gap moved from +9.41¢ before July 2026 to +4.39¢ afterward. Holding six recurring series at constant weights gives +10.33¢ and +2.44¢. Each period lost money after costs. The original sample is preserved locally in `processed/batch_snapshot/`.

The State rule had 308 resolved purchases and one pending order. It earned $1.51 in total, or +0.046¢ per resolved opportunity including skips (weekly 95% interval −0.452¢ to +0.579¢). The limit-cross scenario was negative. Keep all rules in research. No fills were verified.

## Research boundary

This branch goes directly from the shared market screen to a historical calibration and execution audit. It does not depend on language model scores. The earlier 21-call selection bridge is shown separately in OT-02 and never enters the decisions. No live trading or change to RT.

The December 28, 2026 series snapshot in `mentions/raw/catalog.json.gz` defines 502 venue Mentions series, three ticker extensions and five additional title matches. The latter include broader public-comment questions. The title search for mention, mentions, mentioned, say, says, said and utter excludes the name of a song. Query the [two listing feeds and historical candles](https://docs.kalshi.com/getting_started/historical_data) by series. Reuse cached pages in combined and mentions. Preserve pagination, retrieval time, empty pages, pending results and empty candles. A changing catalog can omit defunct series. This is not a live capture of the historical venue. The reconstructed information set is limited to records with explicit timestamps. Actual publication latency, rule revisions, halts and unseen depth remain unknown.

The inventory has 92,449 unique listings. The main scope excludes 13,697 multi-leg contracts and 445 duration or lateness listings. Remove 1,850 NQE event-status tickers before ranking. The 76,457 remaining listings across 4,413 venue events include nonbinary and unresolved outcomes and broad mixed series. Series-based labels are approximate. Empty series, the eight non-category extensions and the other formats are visible in the audit. No published title or mutable rule text enters a model. One venue event can be only part of a speech. Opening-week and series uncertainty are complementary checks.

## What each data source can establish

The official [Kalshi history API](https://docs.kalshi.com/getting_started/historical_data) documents archived market candles by ticker. Of 76,457 candidate listings, 71,776 appeared on the archive feed. In a batch endpoint probe a known archived contract returned no records. The collector therefore caches per-market responses. Its 0.33-second minimum interval between requests is a local pacing decision. It is not a published exchange quota.

The [Becker schema](https://github.com/Jon-Becker/prediction-market-analysis/blob/main/docs/SCHEMAS.md) supplies market quotes at fetch time, plus trade price, taker direction, quantity and execution time. It does not promise a two-sided quote at our five decision times. In this snapshot, 66,107 candidates opened after [the study cutoff](https://www.jbecker.dev/research/prediction-market-microstructure) of November 25, 2025 at 17:00 ET. That cutoff refers to the paper. Independently check the coverage of any subsequent downloadable data. Use the tape to test whether aggressive YES flow precedes a gap, conditioning on price, spread and series. A taker is not necessarily retail. Never fill a missing bid with a last trade.

[KacData](https://kacdata.com/faq) advertises ticker and order-book histories from September 8, 2026, with partial coverage on day one. A depth audit could compare overlapping best quotes at the decision instant, size, cancellation risk and elapsed time since the last book update. A passive order additionally needs queue assumptions. No third-party purchase, subscription or external order-flow merge is part of these results.

## Study design

- Choose one listing by the minimum hash of OT1/ plus ticker at each event/opening timestamp while the archive downloads. This defines 5,757 targets, including simultaneous batches added later. Never select by eventual quote availability, outcome, lifetime volume, duration or future siblings. Report file and usable book coverage separately. At 99% overall file coverage switch the main study to the census. Log the active design and denominator in every report and the manifest.
- Round each listing open up to the hour in UTC. Read only the exact completed hourly bars at offsets of 1, 3, 6, 12 and 24 hours. Decide one minute later. The primary checkpoint is six hours. The venue close and the first published sibling settlement serve only as stop flags once reached. Fixed-survivor diagnostics never feed a policy. The replay can include in-play moments. The data do not provide a universal point-in-time speech schedule.
- Compute midpoint minus YES settlement in cents. Net NO subtracts half the spread, one cent of slippage capped at par and a rounded standardized one-unit fee. The fee is a scenario, not a venue invoice. A later cross is indicative and carries no queue or size guarantee. For an executable validation collect contemporaneous bid and ask size, trading status and actual fills.
- The main endpoint averages within venue event and then across events at each horizon. A group can have different support. Resample opening weeks with replacement 4,000 times using seed 7351. The conditional contrasts instead use event-weighted within-cell projections and weekly cluster sandwich errors. Two-sided normal approximations and Holm correction apply within each specified family, not across all exploration. Descriptive heat maps are not screens.
- Fit monthly offset logistic models only on labels with strictly earlier settlement. Freeze at the event opening month and require 100 earlier events. Separate the raw reference, three-term price curve and market-state extension. Compare five static policy definitions with a five-cent model threshold and stop after one attempt per event. No-trade events count as zero and unresolved attempts remain pending. The opportunity denominator is all post-warm-up events with a valid book. No policy has a prospective holdout.
- Code repetition is a listing-supply proxy. It uses the immutable final ticker fragment and earlier openings only. Fragment collisions and changing conventions can attenuate or invent patterns. The watch list is exploratory. An independent contemporaneous news or social feed was unavailable across the universe. The tests cannot establish behavioral causality.

## Rebuild

Use the repository Python environment from the project root with the same NumPy, pandas, SciPy, matplotlib and IPython dependencies as the MN and NL reports. Do not run multiple copies of the downloader. Its cache is local and resumable. The raw catalog, earlier caches and `combined/processed/eda_reprice.csv` are existing project inputs. Keep venue records local.

~~~powershell
python -m optimism.acquire
python -m optimism.quotes
python -m optimism.repair
python -m optimism.panel
python -m optimism.check
python -m optimism.books
python -m optimism.check html
python scripts/check_notebooks.py
~~~

Run the last four steps on the frozen snapshot for a network-free audit. Each notebook can also execute from its own folder. The report builder uses a fresh Python process per book. The SQL cache is separate from the frozen inventory and price inputs. The manifest in `processed/manifest.json` records the design, coverage, cutoff and hashes. Review `domain.csv`, `price.csv`, `conditions.csv`, `policies.csv`, `predictions.csv` and `orders.csv` for full precision. The supplementary `unconditional.csv` uses all available histories, which can overrepresent legacy markets during collection. It is not the main interim estimate.
