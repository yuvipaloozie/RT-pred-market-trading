Phase 0 Kalshi/Polymarket data collectors and notebook runner.

## RT-03 model comparison

From the repository root with the research dependencies installed, set PYTHONPATH to include src and the project root. The first two commands require the matching private research snapshots. The final command uses the saved summary and original executed notebook.

```sh
python -m scripts.rt_ml_study
python -m scripts.rt_ml_prefix
python -m scripts.rt_early_study
python -m scripts.rt_early_audit
python -m scripts.rt_window_study
python scripts/publish_research.py --ml-only
```

The study checks the input hashes, reproduces the corrected S3 forecast panel and checks its daily portfolio against the published replay. It writes only aggregate results to [rt_ml_study.json](../data/rt_ml_study.json). The prefix audit changes future quotes, hidden metadata and unsettled outcomes, then compares the earlier predictions. The publication step replaces sections 7–16 of [RT-03](../notebooks/01_rotten_tomatoes/rt_03_base_rates.html#s7). No scanner, live calibration or paper ledger is used.

The main comparison is the larger blend against corrected S3, measured by mean Brier loss with equal weight per film. The other learners and feature counts are exploratory. Earlier festival films can enter training once settled. Only nonfestival films enter evaluation. Calendar conflicts and historical review availability remain limitations. The model comparison preserves the earlier calibration convention of training on T−14 to T−7 price changes and scoring with rolling price changes. The 2026 results share the same walk-forward model history as the full sample.

Read the paired profit intervals as uncertainty about realized differences per eligible movie. They preserve the original trade sizes. They do not simulate a newly compounded account on each resampled timeline. The 100-contract scenario limits each order, and removing schedule conflicts filters the trading population without refitting the models.

[Sections 10–13](../notebooks/01_rotten_tomatoes/rt_03_base_rates.html#s10) compare T−30 and T−21 fills for missing T−14 features, compact models and a separate T−14 calibration. The offline run needs the original early snapshots and the supplement in `data/rt_early_extra`. Use `python -m scripts.rt_early_inputs fetch-missing` only to restore missing records. The study writes [aggregate results](../data/rt_early_study.json). The independent audit refits truncated histories and changes future inputs. The locked 2026 replay starts with fresh cash. All these comparisons reuse historical films.

### Daily RT history and entry windows

[Sections 14–16](../notebooks/01_rotten_tomatoes/rt_03_base_rates.html#s14) use the original inputs and a separate Kalshi repair file. To reconstruct a missing repair file, run `python -m scripts.rt_window_quotes` then `python -m scripts.rt_window_fetch` from the root with the original archives available. The fetch reads public daily candles and caches responses locally. Keep a copy of `data/rt_window_extra.jsonl` for exact reproduction because the venue can revise history.

`python -m scripts.rt_window_study` runs offline. It creates the ignored `data/rt_window_daily.parquet` and [aggregate results](../data/rt_window_study.json). Each row is a ticker and countdown day, including days before listing. Check `status` before using quotes. The quote timestamp and both feature cutoff timestamps must precede or meet their respective scan limits. Daily rows carry realized outcomes for evaluation. Only settled outcomes may enter training. The individual payout timestamp and the latest settlement in each film are separate. No new decisions occur after T−5. Rebuild the HTML with `python scripts/publish_research.py --ml-only`.

### Final T−14 through T−5 validation

The [five-account tearsheet](../notebooks/01_rotten_tomatoes/rt_05_independent_validation.html#s53) uses the repaired Kalshi history and the original S3 feature policy. Earlier sections retain their original archive. Run from the repository root with the research environment and local archives.

```sh
python -m scripts.rt_final_panel
python -m scripts.rt_final_bias
python -m scripts.rt_final_calibration
python -m scripts.rt_final_accounts
python -m scripts.rt_final_shuffle
python -m scripts.rt_final_report
python scripts/publish_research.py --rt-only
```

The research scripts read archived market data and write a private forecast panel plus aggregate reports. The five accounts share the same forecast panel fingerprint. [Daily equity](../data/rt_final_daily.csv) and [tearsheet metrics](../data/rt_final_tearsheets.csv) include the fixed-size research control. Scenarios prefixed with `pnl_` are net dollars. The shuffles exchange forecast histories only for retrospective inference. They never supply a live signal.
