# Quantitative research audit

Local working tree based on 13282a8. This review traced prediction lineage and queried local Parquet files read-only. It did not refit the ensemble or estimate corrected trading returns.

## What the saved predictions establish

Across 83 rows in data/pit_store/oos_movies.parquet, mean continuous ranked probability score (lower is better) was **7.048 market, 12.148 fundamental ensemble, 7.324 Regime A**. Regime A beat the market on 44 films but lost by 0.275 points on average. A rough paired 95% interval is −0.27 to +0.82 using an independent-film standard error of 0.277. Temporal dependence and model selection limit this interval. These are upstream forecasts, separate from Phase 3 trade selection. Test incremental value against M2 on identical timestamps, movies, executable quotes and risk limits.

## Critical — future inputs survive the Phase 3 fix

scripts/build_phase3_trading_notebook.py lines 112–168 rebuild the hype term by horizon and exclude contracts closing after entry from calibration. The ensemble mean still comes from one movie-level map. scripts/run_phase1_2_evaluation.py lines 92, 140–179 and 288 build that mean with the default seven-day feature cutoff. The saved mean matches 60% CatBoost and 40% ridge within 2e−14 across all 83 films. src/rt_quant/features/eb_features.py lines 44–46, 94–124 and 350–375 admit pageviews through release minus seven days and update score statistics after each release date.

| Days to close | Nonfestival movies | Post-entry pageviews admitted by seven-day cutoff | Other labeled releases between entry and release |
|---:|---:|---:|---:|
| 14 | 59 | 58 | 45 |
| 10 | 61 | 60 | 45 |
| 7 | 62 | 0 | 15 |
| 5 | 62 | 0 | 12 |

Counts measure exposure across eligible films before trade filters. They do not establish how many trades change. No market snapshot timestamp exceeded nominal entry across the seven stored horizons. Release order alone cannot establish when a final score became observable. Even at T−7 the expanding feature history can include later releases. Same-day pageviews were excluded from these counts because their publication time is unknown.

Rebuild the entire feature and prediction chain keyed by movie, decision timestamp and model version. Store the first observable timestamp of each label, completed daily aggregate and settlement. Require every dependency to be available before entry. Perturb future data in a test and require bitwise-stable historical features and orders.

## High — replay and deployment differ

* src/rt_quant/models/live_s3.py lines 189–231, 266–301 and 512–562 calibrate on seven-day historical signals with a drift term and use a five-model stack when v2 is present. Missing saved predictions fall back to ridge alone (lines 128–144). Phase 3 uses three predictors per horizon without drift. The live cold-start intercept −0.15 versus zero in replay shifts a 50% midpoint to 46.26% before fees. Generate chronological predictions with the deployed estimator and run one shared scoring function for both paths.
* The live feature builders at lines 408 and 475 supply no pageviews. In eb_features.py lines 152–154 and 268–271 this forces the standardized attention component to zero before any overrides. Log feature provenance and compare a captured live row with a reconstructed historical row. Replay the same missing-data policy.
* live_s3.py lines 167–177 validate cache freshness primarily using movies modification time. Changes to snapshots, enrichment, pageviews or calibration predictions can leave a stale bundle. Lines 198–214 and 303–315 scope the as-of filter to calibration while fitting fundamentals on the full labeled corpus. Avoid historical use of this API until all model fits obey the cutoff. Hash all training inputs, code and configuration in the bundle.

## High — uncertainty and selection

scripts/phase2b/finalize_sprint3.py lines 204–276 choose the ensemble by minimum CRPS on saved evaluation rows. scripts/build_phase3_trading_notebook.py lines 180–214 resample raw trade ROI 2,000 times while Sharpe uses bankroll returns. The resulting percentile tail fraction concerns a different estimand and the four-horizon adjustment omits model, sleeve and threshold selection. Line 1596 acknowledges wider selection risk. Freeze the complete specification before collecting prospective results. Use paired weekly blocks including inactive weeks, preserve simultaneous movie exposures, and report net portfolio returns with uncertainty alongside movie-weighted Brier and log losses. Require positive incremental results over M2 before attributing edge to film features.

## Reproduction

Use DuckDB with views named for the four Parquet stems in data/pit_store. The query below reports both festival strata.

```sql
SET timezone='UTC';
with e as (select distinct s.movie_id, s.horizon_days h, cast(o.release_date as date) rel, to_timestamp(close_ts-horizon_days*86400)::date ent, o.is_festival_premiere fest
from market_snapshots s
join oos_movies o using(movie_id)
where s.actual_score is not null and horizon_days in (14,10,7,5)), g as (select e.*, exists(select 1
from pageviews p
where p.movie_id=e.movie_id and p.view_date::date>ent and p.view_date::date<=rel-7) futurepv, exists(select 1
from movies m
where m.release_date::date>ent and m.release_date::date<rel and m.final_rt_score is not null) futurelab
from e)
select h,fest,count(*),sum(futurepv),sum(futurelab),sum((rel-h::int>ent)::int)
from g
group by all
order by 1,2;
```
