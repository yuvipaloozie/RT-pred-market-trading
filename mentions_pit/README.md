# MP · Mentions research data

[Design and fixed splits](DESIGN.md) · [Lifecycle history](../notebooks/02_mentions/05_point_in_time/mp_01_lifecycle_prices.html) · [Historical clocks](../notebooks/02_mentions/05_point_in_time/mp_02_event_clocks.html) · [Validation](../notebooks/02_mentions/05_point_in_time/mp_03_train_validation_test.html)

## Data contract

Use the existing OT universe and quote cache. The lifecycle input begins at listing and ends at the earlier of the recorded market close and January 2, 2027 at 00:00 UTC. Active markets have incomplete lifetimes. Calendar time since listing and scheduled lead time are separate samples. The current catalog is retrospective and historical rule changes cannot always be recovered. No raw data is included in the reports beyond the local research extracts.

- `processed/lifecycle.duckdb` contains one row per returned hourly candle in `bars`, with UTC endpoints and YES bid, YES ask and trade OHLC in cents, volume and open interest. The `sources` table retains request timestamps, windows, URLs and hashes. The `coverage` table distinguishes received responses from observed hours. A quote is not proof of a fill or of size. Do not forward-fill missing candles.
- `processed/contracts.csv.gz` preserves identifiers and lifecycle metadata. `events.csv` is a retrospective reference ledger. `versions.csv` holds the surviving clock versions. Use `triggers.csv` for the as-of schedule gate. A later schedule, a post hoc play time, a title, a lifetime volume figure or a close time must never enter predictors. The only use of closed or settled status for eligibility is to stop accepting decisions once that time is reached.
- `processed/decisions.duckdb` keeps observations and outcomes separate, keyed by id. The view `model_inputs` exposes the feature allowlist. The `scored` view limits labels to the relevant partition boundary. `split_map.csv` gives each event's partition, including unquoted events. `attrition.csv` and `support.csv` show eligibility and evaluation losses.
- `processed/predictions.csv.gz`, `fits.csv` and `metrics.csv` contain predictions, coefficients, validation selection and later scores. The `manifest.json` file records local input and output hashes. All artifacts remain inside the research workspace. No live or paper orders.

## Clock sources and limitations

The [exchange history API](https://docs.kalshi.com/getting_started/historical_data) provides prices. The [events feed](https://docs.kalshi.com/api-reference/events/get-events) supplies milestone versions. Gate directly associated, non-tentative schedules by the recorded last update. Historical revisions or initial publication dates may be missing. This is a reconstruction under the source timestamps, not evidence that an identical book or schedule was captured in real time.

For additional start-time evidence, use the [NBA national TV schedule](https://cdn.nba.com/manage/2025/08/2025-26-NBA-Regular-Season-National-Games-Schedule-8-14-25.pdf) and [NFL weekly schedule](https://media.nfl.com/content/dam/communications/football-communications/2025/news/.05%2014%2025%20-%202025%20NFL%20Schedule%20-%20By%20Week.pdf). Save the files as `raw/nba_national.pdf` and `raw/nfl.pdf` respectively. Match a date and both team codes. Original schedule publication gates are August 16 and May 17, 2025 UTC respectively, after the dated releases. They do not prove subsequent flex schedules were unchanged. ESPN game summaries and MLB first pitches are independent retrospective timing evidence only. The exact URLs, team identifiers and matching methods are in `sports.csv`. No opening play certifies the start of commentary. A date without an hour or a month-long speech window does not become an exact event clock.

## Reproduce from the repository root

Use the project's Python 3.12 environment including DuckDB, pandas, NumPy, SciPy, pdfplumber, Matplotlib and IPython. Preserve existing caches. Collectors resume from saved windows. Do not run a second copy against the same database. A fresh vintage requires its own cache and explicit cutoff.

~~~powershell
python -m mentions_pit.collect times
python -m mentions_pit.collect
python -m mentions_pit.collect resume
python -m mentions_pit.sports
python -m mentions_pit.publish
~~~

For offline reproduction, keep the cached PDFs, sports responses, schedule pages, both SQLite caches and the OT input files. Run `python -m mentions_pit.sports offline` and then `python -m mentions_pit.publish`. To rerender the existing results without refitting use `python -m mentions_pit.publish reports`.

Example read-only feature query in `processed/decisions.duckdb` for the six-hour scheduled training sample.

~~~sql
SELECT f.*, o.cluster, o.decision, s.y
FROM model_inputs f
JOIN observations o USING (id)
JOIN outcomes s USING (id)
WHERE f.clock = 'Before' AND f.h = 6
  AND o.partition = 'train' AND s.released
  AND s.known < TIMESTAMPTZ '2026-09-01 00:00:00+00'
~~~

Use cluster and decision for grouping and time checks. They are not model features. Join new language features on contract and decision time, requiring public availability before each decision. Previous models fitted on later data cannot be attached as if known historically.

## January 2 reconstruction

All 126,580 request segments were saved for 76,457 listings. Of 11,901,913 potential hourly endpoints, 5,672,161 had returned bars and 5,308,238 had valid two-sided quotes. 427 listings had no bars and 3,056 remained open beyond the cutoff. Missing prices stay missing.

| Clock | Train events | Validation events | Test events | Contract decisions |
|---|---:|---:|---:|---:|
| Since listing | 3,560 | 528 | 236 | 192,015 |
| Before scheduled start | 167 | 106 | 54 | 24,904 |

The 4,154 linked events include timing records revised too late to support earlier forecasts. Only 429 events had a dated advance checkpoint and 327 survived the market and quote checks. The 835 independent first-play timestamps are retrospective diagnostics. After applying documented schedule notices, none of 925 overlapping advance event checkpoints were at or after first play. For listing age, 271 of 3,395 were. Broadcast speech can begin earlier.

The advance test contains 19 earnings, 27 media and 8 public affairs events. Sports make up 147 of 167 training events. At two hours the book model reduced Brier loss from 0.18480 to 0.18100 across 53 groups in five opening weeks. Results varied by horizon. All test horizons have fewer than ten opening weeks, so the prespecified intervals are unavailable. No conclusion about tradable returns follows.
