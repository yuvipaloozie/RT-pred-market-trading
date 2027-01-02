# Phase 6 · What changed in the RT strategy?

**Decision. Keep the four strategies in forward paper testing.** The simplest rule earned the most in this sample. The richer model bought NO on every one of its 30 seven-day trades. It selected exactly the same contracts as the market-only model on all 30. One additional losing trade in *Weapons* accounts for $37.67 of the $38.22 difference between them.

[Interactive notebook export](notebooks/01_rotten_tomatoes/rt_05_independent_validation.html) · [Run 428bbf3add7b4988](data/phase6/428bbf3add7b4988/summary.json) · [All 48 books](data/phase6/428bbf3add7b4988/ledgers.json) · [ML tests](data/phase6_ml_gate.json) · [Forward progress](data/phase6_forward.json) · [Becker coverage](BECKER.md)

## Before and after

The first four rows use the earlier headline horizon, all eligible listings and $10,000. Phase 6 removes TV, uses observed two-sided quotes, changes the model and waits for venue settlements. These differences mean we cannot assign the whole decline to look-ahead bias.

| T−14 comparison | Films traded | Ending equity | Return |
|---|---:|---:|---:|
| Earlier GitHub notebook and dashboard | 40 | $14,940.83 | 49.41% |
| Earlier local Phase 5 notebook, rerun | 39 | about $15,194 | 51.94% |
| Phase 6 with enough depth for every order | 41 | $12,979.68 | 29.80% |
| Phase 6 with 100 contracts per order | 41 | $10,606.29 | 6.06% |
| Phase 6 at $2,500 with enough depth | 41 | $3,242.76 | 29.71% |
| Phase 6 at $2,500 with 100 contracts per order | 41 | $3,094.18 | 23.77% |

At $2,500 the 100-contract limit costs 5.94 percentage points in this comparison. At $10,000 it costs 23.74 points. The smaller account meaningfully reduces the exposure to limited depth. A constant 100 contracts is an assumption. It does not estimate actual capacity.

## Controlled comparison at $2,500

Each row is a separate replay. T−7 is the primary comparison. We use nonfestival films as a historical proxy for pre-embargo status. The old data cannot verify that zero reviews were public. Each strategy sees the same candidate films and two-sided quotes. A skip earns zero. All entries use whole contracts, a 35 to 92 cent price band, a positive spread of at most six cents and the project's rounded taker fee. No maker profits are included.

| Days before close | Eligible films | Filtered NO | M2 calibrated market | M3 score and ladder | M3 up to two strikes |
|---|---:|---:|---:|---:|---:|
| 14 | 52 | 18.72% | 14.37% | 14.46% | 20.28% |
| 10 | 54 | 21.26% | 18.68% | 16.39% | 15.98% |
| 7 | 56 | 25.68% | 19.29% | 20.82% | 21.95% |
| 5 | 52 | 12.54% | 10.61% | 10.13% | 7.61% |

NO buys the qualifying NO strike closest to 50 cents and allocates up to 3% of current equity. M2 and M3 require three cents of net estimated edge and size at 0.15 Kelly with the same film cap. The two-strike version divides a single budget in proportion to the Kelly allocations. One film can settle several contracts together. Returns are cumulative. Drawdowns use settled P&L and omit open-position price changes.

| T−7 | Filled tickets | Wins | Peak cash reserved | Max drawdown | Ending equity |
|---|---:|---:|---:|---:|---:|
| NO | 36 | 28 | $333.34 | 3.42% | $3,141.94 |
| M2 | 31 | 24 | $328.13 | 3.56% | $2,982.19 |
| M3 | 30 | 24 | $329.00 | 2.69% | $3,020.41 |
| M3 ladder | 41 across 30 films | 33 | $364.15 | 4.45% | $3,048.80 |

The second strike added $28.39 and raised realized drawdown by 1.77 percentage points. The six films bought by NO and skipped by M3 contributed $130.06 to NO. Omitting any single film and recalculating later budgets left NO ahead by $57.35 to $162.40. Against M2, M3's lead ranged from $0 to $38.99. These are sensitivity tests on the same observations.

At a fixed $75 budget per film, NO finished at $3,132.39, M2 at $2,972.78 and M3 at $3,012.43. Restricting trading to the 45 films with quotes at all horizons yielded $3,120.40, $2,920.12 and $2,959.77 respectively. That restriction uses future availability and is suitable only for retrospective comparison.

## Statistical evidence

* **Direction.** At T−14 the average YES settlement minus midpoint was −12.19 percentage points across 70 films. The adjusted p-value was .004. At T−7 it was −4.65 points and the adjusted p-value was .304. The screen uses equal film weights, calendar-week sign flips and a correction for four horizons.
* **Price path.** On identical tickers across 57 films, YES midpoints fell 8.35 cents between T−14 and T−5. The 95% weekly bootstrap interval was 2.70 to 14.06 cents. The six-comparison adjusted p-value was .0408. This measures a change in quotes. Trading through the spread at both dates would be a different test.
* **Forecast quality.** At T−7 across 56 events and 156 contracts, Brier loss was .106590 for the midpoint, .104159 for M2 and .104410 for M3. Lower is better. Removing either direct M3 feature improved the point estimate slightly. The intervals included zero. M3's advantage over M2 was insignificant at all four horizons.
* **Dollars per eligible event.** Under fixed risk M3 earned $2.14 less than NO with a 95% interval from −$6.86 to +$1.79. It earned $0.71 more than M2 with an interval from $0 to $2.33. We resampled 44 closing weeks 10,000 times, pairing all strategies and including skips. This does not account for every prior research decision or dependence across weeks.
* **Interpretation.** The data are consistent with an early YES premium. They cannot establish its cause. Filtered NO is the benchmark to beat. Neither its future profitability nor an incremental ML premium is established.

## Would small orders fill?

A $75 risk budget buys 144 whole contracts at 50 cents for $74.52 with the modeled fee. For the 30 T−7 M3 trades, the median prior daily bar recorded about 1,672 contracts. Three simulated orders exceeded the entire previous bar's volume. The median quote was ten hours old. Neither volume nor a closing quote can verify contemporaneous resting size.

| Contracts assumed available per order | T−7 M3 final value | Return |
|---:|---:|---:|
| 0 | $2,500.00 | 0.00% |
| 25 | $2,630.50 | 5.22% |
| 50 | $2,761.21 | 10.45% |
| 100 | $3,020.41 | 20.82% |
| 250 | $3,294.68 | 31.79% |

At 100 contracts, an adverse move of one, three or five cents reduced ending equity to $2,990.50, $2,927.77 or $2,865.52. The stress tests apply the move after selection. They do not model a tendency for winners to fill less often. The live paper scanner rechecks the quote, rejects missing or changed books and limits size to best-level depth.

## Earlier notebooks and new checks

The historical sections reproduce earlier definitions for comparison. The new opening panels weight each event equally and preserve all outcomes from the same week in each resample. A narrow bootstrap interval can coexist with a large adjusted p-value when few weeks are available. The intervals are pointwise. The sign-flip tests assume symmetric weekly effects.

| Report | Main question and finding |
|---|---|
| [Market audit](notebooks/01_rotten_tomatoes/rt_01_market_audit.html) | The YES pricing gap was strongest at T−14. Calendar overlap and different listings make a simple comparison of means across horizons unreliable. |
| [Cross-market screen](notebooks/00_shared_eda/eda_01_market_screen.html) | Earnings mentions had a −31.08 percentage point YES gap on 21 events, adjusted p=.0444. Only six groups had enough weeks for the new test. |
| [Companion markets](notebooks/00_shared_eda/eda_02_trading_costs.html) | After modeled fees and one adverse cent, earnings NO averaged +25.19 cents per contract over eight weeks. Media averaged +4.01 cents over three weeks and awards −5.78 cents over three weeks. Liquidity remains unverified. [MN-04](notebooks/02_mentions/01_combined_research/mn_04_trading_tests.html#s11) finds that ranking on final close biased the earnings screen. Expanding to all priced volume-qualified phrases gives +0.76¢ on the same calls. |
| [Forecast comparison](notebooks/01_rotten_tomatoes/rt_02_score_forecasts.html) | On the earlier 83-event universe, the market beat the fundamental ensemble by 5.10 CRPS points. Regime A trailed by 0.275 with the weekly interval including zero. |
| [Film features](notebooks/01_rotten_tomatoes/rt_03_base_rates.html) | The original feature study improved mean absolute error by about 1.74 points. Rolling data availability and overlapping evaluation prevent treating this as prospective evidence. |
| [Earlier trading simulation](notebooks/01_rotten_tomatoes/rt_04_trading_tests.html) | The original local T−14 equity figure reproduced. The new Brier checks found no clear M3 improvement over M2 after adjustment across horizons. |
| [Phase 6](notebooks/01_rotten_tomatoes/rt_05_independent_validation.html) | Matched film and ticker tests, weekly intervals, trade attribution, omission tests, depth, slippage, account size and feature ablations. |

## Reproduction

Run `python scripts/rebuild_research.py` from the repo root for the active models or add `--full` to refit the earlier studies. The historical studies use the saved corpus, reviews, media and enrichment snapshots. Fetching today's metadata would change the experiment. The active replay requires the Kalshi market export, original candle file, backfill and film metadata in the local data directory. The backfill can be requested with `./scripts/collect_kalshi_candles.ps1 -Backfill` in a separate research copy. Do not replace inputs for the registered cohort.

A second isolated replay of those four files reproduced the same trades, balances and ML report. Only the generation timestamp changed. The integrity check reconciles all 48 books, checks entry and training cutoffs, and verifies run IDs against the notebook and dashboard data. The comparison remains conditional on the stored historical universe. It cannot detect a late exchange correction that never appeared in the archive.

## What changed in the pipeline?

1. The candle collector previously screened on final volume. A separate backfill found bars for 11 of 30 omitted contracts. Nineteen returned no bars. We preserved the original history. The active model excludes identified TV series and never fabricates a bid or ask.
2. The old seven-day fundamental stack could see post-entry pageviews on 58 of 59 nonfestival T−14 films. The new scorer fits on prior settlements at each horizon. M3 uses the observed strike ladder and title features in a ridge prior. The calibration step learns from out-of-sample forecasts. This is a different model. Earlier notebook studies remain available for replication and do not drive live scoring.
3. The simulator books entries before subsequent settlements, reserves cash across overlapping positions, charges fees on actual size and reconciles every payout. The historical clock uses recorded closes and settlement times. We lack a full log of calendar revisions, review publication and book changes. The sample still conditions on resolved contracts with usable history.
4. The dashboard reads the same run as the notebook. The old 12 open tickets are separate from the new cohort. The API distinguishes absent results from zero returns. Source and input hashes, the prediction files and the trade books can be checked with `python scripts/check_phase6.py`.
5. The prospective study freezes its protocol and inputs. Once a day it checks public markets and paper settlements. It uses separate $1,000 accounts, a rolling 5 to 14 day entry window and first fills. This tests the forward policy, not an exact replication of the fixed T−7 research slice. No real orders are sent.

## First forward observation

On December 21, 2026 UTC, the scan found four eligible events. It recorded 19 full fills and one partial across the four paper strategies. One quote changed and one had no verified depth. The NO contract above 50 for *The Angry Birds Movie 3* had only three contracts at the quoted price against a 17-contract request. Its neighboring strike above 45 had 2,513 available. None of the four films had settled.

The first review requires at least 50 completed eligible events and ten closing weeks. That threshold is a review date, not a power calculation. New ML work remains gated on better probability scores, positive lower bounds against both controls under both sizing rules, and independent forward evidence. No review automatically authorizes capital.

## Historical information audit

See the [shared EDA and RT timing audit](research_guide.html#timing-audit) for findings and portfolio sensitivities. The original studies remain archived. Phase 6 uses later checks for RT-01 and RT-04 opening comparisons. Do not promote archived estimates to a prospective benchmark.

Run [audit_research_timing.py](scripts/audit_research_timing.py) from the root alongside [check_phase6.py](scripts/check_phase6.py). Both use saved data. The audit requires DuckDB, pandas, NumPy, SciPy and scikit-learn. With the bundled Python 3.12 interpreter and local libraries use

~~~powershell
$env:PYTHONPATH = "$PWD\.venv\plot_libs;$PWD\.venv\audit_libs;$PWD\.venv\rt_local;$PWD\src;$PWD\scripts;$PWD"
$env:PYTHONUTF8 = "1"
$py = "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $py scripts/audit_research_timing.py
& $py scripts/check_phase6.py
~~~

The timing audit reproduces the archived calibration and holds its inputs fixed when enforcing the settlement gate. Its diagnostic exposure counts use the first closing time within a movie and horizon. The T−7 calibration comparison uses each contract’s actual entry. The release-date screen counts only venue labels that can be linked to the stored event. Other historical scores can have additional reporting delays. The available records cannot reconstruct a publication time for each historical feature.

### Three-account timing audit

Run these from the project root with the local archive and CatBoost installed.

```powershell
& $py -m scripts.audit_dynamic_training
& $py scripts/audit_paper_timing.py
& $py scripts/check_notebooks.py
```

The first command refits the dynamic forecasts from source, checks them against the stored panel and removes later observations at four cutoffs. It also refits under two eligibility assumptions. The second rebuilds orders, fees, settlements, cash and daily marks and tests changes to future outcomes and prices. It writes [entry sensitivities](data/rt_timing.json). The schedule row in that file restricts entries only. The full refit also excludes conflicting schedules from training.

The original three-account paper experiment uses [pinned inputs](data/paper_s3_inputs.json) and the original fitting order. The local file `data/pit_store/paper_s3_5faa84842570b919.parquet` is a byte copy of the pre-audit dynamic panel. Preserve it with the raw archive. A missing or changed file blocks the ML decision. Never substitute a new research panel. Paper decisions, positions and cash stay in the existing ledger.

CI runs synthetic timing tests, a small replay fixture, and checks every published account against its stop study without the raw archive. Refresh the derived fixture after a research rebuild with `python -m tests.build_replay_fixture`.

The cash and order mutation test for the older study covers T−7 NO, M2 and M3 under each sensitivity. The eight core prediction panels are tested at the first, second and third entry-time quartiles. Auxiliary panels receive timestamp checks. These tests do not certify every alternate strategy, input vintage or live system.

### Fourth paper account

S3-NO-6 uses the same pinned forecast, half Kelly, two-strike limit and 60% stop as S3-NO. Only the per-film cap and corresponding single-strike ceiling increase to 6%. The new account starts with $10,000 and no positions. Historical sizing results in [RT-05](notebooks/01_rotten_tomatoes/rt_05_independent_validation.html#s30) assume full fills. The original timing audit covers the first three accounts.
