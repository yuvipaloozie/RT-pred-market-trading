# What the Becker archive can add to RT research

## January–September 2026 recovery

The [Becker download](https://github.com/Jon-Becker/prediction-market-analysis/blob/main/scripts/download.sh) pointed to a 36,020,641,508-byte archive with an HTTP last-modified date of February 5, 2026. That snapshot cannot cover the full gap. We checked the headers without downloading the archive. The [schema](https://github.com/Jon-Becker/prediction-market-analysis/blob/main/docs/SCHEMAS.md) describes trades and markets. The strategy needs contemporaneous bid and ask observations.

We used [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) to obtain daily quotes. The old KXRT export contained only records from the live endpoint. The old collector stopped pagination silently on request errors, leaving no evidence of the exact failure. The [recovery script](scripts/backfill_kalshi.py) checks both feeds. It preserves the old private inputs and forward cohort.

We applied the existing festival proxy to recovered titles and excluded three additional documented 2025 premieres missed by its text patterns. [Fantastic Fest](https://celluloidjunkie.com/wire/fantastic-fest-announces-an-epic-2025-lineup-for-its-20th-anniversary-edition-opening-the-fest-with-the-world-premiere-of-paramount-pictures-primate-and-the-world-premiere-of-independent/) screened Primate and Whistle. [Cinesite](https://cinesite.com/annecy2025/) announced Animal Farm at Annecy. These exclusions reduce the chance of including films with published reviews. The remaining scans still lack verified historical Rotten Tomatoes review counts.

Use the archive to measure trading activity near entry. It cannot tell us how much size was available at the best quote. Keep the local settlement feed and collect live order books.

## Coverage

[Jonathan Becker’s study](https://www.jbecker.dev/research/prediction-market-microstructure) describes 7.68 million Kalshi markets and 72.1 million trades from June 2021 through **November 25, 2025 at 17:00 ET**. The study excludes unresolved, void and delisted markets and applies a $100 minimum notional filter. The totals span all categories. They do not establish the number of independent movie outcomes.

[The project repository](https://github.com/Jon-Becker/prediction-market-analysis) offers a combined Kalshi and Polymarket archive as a single compressed download of roughly 36 GiB. The research cutoff applies to the published study. The exact date range and RT count in the current downloadable archive remain unverified. No bulk download was performed.

I joined the original local candle tickers to exchange settlement timestamps and compared them with the study cutoff at 22:00 UTC. Phase 6 rows use the final film-only sample after the backfill. These counts measure calendar overlap only.

| Local set | Total | Settled by study cutoff | Later |
|---|---:|---:|---:|
| Candle contracts | 1,111 | 653 | 458 |
| RT events | 92 | 63 | 29 |
| T−14 all / nonfestival films | 70 / 52 | 47 / 35 | 23 / 17 |
| T−10 all / nonfestival films | 72 / 54 | 48 / 36 | 24 / 18 |
| T−7 all / nonfestival films | 76 / 56 | 49 / 37 | 27 / 19 |
| T−5 all / nonfestival films | 71 / 52 | 46 / 34 | 25 / 18 |

Some local events cover television, including KXRTTVPOKERFACE and KXTHELASTOFUSS2. Separate series and theatrical releases before estimating an embargo effect. Local Polymarket data contains 984 rows across 169 event IDs. Matching those to Kalshi requires checking the measurement date, rating source and threshold wording for each event.

## Independent ticker check

The local collector previously required final volume above 100. Removing that rule exposed 30 omitted contracts. The exchange returned bars for 11, including all four missing tickers identified below. Nineteen yielded no bars. No quotes were synthesized. The original 1,111 records remain unchanged.

The [TrevorJS Parquet dataset](https://huggingface.co/datasets/TrevorJS/kalshi-trades/blob/main/README.md) provides a separate metadata check. Its card credits a different Becker name and describes additional API collection. It cannot verify the contents of Jonathan Becker’s release. A [filtered public record](https://datasets-server.huggingface.co/filter?dataset=TrevorJS%2Fkalshi-trades&config=default&split=train&where=%22ticker%22%3D%27KXRTMOANA2-65%27&length=1) agrees with local KXRTMOANA2-65 on title, threshold, result and final volume of 495,567. The score was exactly 65, so “above 65” resolved NO. Final volume was unknown at entry.

I also queried the 63 pre-cutoff event tickers. The server marked its results partial and stopped responding after two pages. Of 200 distinct returned contracts, 196 matched local candles across 23 events and all 196 outcomes agreed. Four tickers were absent from local candles (RTINSIDEOUT2-45, RTKINDS-45, RTREAGAN-90 and RTTERRIFIER3-65). Check for missing bars before assuming they were tradable. These first pages cannot establish full coverage.

## Next experiment

1. Join Kalshi by exact ticker, deduplicate trade IDs and group by event. Search titles and rules for contracts missed by a KXRT prefix filter. Compare conflicts in thresholds, settlement rules and outcomes before merging.
2. Use the [documented trade fields](https://github.com/Jon-Becker/prediction-market-analysis/blob/main/docs/SCHEMAS.md) to measure trailing 1-hour and 24-hour contract volume, signed taker imbalance and time since the last print. Convert cents to dollars once. Freeze all features before decision time. Compare M2 with and without those features on identical events and report paired loss differences clustered by week.
3. At $2,500 and a 3% event cap, a film has at most $75 across strikes. That buys at most 150 contracts at 50 cents before fees. Compare orders with observed size at each price level, include fees in the cash limit and record rejected or partial orders. A large lifetime volume cannot establish an immediate fill. Trade prints alone omit cancellations, resting depth and queue position. Use future prints only for post-trade diagnostics.

