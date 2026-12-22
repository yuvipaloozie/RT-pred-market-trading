# Kalshi film recovery

The retrieval script queries the public exchange API. It follows every cursor, retries HTTP errors, bounds request rate and caches individual candle responses. Previously saved candles are reused on reruns. Run with Python and requests from the project root.

    python scripts/backfill_kalshi.py

[Kalshi’s historical data guide](https://docs.kalshi.com/getting_started/historical_data) explains the split between the two feeds. At retrieval, [the cutoff](https://external-api.kalshi.com/trade-api/v2/historical/cutoff) for settlements and trades was October 30, 2026 at 00:00 UTC. The live markets feed alone therefore omitted earlier settled contracts.

- [Historical KXRT markets](https://external-api.kalshi.com/trade-api/v2/historical/markets?series_ticker=KXRT&limit=1000) returned two pages of 1,000 and 348 rows. [Live markets](https://external-api.kalshi.com/trade-api/v2/markets?series_ticker=KXRT&limit=1000) returned 542. Every one of the [116 KXRT events](https://external-api.kalshi.com/trade-api/v2/events?series_ticker=KXRT&limit=200) had market records. Public endpoints cannot prove that no deleted listings ever existed.
- Across 18,246 public series, 179 titles matched Rotten Tomatoes or Tomatometer. All 179 tickers already appeared in the local series inventory. This recovery targets the missing KXRT listings and Primate. It does not reindex all older single-film series.
- Relative to the original local metadata, 1,196 resolved contracts across 76 events were absent between January 1 and the cutoff. Of these, 1,164 contracts across 74 events settled before October. The remaining two events were Digger and Verity.
- Use validated_markets.json for the 1,181 exact-score contracts across 75 events. The original market feed remains in markets.json. Moana’s 33% parses as 33, consistent with all 21 outcomes. Scream 7’s “Above 32” and YES at 32, NO at 35 only imply a score of 33 or 34. The 15 contracts are in excluded_markets.json. No value was imputed.
- candles.jsonl covers daily bars from listing or 35 days before close, whichever is later. prime_candles.jsonl supplements the 11 original Primate contracts with no local bars. Use their existing original metadata. Bar volume and final volume cannot establish order book depth. Individual contract exports under candles/ are a resumable cache.
- A [historical trades probe](https://external-api.kalshi.com/trade-api/v2/historical/trades?ticker=KXRT-MER-27&limit=2) returned January prints and a nonempty cursor. No full trade tape was downloaded.
