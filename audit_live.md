# Live execution and dashboard audit

Scope includes working-tree edits over 13282a8. Source locations below are relative to src/rt_quant unless prefixed by dashboard. The DuckDB checks used a read-only connection. No new scan or settlement was run for this review.

## The existing ledger cannot establish execution quality

At the latest recorded scan (2026-12-21 00:13:58 UTC, 16 events and 4 signals), the ledger contained 42 void orders, 12 open tickets and zero settlements. All open tickets were created at 2026-12-20 02:41:35 UTC.

| Sleeve | Open tickets | Distinct events | Stake | Taker contracts | Sum of executable quantities |
|---|---:|---:|---:|---:|---:|
| S3 pure two-strike | 8 | 4 | $120 | 221.4214 | 0 |
| S3 pure one-strike | 4 | 4 | $120 | 231.4384 | 0 |

Every open row has zero requested quantity, zero available depth and 100% fill ratio. This matches the migration defaults in execution/paper_ledger.py lines 302–310. Historical depth is unknown. These rows do not demonstrate that the books were empty. Quarantine legacy fills from prospective execution statistics and keep the original records. Portfolio A and B have no recorded orders. Compare sleeves on paired movie outcomes, aggregating strikes within each movie. Twelve tickets cannot support twelve independent observations.

~~~sql
SELECT sleeve_id, status, count(*), count(DISTINCT event_ticker),
       sum(stake_usd), sum(n_contracts_taker), sum(requested_qty),
       sum(executable_qty), min(fill_ratio), max(available_depth)
FROM paper_orders GROUP BY ALL;
~~~

## Findings in priority order

1. **Critical · Empty books still earn or lose simulated P&L.** execution/paper_ledger.py lines 68–90, 597–604, 729–736 and 820–830 assign full contracts when depth is zero. Settlement pays on those contracts even with a reported zero fill ratio. Missing depth can also imply full execution. The helper divides by price, while the ledger divides by price plus fee. With $30 at $0.50, it requests 60 contracts even though a positive fee makes 60 unaffordable. Compute fee-inclusive quantity once, persist actual fills separately from signals and require zero exposure for empty or unverified depth. Test both placement paths and settlement.
2. **Critical · Three price levels receive the best price.** ingestion/kalshi_live.py lines 162–168 sum the first three levels. The ledger charges one quote. A hypothetical ask ladder of 5 at $0.50, 10 at $0.53 and 15 at $0.56 costs $16.20 for 30, versus $15 modeled before fees. The $0.04 per-contract difference exceeds the $0.03 eligibility threshold. Restrict size to best-level depth or walk the book with marginal edge checks. Preserve raw levels, timestamps and order-size weighted costs.
3. **High · Decision time is backdated.** execution/scanner.py lines 58–80, 92–175, 227–258 stamp orders with scan start before settlement, discovery and enrichment. ingestion/kalshi_live.py lines 445–454 can combine a fresh side with an earlier quote, and models/live_s3.py line 617 clips a crossed spread to zero. Record acquisition, decision and simulated execution separately. Refresh both sides after inference, reject stale or crossed quotes and recheck eligibility before booking.
4. **High · Maker results assume immediate fills.** execution/paper_ledger.py lines 604, 736 and 820–830 book a parallel maker quantity and settle it without observing trade-through or queue priority. Label this as hypothetical price improvement, separate from measured performance. Require time-stamped fill evidence and applicable costs before comparing maker with taker returns.
5. **High · No aggregate cash reservation.** execution/paper_ledger.py lines 338–361, 559 and 681 size off starting funds plus realized P&L. At 34 simultaneous full-cap events this permits 102% exposure. Current observed exposure is 12% per active sleeve. Reserve fee-inclusive exposure atomically per sleeve, enforce remaining cash and test simultaneous opportunities. Wrap both ladder legs in a transaction so a partial insert cannot block retry via the event guard.
6. **Medium · Working-tree dashboard can mislabel strategy and capital.** dashboard/src/components/KovaultOverview.tsx lines 72–75 and 350 substitute primary capital for a missing selected sleeve and display generic Kelly sizing. Portfolio A uses flat 3% sizing in execution/scanner.py lines 284–310, yet execution/paper_ledger.py lines 890 and 923 return the default 0.15 multiplier. Expose a sizing method per sleeve and disable unavailable choices. PaperLedgerView.tsx line 218 renders warnings only for low_depth, leaving legacy defaults unmarked.
7. **Medium · API loses order identity and can return stale signals.** app/api_server.py lines 101–111 and 125–139 select the last nonempty snapshot and reduce descending orders to one per event across four sleeves. The last row wins, potentially the oldest. Return arrays keyed by event and sleeve, distinguish latest attempt from data timestamp, and clear actionable signals after an empty scan. Scanner lines 234–251 also attach the first candidate to every ladder order ID. Return the persisted row for each ID. Test two strikes, multiple sleeves and an empty subsequent scan.
8. **Medium · Historical series can change silently.** app/api_server.py lines 194–218 fall back from s3_t14_trades.parquet to kelly_trades_taker.parquet. Require explicit strategy, horizon, model version and dataset fingerprint on the chart, or report missing results.

Before restarting prospective evaluation, unit-test missing, empty, partial and full depth on YES and NO. Verify filled cost equals reserved risk, unfilled orders cannot settle, and a repeated scan cannot duplicate an event. Freeze a new cohort ID and retain rejected signals, latency, unfilled opportunities and actual settlement timestamps. Measure net P&L per eligible event alongside conditional returns on fills to avoid hiding selection effects.
