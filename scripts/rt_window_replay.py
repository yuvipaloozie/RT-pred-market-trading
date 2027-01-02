"""Offline S3-NO Protected entry windows with one common, daily UTC ledger.

The caller supplies the window-specific scan panel and embargo flags. The
original planner, fee logic, stop engine and cash reconciliation stay intact.
Only the scan range and the calendar extend past the original study.
"""
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
import json
from types import SimpleNamespace

if __package__:
    from . import audit_paper_timing as audit
else:
    import audit_paper_timing as audit

DAY = audit.DAY
ACCOUNT = "S3-NO Protected"


def _window_calendar(panel):
    """Pass the unfiltered panel to keep idle days in every comparison."""
    if panel.empty:
        raise ValueError("Need a calendar for an empty window")
    return int(panel.entry_ts.min()) // DAY, int(panel.label_ts.max()) // DAY


calendar = _window_calendar


@lru_cache(maxsize=2)
def _bars(original_only):
    """All completed candles, including those after the final entry scan."""
    daily = audit.engine.daily
    extra = {}
    for path in daily.dyn.SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["ticker"] in extra:
                    raise ValueError("Duplicate supplemental candle archive")
                extra[row["ticker"]] = row
    if original_only:
        source = daily.dyn.combined_bars(extra)
    else:
        if __package__:
            from . import rt_window_quotes as quotes
        else:
            import rt_window_quotes as quotes
        source = quotes.bars(extra)
    return {row["ticker"]: daily.ladder(row["candles"]) for row in source}


def _prepare(panel, span, max_age_hours, original_only):
    first, last = span
    if last <= first or not 0 <= max_age_hours <= 24:
        raise ValueError("Invalid daily calendar or entry age")
    dates = [(date(1970, 1, 1) + timedelta(days=i)).isoformat()
             for i in range(first, last + 1)]
    if panel.duplicated(["ticker", "entry_ts"]).any():
        raise ValueError("Duplicate scan")
    rows = list(panel.sort_values(["entry_ts", "event_id", "strike"]).itertuples(index=False))
    audit.verify_settlements(rows)
    bars = _bars(original_only)
    scans, forecasts, bids = defaultdict(list), defaultdict(list), {}
    for r in rows:
        if not (5 <= r.horizon_days <= 30 and
                0 <= r.close_ts - r.entry_ts - DAY*r.horizon_days < DAY and
                first*DAY <= r.entry_ts < min(r.close_ts, r.label_ts) and
                r.label_ts < (last + 1)*DAY and r.opened <= r.snapshot_ts <= r.entry_ts and
                0 <= r.p_s3 <= 1 and all(0 <= ts < r.entry_ts for ts in
                (r.s3_train_ts, r.film_train_ts, r.max_train_ts,
                 getattr(r, "wiki_ts", 0), getattr(r, "production_ts", 0)))):
            raise ValueError(f"Invalid scan, label or training clock for {r.ticker}")
        times, quotes = bars[r.ticker]
        if quotes.get(r.snapshot_ts) != (r.yes_bid, r.yes_ask):
            raise ValueError(f"Quote differs from archive for {r.ticker}")
        if r.entry_ts - r.snapshot_ts > max_age_hours * 3600:
            continue
        scans[r.entry_ts, r.event_id].append(r)
        key = r.ticker, "NO"
        forecasts[key].append((r.entry_ts, round(1-r.p_s3, 4)))
        if key not in bids:
            bids[key] = []
            for ts in times:
                bid = 100*(1-quotes[ts][1])
                if abs(bid-round(bid)) > 1e-6:
                    raise ValueError(f"Sub-cent bid for {r.ticker}")
                if bid > 0:
                    bids[key].append((ts, round(bid)))
    data = SimpleNamespace(bars=bars, forecasts=forecasts, bids=bids, day0=first, dates=dates)
    return data, sorted(scans.items())


def run(panel, depth=100000, calendar=None, max_age_hours=24, original_only=False):
    """Return aggregate statistics, ordered trade legs and daily marked equity."""
    if not __debug__:
        raise RuntimeError("Settlement and ledger checks require assertions")
    if type(depth) is not int or depth <= 0:
        raise ValueError("Depth must be a positive integer")
    span = calendar if calendar is not None else _window_calendar(panel)
    data, scans = _prepare(panel, span, max_age_hours, original_only)
    paths, trades = audit.account(data, scans, ACCOUNT, depth)
    audit.reconcile(data, scans, paths, trades, stop=True)
    horizons = {(ts, event): rows[0].horizon_days for (ts, event), rows in scans}
    for t in trades:
        t["horizon_days"] = horizons[t["entry_ts"], t["event_id"]]
    nav = paths.pop("nav")
    paths.pop("cash")
    paths["dates"] = data.dates
    return paths, trades, nav


def verify_prefix(panel, calendar=None, original_only=False):
    """Hide later scans and prices, flip unsettled outcomes, check earlier ledger."""
    if not __debug__:
        raise RuntimeError("Prefix audit requires assertions")
    span = calendar if calendar is not None else _window_calendar(panel)
    data, scans = _prepare(panel, span, 24, original_only)
    full = audit.account(data, scans, ACCOUNT)
    days = sorted({entry//DAY for (entry, _), _ in scans})
    checks = []
    for day in sorted({days[len(days)*q//4] for q in (1, 2, 3) if days}):
        cut = (day+1)*DAY-1
        past = [(key, [r._replace(outcome_yes=1-r.outcome_yes) if r.label_ts > cut else r
                       for r in group]) for key, group in scans if key[0] <= cut]
        tickers = {r.ticker for _, group in past for r in group}
        bars = {}
        for ticker in tickers:
            times, prices = data.bars[ticker]
            earlier = [ts for ts in times if ts <= cut]
            bars[ticker] = earlier, {ts: prices[ts] for ts in earlier}

        def hide_later(series):
            return {key: [v for v in values if v[0] <= cut]
                    for key, values in series.items() if key[0] in tickers}

        altered = SimpleNamespace(bars=bars, bids=hide_later(data.bids),
                                  forecasts=hide_later(data.forecasts),
                                  day0=data.day0, dates=data.dates)
        test = audit.account(altered, past, ACCOUNT)
        visible = audit.prefix(test, altered, cut)
        if visible != audit.prefix(full, data, cut):
            raise ValueError("Future outcome or price changed earlier orders or equity")
        checks.append(dict(date=data.dates[day-data.day0], scans=len(past),
                           orders=len(visible[0]), exits=len(visible[2])))
    return checks
