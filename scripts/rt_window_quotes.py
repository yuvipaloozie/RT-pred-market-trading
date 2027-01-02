"""Daily Kalshi film quotes, T-30 through the close, with settlement labels.

The daily grid includes unopened strikes and adverse observations. Only the
latest completed daily candle can qualify, even if an older quote was valid.
After close the contract is no longer tradable. Retain the individual payout
time and the event-level maximum settlement clock for model training.
"""
import json
import math
import re
from bisect import bisect_right
from pathlib import Path

import pandas as pd

from . import dynamic_inputs as dyn

DAY = 86400
EXTRA = Path("data/rt_window_extra.jsonl")


def _combine(old, new):
    """Do not replace a historical record even if the API revised a candle."""
    for key in ("ticker", "event_ticker"):
        if old[key] != new[key]:
            raise ValueError("Mismatched candle identity")
    observed = {int(c["ts"]): c for c in old["candles"]}
    if len(observed) != len(old["candles"]):
        raise ValueError("Repeated original candle time")
    fresh = {int(c["ts"]): c for c in new["candles"]}
    if len(fresh) != len(new["candles"]):
        raise ValueError("Repeated supplemental candle time")
    return dict(old, candles=sorted((fresh | observed).values(), key=lambda c:c["ts"]))


def bars(extra, supplement=EXTRA):
    recovered = {}
    if supplement is not None and Path(supplement).exists():
        with Path(supplement).open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["ticker"] in recovered:
                    raise ValueError("Duplicate recovered contract")
                recovered[r["ticker"]] = r
    for r in dyn.combined_bars(extra):
        match = recovered.pop(r["ticker"], None)
        yield _combine(r, match) if match else r
    yield from recovered.values()


def _film(m):
    if m.get("expiration_value") in ("", None, "DOA") or m.get("strike_type") != "greater":
        return False
    if re.search(r"\bseason\s+\d+|^(the acolyte|duster) rotten tomatoes", m["title"], re.I):
        return False
    score, strike = float(m["expiration_value"]), float(m["floor_strike"])
    if not 0 <= score <= 100 or (score > strike) != (m["result"] == "yes"):
        raise ValueError("Invalid score or contract outcome for " + m["ticker"])
    return True


def _observation(candles, times, start, entry):
    if entry < start:
        return {"status":"unlisted"}
    index = bisect_right(times, entry) - 1
    if index < 0 or times[index] < start:
        return {"status":"no_bar"}
    c = candles[index]
    ts = int(c["ts"])
    row = dict(snapshot_ts=ts)
    if ts < entry - DAY:
        return dict(row, status="stale")
    if any(c.get(k) in (None,"") for k in ("bid","ask")):
        return dict(row, status="missing_side")
    bid, ask = float(c["bid"]), float(c["ask"])
    if not 0 < bid <= ask < 1:
        return dict(row, status="invalid_market")
    # Null volume is distinct from a zero-volume day.
    vol = float(c["vol"]) if c.get("vol") not in (None,"") else None
    return dict(row, status="ok", yes_bid=bid, yes_ask=ask, mid_price=round((bid+ask)/2, 4),
                spread=round(ask-bid, 6), volume=vol)


def _summary(day):
    listed = day.loc[day.entry_ts >= day[["opened","created_ts"]].max(axis=1)]
    quoted = day.loc[day.status == "ok"]
    def median(series):
        return round(float(series.median()), 4) if series.notna().any() else None
    age = (quoted.entry_ts - quoted.snapshot_ts) / 3600
    volume = quoted.volume.dropna()
    return dict(listed_films=listed.event_id.nunique(), quoted_films=quoted.event_id.nunique(),
                listed=len(listed), quotes=len(quoted), age_hours=median(age),
                spread_cents=median(quoted.spread*100), volume=median(volume),
                zero_volume_pct=round(float((volume == 0).mean()*100), 2) if len(volume) else None,
                fresh6h=int((age<=6).sum()), tight5c=int((quoted.spread<=.05).sum()),
                positive_volume=int((volume>0).sum()), volume_observed=len(volume),
                statuses=day.status.value_counts().to_dict())


def _coverage(daily, inventory):
    pure = daily.loc[daily.is_festival_premiere == 0]
    last = daily.loc[daily.horizon_days == 0]
    lag = (last.settlement_ts - last.close_ts) / 3600
    return dict(films=daily.event_id.nunique(), contracts=len(last),
                nonfestival_films=pure.event_id.nunique(), nonfestival_contracts=pure.ticker.nunique(),
                unknown_films=daily.loc[daily.is_festival_premiere.isna()].event_id.nunique(),
                missing_contracts=int(inventory.first_ts.isna().sum()),
                delayed_first_bar=int((inventory.first_ts - inventory.window_start > DAY).sum()),
                settlement_lag_median_hours=round(float(lag.median()), 4),
                settlement_lag_max_hours=round(float(lag.max()), 4),
                days={str(h):_summary(day) for h,day in pure.groupby("horizon_days",sort=False)})


def _inputs(supplement):
    with (dyn.DATA/"kalshi_rt_markets.json").open(encoding="utf-8-sig") as f:
        markets = {m["ticker"]:m for m in json.load(f)
                   if m.get("settlement_ts") and m.get("result") in ("yes","no")}
    movies = dyn.duckdb.read_parquet(str(dyn.STORE/"movies.parquet")).df()
    flags = movies.set_index("movie_id").is_festival_premiere.to_dict()
    extra = dyn.recovered(markets, flags)
    labels = {}
    for m in markets.values():
        e = m["event_ticker"]
        labels[e] = max(labels.get(e, 0), math.ceil(dyn.p6._ts(m["settlement_ts"])))
    markets = {t:m for t,m in markets.items() if _film(m)}
    source = {}
    for r in bars(extra, supplement):
        t = r["ticker"]
        if t not in markets:
            continue
        if r["event_ticker"] != markets[t]["event_ticker"] or t in source:
            raise ValueError("Repeated or mismatched " + t)
        source[t] = r["candles"]
    return markets, flags, labels, source


def _needs_repair(times, start, close):
    """Cover the ten-day drift lookback at T-30 and allow for daylight saving."""
    if not times or times[0] > max(start,close-40*DAY)+DAY or times[-1] < close-DAY:
        return True
    return any(b-a>26*3600 and b>close-40*DAY for a,b in zip(times,times[1:]))


def write_requests():
    """Build the optional exchange repair queue from the original export only."""
    markets, _, _, source = _inputs(None)
    pending = []
    for t,m in markets.items():
        start = max(dyn.p6._ts(m["open_time"]), dyn.p6._ts(m["created_time"]))
        close = int(dyn.p6._ts(m["close_time"]))
        times = sorted(c["ts"] for c in source.get(t,[]) if start<=c["ts"]<=close)
        if _needs_repair(times,start,close):
            pending.append(json.dumps(m))
    path = dyn.STORE/"rt_window_missing.jsonl"
    path.write_text("".join(line+"\n" for line in pending),encoding="utf8")
    print(len(pending), "contracts queued", path)


def load(return_daily=False, *, original_only=False, supplement=EXTRA):
    """Return decision rows, aggregate coverage and optionally the full status grid."""
    markets, flags, labels, source = _inputs(None if original_only else supplement)
    rows, inventory, history = [], [], {}
    for t,m in markets.items():
        e, movie = m["event_ticker"], "kalshi:"+m["event_ticker"]
        close = int(dyn.p6._ts(m["close_time"]))
        opened = dyn.p6._ts(m["open_time"])
        created = dyn.p6._ts(m["created_time"])
        start = max(opened,created)
        settlement = math.ceil(dyn.p6._ts(m["settlement_ts"]))
        if not start < close < settlement:
            raise ValueError("Invalid trading clock for "+t)
        candles = sorted([x for x in source.get(t,[]) if start<=x["ts"]<=close], key=lambda x:x["ts"])
        times = [x["ts"] for x in candles]
        if len(set(times)) != len(times):
            raise ValueError("Repeated candle time for "+t)
        history[t] = candles
        inventory.append(dict(first_ts=times[0] if times else None,
                              window_start=max(start, close-30*DAY)))
        info = dict(venue="kalshi",event_id=e,movie_id=movie,title=dyn.p6.normalize_movie_title(m["title"]),
                    ticker=t,strike=float(m["floor_strike"]),close_ts=close,
                    outcome_yes=int(m["result"]=="yes"),actual_score=float(m["expiration_value"]),
                    label_ts=labels[e],is_festival_premiere=flags.get(movie),
                    opened=opened,created_ts=created,settlement_ts=settlement)
        for h in range(30,-1,-1):
            entry = close-h*DAY
            quote = _observation(candles,times,start,entry)
            if t=="KXRT-INS-75":  # Same exclusion as dynamic_inputs, different closing day.
                quote = {"status":"schedule_conflict"}
            rows.append(dict(info,horizon_days=h,entry_ts=entry,**quote))
    daily = pd.DataFrame(rows)
    # Legacy contracts sometimes closed seconds apart. Align valid ladder
    # snapshots to the earliest scan and never admit a newer observation.
    ok = daily.status.eq("ok")
    daily.loc[ok,"entry_ts"] = daily.loc[ok].groupby(["event_id","horizon_days"]).entry_ts.transform("min")
    late = ok & (daily.snapshot_ts > daily.entry_ts)
    daily.loc[late,"status"] = "late_for_ladder"
    daily.loc[late,["snapshot_ts","yes_bid","yes_ask","mid_price","spread","volume"]] = None
    ok = daily.status.eq("ok")
    daily.loc[ok,"live_drift"] = [
        dyn.drift(history[r.ticker],r.entry_ts) if .05<=r.mid_price<=.95 else 0.
        for r in daily.loc[ok].itertuples()]
    raw = daily.loc[ok & daily.horizon_days.ge(5) & daily.is_festival_premiere.notna()].copy()
    raw["snapshot_ts"] = raw.snapshot_ts.astype("int64")
    raw["is_festival_premiere"] = raw.is_festival_premiere.astype("int64")
    raw = raw.drop(columns=["created_ts","settlement_ts","status"]).reset_index(drop=True)
    coverage = _coverage(daily, pd.DataFrame(inventory))
    return (raw, coverage, daily) if return_daily else (raw, coverage)


if __name__ == "__main__":
    write_requests()

