"""Prospective RT comparison. Public market reads and local paper entries only.

Run from the project root. Preview never records a decision or advances a stop.
"""
import argparse
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from math import floor
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
if __package__:
    from . import prospective_ledger as ledger, four_scanner as feed, sizing_grid as grid
else:
    import prospective_ledger as ledger, four_scanner as feed, sizing_grid as grid

DAY = feed.DAY
model = feed.model
k = feed.k


def _rank(rows, strategy):
    # Share the exact replay filter, EV ranking, tie break and half-Kelly weights.
    is_s3 = strategy in ledger.S3_CAPS
    cap = ledger.S3_CAPS.get(strategy, 3000)
    choices = [c for r in rows if (c := grid._candidate(
        r, not is_s3, "S3-NO" if is_s3 else strategy, .03, .03, .50, cap, 35, 92, 6))]
    choices.sort(key=lambda c: (-c[0], c[2].strike, c[2].ticker))
    return model._legs(choices[:2], cap)


@lru_cache(maxsize=1)
def _paper_panel():
    """A research rebuild must never replace the prospective calibration sample."""
    manifest = json.loads(Path("data/paper_s3_inputs.json").read_bytes())
    if manifest["panel"] not in manifest["hashes"]:
        raise ValueError("Unsigned paper calibration input")
    for path, digest in manifest["hashes"].items():
        if model.early.digest(Path(path)) != digest:
            raise ValueError(f"Frozen S3 input changed: {path}")
    return model.duckdb.read_parquet(manifest["panel"]).df(), manifest["run_id"]


def _forecast(rows, article):
    first = rows[0]
    entry, close = first.entry_ts, model._day(first.close_ts)
    panel, run = _paper_panel()
    records = {}
    if article and model._name(article) == model._name(first.title):
        for h in (14, 7):
            if (close-timedelta(days=h-1)).timestamp() < entry:
                records[h] = model._safe_record(article, close, h, True)
    meta = model._s3(panel, rows, round((first.close_ts-entry)/DAY), records, original_order=True)
    if max(meta["film_train_ts"], meta["s3_train_ts"]) >= entry:
        raise ValueError("Forecast included information from the future")
    return dict(meta, run_id=run, sources={str(h): r["source"] for h,r in records.items() if r})


def decisions(events, state, checks, articles, changes, now, warnings):
    result = []
    for event, (title, close, markets) in sorted(events.items(), key=lambda item:(item[1][1],item[0])):
        meta = dict(rt_checked=False, reviews=None, rt_url=None, festival=None)
        meta.update(checks.get((event,title,close), {}))
        mean = feed.market_ladder_to_beta([(r["strike"], r["mid_price"]) for r in markets]).mean_score
        meta.update(markets=markets, implied_mean=round(float(mean),2))
        prior = [d["meta"] for d in reversed(state["decisions"]) if d["strategy"]=="A2" and
                 d["event_id"]==event and 5*DAY<=d["close_ts"]-d["entry_ts"]<=14*DAY]
        reason = feed.gate(meta, prior, close-now)
        a2, s3, unavailable = [], {}, None
        if not reason:
            rows = [SimpleNamespace(**r, event_id=event, title=title, entry_ts=now,
                                    embargo_proxy_ok=True, live_drift=changes.get(r["ticker"],0.)
                                    if .05<=r["mid_price"]<=.95 else 0.) for r in markets]
            a2 = _rank(rows, "A2")
            if a2:
                try:
                    meta.update(_forecast(rows, articles.get(event)))
                    s3 = {s: _rank(rows, s) for s in ledger.S3_CAPS}
                except Exception as exc:
                    # Missing ML inputs must not affect A2 or block existing exits.
                    unavailable = "S3 model unavailable"
                    warnings.append(f"{event} {unavailable} ({type(exc).__name__})")
        for strategy in ledger.STRATEGIES:
            is_s3 = strategy in ledger.S3_CAPS
            legs = s3.get(strategy, []) if is_s3 else a2
            why = reason or (unavailable if is_s3 else None)
            result.append(dict(strategy=strategy, event_id=event, title=title, close_ts=close,
                               reason=why or ("Eligible" if legs else "No qualifying contract"),
                               legs=legs, meta=meta))
    return json.loads(json.dumps(result, allow_nan=False, default=lambda x:x.item()))


def _quote(ticker, ask, ts, close):
    # The NO sale price is the complementary YES ask. Round bids down.
    if ask is None or not 0 < ask <= 1 or ts >= close:
        return None
    return dict(ticker=ticker, no_bid=floor((1-ask)*100+1e-8)/100, quote_ts=ts,
                active=True, close_ts=close)


def _held(ticker, close):
    """Inspect contracts missing from two-sided discovery, including one-sided books."""
    try:
        market = k.fetch_market_status(ticker)
    except Exception:
        item = k._get_json("historical/markets/"+ticker)["market"]
        market = dict(item, settled_at=item.get("settlement_ts") or item.get("settlement_time"),
                      yes_ask=k._parse_prob(item,"yes_ask_dollars","yes_ask"))
    now = int(time.time())
    if market["status"]=="finalized":
        ts = k._parse_iso_ts(market.get("settled_at"))
        if not ts or ts>now or market.get("result") not in ("yes","no"):
            raise ValueError("Missing or invalid settlement")
        return None, dict(ticker=ticker, status="finalized", result=market["result"], settlement_ts=ts)
    if market["status"] in ("active","open"):
        return _quote(ticker, market.get("yes_ask"), now, close), None
    return None, None


def _monitor(state, events, warnings):
    quotes, settlements = {}, []
    for _, close, rows in events.values():
        for r in rows:
            q = _quote(r["ticker"],r["yes_ask"],r["snapshot_ts"],close)
            if q:
                quotes[r["ticker"]] = q
    held = {t["ticker"]:t["close_ts"] for t in state["trades"] if t["status"]=="open"}
    for ticker in sorted(held.keys()-quotes.keys()):
        try:
            quote, settled = _held(ticker, held[ticker])
            if quote:
                quotes[ticker] = quote
            elif settled:
                settlements.append(settled)
            else:
                warnings.append(f"{ticker} awaiting a fresh bid or settlement")
        except Exception as exc:
            warnings.append(f"Position update unavailable for {ticker} ({type(exc).__name__})")
    return list(quotes.values()), settlements


def _research(events, start, warnings):
    watch = {i:v for i,v in events.items() if 5*DAY<=v[1]-start<=14*DAY}
    checks, articles, changes = {}, {}, {}
    with ThreadPoolExecutor(5) as pool:
        pending = {i:pool.submit(feed.check,v) for i,v in watch.items()}
        for i, task in pending.items():
            try:
                checks[(i,*watch[i][:2])] = task.result()
            except Exception as exc:
                warnings.append(f"{i} review check unavailable ({type(exc).__name__})")
        clean = [i for (i,_,_),meta in checks.items() if meta["reviews"]==0]
        pending = {i:pool.submit(model.resolve_article,*watch[i][:2]) for i in clean}
        tickers = [r["ticker"] for i in clean for r in watch[i][2]]
        changes = dict(zip(tickers,pool.map(feed.drift,tickers)))
        for i, task in pending.items():
            try:
                articles[i] = task.result()
            except Exception as exc:
                warnings.append(f"{i} no article revision ({type(exc).__name__})")
    return checks, articles, changes


def scan(daily=False, db=ledger.DB, preview=False):
    start = int(time.time())
    state = ledger.snapshot(db)
    if daily and not preview and state["last_scan"] and state["last_scan"]["ts"]//DAY==start//DAY:
        return state
    warnings = []
    try:
        events = feed.discover()
        checks, articles, changes = _research(events,start,warnings)
        events = feed.discover() if checks else events
    except Exception as exc:
        # A discovery outage cannot disable monitoring of previously bought contracts.
        if not any(t["status"]=="open" for t in state["trades"]):
            raise
        warnings.append(f"Entry discovery unavailable ({type(exc).__name__})")
        events, checks, articles, changes = {}, {}, {}, {}
    quotes, settlements = _monitor(state,events,warnings)
    if not events and not quotes and not settlements:
        raise RuntimeError("No usable market updates. Retaining prior scan.")
    now = int(time.time())
    items = decisions(events,state,checks,articles,changes,now,warnings)
    if preview:
        return items
    scan_id = "daily-"+str(now//DAY) if daily else uuid4().hex
    metadata = dict(started_at=start,warnings=warnings,source="daily" if daily else "manual")
    return ledger.record_scan(scan_id,now,items,settlements,db,metadata,quotes=quotes)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["report","preview","scan","daily"])
    action = parser.parse_args().action
    if action=="preview":
        for d in scan(preview=True):
            print(d["title"],d["strategy"],d["reason"],[x["ticker"] for x in d["legs"]])
    else:
        result = ledger.snapshot() if action=="report" else scan(daily=action=="daily")
        print(json.dumps(dict(accounts=result["accounts"],scans=result["scans"],
                              last=(result["last_scan"] or {}).get("meta")),indent=2))
