"""Recover Kalshi film contracts without altering the frozen research sample."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import json
import re
import threading
import time

import requests

BASE = "https://external-api.kalshi.com/trade-api/v2/"
DEST = Path("data/backfill/kalshi")
LOCAL = threading.local()
LOCK = threading.Lock()
NEXT = 0.


def fetch(path, params=None):
    if not hasattr(LOCAL,"session"):
        LOCAL.session = requests.Session()
    global NEXT
    for attempt in range(10):
        with LOCK:
            time.sleep(max(0., NEXT-time.monotonic()))
            NEXT = time.monotonic() + .32
        try:
            r = LOCAL.session.get(BASE+path, params=params, timeout=12)
            if r.status_code == 429:
                with LOCK:
                    NEXT = max(NEXT, time.monotonic() + float(r.headers.get("Retry-After", 3)))
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 9:
                raise
            time.sleep(min(15, 2**attempt))


def pages(path, field, **params):
    rows, counts, seen = [], [], set()
    while True:
        data = fetch(path, params)
        rows.extend(data[field])
        counts.append(len(data[field]))
        cursor = data.get("cursor")
        if not cursor:
            print(path, params.get("series_ticker"), counts, flush=True)
            return rows
        if cursor in seen:
            raise ValueError("Repeated cursor")
        seen.add(cursor)
        params["cursor"] = cursor


def store(name, rows):
    (DEST/name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")


def ts(iso):
    return int(datetime.fromisoformat(iso.replace("Z","+00:00")).timestamp())


def candle(m):
    ticker = m["ticker"]
    file = DEST/"candles"/(ticker+".json")
    if file.exists():
        return json.loads(file.read_text(encoding="utf8"))
    start = max(ts(m["open_time"]), ts(m["close_time"])-35*86400)
    end = ts(m["close_time"])
    data = fetch("historical/markets/"+ticker+"/candlesticks",
                 dict(start_ts=start,end_ts=end,period_interval=1440))
    if data.get("ticker",ticker) != ticker:
        raise ValueError(ticker)
    bars = []
    for c in data["candlesticks"]:
        p = c.get("price") or {}
        bars.append(dict(ts=c["end_period_ts"], o=p.get("open"), h=p.get("high"), l=p.get("low"),
                         c=p.get("close"), mean=p.get("mean"), bid=(c.get("yes_bid") or {}).get("close"),
                         ask=(c.get("yes_ask") or {}).get("close"), vol=c.get("volume"), oi=c.get("open_interest")))
    if len({c["ts"] for c in bars}) != len(bars):
        raise ValueError(ticker)
    result = {k:m.get(k) for k in ("ticker","event_ticker","series_ticker","title","subtitle","floor_strike",
                                   "strike_type","result","expiration_value","open_time","close_time")}
    result.update(volume=float(m.get("volume_fp") or 0),source_endpoint="historical/markets",candles=bars)
    store(file.relative_to(DEST), result)
    return result


def run():
    (DEST/"candles").mkdir(parents=True,exist_ok=True)
    store("cutoff.json", fetch("historical/cutoff"))
    store("series.json", [s for s in fetch("series")["series"]
                          if re.search("Rotten Tomatoes|Tomatometer",s["title"],re.I)])
    events = pages("events","events",series_ticker="KXRT",limit=200)
    store("events.json",events)
    raw = pages("historical/markets","markets",series_ticker="KXRT",limit=1000)
    current = pages("markets","markets",series_ticker="KXRT",limit=1000)
    markets = {m["ticker"]:dict(m,series_ticker="KXRT") for m in current+raw}
    store("markets.json",list(markets.values()))
    supplement()


def supplement():
    markets = {m["ticker"]:m for m in json.loads((DEST/"markets.json").read_text(encoding="utf8"))}
    original = json.loads(Path("data/kalshi_rt_markets.json").read_text(encoding="utf-8-sig"))
    known = {m["ticker"] for m in original}
    prime = [m for m in original if m["ticker"].startswith("KXRTPRIMATE-")]
    with ThreadPoolExecutor(5) as pool:
        prime_rows = list(pool.map(candle, prime))
    write_bars("prime_candles.jsonl", prime_rows)
    missing = [m for m in markets.values() if m["ticker"] not in known and m.get("result") in ("yes","no")
               and "2026-01-01" <= m.get("settlement_ts","") < "2026-10-30"]
    for m in missing:
        if re.fullmatch(r"[0-9]+%", str(m.get("expiration_value"))):
            m["raw_expiration_value"] = m["expiration_value"]
            m["expiration_value"] = m["expiration_value"][:-1]
    store("missing_markets.json",missing)
    print("missing",len(missing),len({m["event_ticker"] for m in missing}),flush=True)
    valid = [m for m in missing if m.get("strike_type")=="greater" and m.get("floor_strike") is not None
             and str(m.get("expiration_value")).isnumeric() and ts(m["open_time"]) < ts(m["close_time"])
             and (float(m["expiration_value"]) > float(m["floor_strike"])) == (m["result"]=="yes")]
    print("validated",len(valid),len({m["event_ticker"] for m in valid}),flush=True)
    store("validated_markets.json", valid)
    store("excluded_markets.json", [m for m in missing if m not in valid])
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(candle, reversed(valid)))
    write_bars("candles.jsonl", rows)


def write_bars(name, rows):
    (DEST/name).write_text("".join(json.dumps(c)+"\n" for c in rows),encoding="utf8")
    print("retrieved",len(rows),sum(bool(c["candles"]) for c in rows))


if __name__ == "__main__":
    run()
