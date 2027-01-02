"""Optional public Kalshi daily-bar repair. Never overwrite the original archive."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import threading
import time

import requests

TARGET = Path("data/rt_window_extra.jsonl")
CACHE = Path(".venv/rt_window_bars")
LOCAL = threading.local()
LOCK = threading.Lock()
NEXT = 0.


def ts(date):
    return int(datetime.fromisoformat(date.replace("Z","+00:00")).timestamp())


def fetch(m):
    global NEXT
    ticker=m["ticker"]
    if not ticker.replace("-","").isalnum():
        raise ValueError(ticker)
    path=CACHE/(ticker+".json")
    endpoint="historical/markets"
    if path.exists():
        cached=json.loads(path.read_bytes())
        if not cached["source_endpoint"].startswith("series/") or cached.get("schema")==2:
            return cached
        endpoint=cached["source_endpoint"]
    start=max(ts(m["open_time"]),ts(m["close_time"])-42*86400)
    end=ts(m["close_time"])
    if not hasattr(LOCAL,"session"):
        LOCAL.session=requests.Session()
    for attempt in range(7):
        with LOCK:
            time.sleep(max(0,NEXT-time.monotonic()))
            NEXT=time.monotonic()+.42
        try:
            response=LOCAL.session.get("https://external-api.kalshi.com/trade-api/v2/"+endpoint+"/"
                +ticker+"/candlesticks",params=dict(start_ts=start,end_ts=end,period_interval=1440),timeout=12)
            if response.status_code==404:
                if endpoint=="historical/markets" and m.get("series_ticker"):
                    endpoint="series/"+m["series_ticker"]+"/markets"
                    continue
                return None
            response.raise_for_status()
            payload=response.json()
            break
        except requests.RequestException:
            time.sleep(min(12,2**attempt))
    else:
        print("failed",ticker,flush=True)
        return None
    if payload.get("ticker",ticker)!=ticker:
        raise ValueError(ticker)
    def price(book,field):
        data=book or {}
        return data.get(field+"_dollars",data.get(field))
    bars=[]
    for c in payload["candlesticks"]:
        p=c.get("price") or {}
        if start<=c["end_period_ts"]<=end:
            bars.append(dict(ts=c["end_period_ts"],o=price(p,"open"),h=price(p,"high"),l=price(p,"low"),
                             c=price(p,"close"),mean=price(p,"mean"),bid=price(c.get("yes_bid"),"close"),
                             ask=price(c.get("yes_ask"),"close"),vol=c.get("volume_fp",c.get("volume")),oi=c.get("open_interest_fp",c.get("open_interest"))))
    if len({b["ts"] for b in bars})!=len(bars):
        raise ValueError(ticker)
    keys=("ticker","event_ticker","series_ticker","title","subtitle","floor_strike","strike_type",
          "result","expiration_value","open_time","close_time")
    record={k:m.get(k) for k in keys}
    record.update(candles=bars,source_endpoint=endpoint,schema=2)
    path.write_text(json.dumps(record),encoding="utf8")
    return record


def run():
    CACHE.mkdir(exist_ok=True)
    markets=[json.loads(line) for line in Path("data/pit_store/rt_window_missing.jsonl").read_bytes().splitlines()]
    markets=[m for m in markets if m["event_ticker"]!="RTCIVILWAR"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(fetch,markets))
    rows=[json.dumps(r) for r in results if r and r["candles"]]
    print(len(rows),"with bars of",len(markets),"requested",sum(r is None for r in results),"unavailable")
    if rows and (not TARGET.exists() or len(rows)>=len(TARGET.read_bytes().splitlines())):
        TARGET.write_text("\n".join(rows)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
