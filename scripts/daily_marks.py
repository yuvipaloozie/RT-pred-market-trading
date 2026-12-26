"""End-of-day UTC marks on the frozen fills. No order re-sizing or new trades."""
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if __package__:
    from . import dynamic_inputs as dyn
else:
    import dynamic_inputs as dyn

DAY = 86400
START = 10000
DATA = Path("data")


def ladder(candles):
    """Index valid completed YES quotes. Keep boundary prices for near-certain markets."""
    prices = {}
    for bar in candles:
        if any(bar.get(key) in (None, "") for key in ("bid", "ask")):
            continue
        bid, ask = float(bar["bid"]), float(bar["ask"])
        if not 0 <= bid <= ask <= 1:
            continue
        ts = int(bar["ts"])
        if prices.setdefault(ts, (bid, ask)) != (bid, ask):
            raise ValueError("Conflicting marks")
    return sorted(prices), prices


def mark(index, ts, trade):
    times, prices = index
    i = bisect_right(times, min(ts, trade["close_ts"])) - 1
    if i < 0 or times[i] < trade["snapshot_ts"]:
        return trade["price"], trade["price"], "fallback", None
    bid, ask = prices[times[i]]
    if trade["side"] == "NO":
        bid, ask = 1-ask, 1-bid
    age = ts-times[i]
    return (bid+ask)/2, bid, "fresh" if age <= DAY else "stale", age


def metrics(nav, cash, dates):
    daily = pd.Series(nav, index=pd.to_datetime(dates))
    returns = daily.pct_change().fillna(daily.iloc[0]/START-1)
    weekly = daily.resample("W-SUN").last()
    wr = weekly.pct_change().fillna(weekly.iloc[0]/START-1)
    dd = 1-daily/daily.cummax().clip(lower=START)
    cagr = (nav[-1]/START)**(365.25/len(nav))-1
    def ratio(a, b):
        return float(a/b) if b > 0 else None
    return dict(return_pct=100*(nav[-1]/START-1), cagr_pct=100*cagr,
                vol_pct=100*returns.std()*np.sqrt(365.25),
                sharpe=ratio(returns.mean()*np.sqrt(365.25), returns.std()),
                weekly_sharpe=ratio(wr.mean()*np.sqrt(52), wr.std()),
                sortino=ratio(returns.mean()*np.sqrt(365.25), np.sqrt((returns.clip(upper=0)**2).mean())),
                calmar=ratio(cagr, dd.max()), max_dd_pct=100*dd.max(),
                trough=dd.idxmax().date().isoformat(),
                worst_day_pct=100*returns.min(), best_day_pct=100*returns.max(),
                avg_exposure_pct=100*(1-cash/daily).mean())


def replay(trades, bars, days):
    """Book stakes on entry, pay out once per settlement. Open legs valued separately."""
    n = len(days)
    flows, locked = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    mid, bid = np.zeros(n), np.zeros(n)
    counts = Counter()
    max_age = 0
    ticks = set()
    for t in trades:
        ticker = t["ticker"]
        qty = t["qty"]
        stake = round(t["stake"]*100)
        if (ticker in ticks or t["side"] not in ("YES", "NO") or
                not t["snapshot_ts"] <= t["entry_ts"] < t["label_ts"] or
                stake != round((qty*t["price"]+t["fee"])*100) or
                round(t["pnl"]*100) != 100*qty*t["win"]-stake):
            raise ValueError(f"Invalid trade {ticker}")
        ticks.add(ticker)
        a, b = (t[k]//DAY-days[0] for k in ("entry_ts", "label_ts"))
        if not 0 <= a <= b < n:
            raise ValueError("Trade outside calendar")
        flows[a] -= stake
        flows[b] += qty*t["win"]*100
        locked[a:b] += stake
        for i in range(a, b):
            m, q, tag, age = mark(bars[ticker], (days[i]+1)*DAY-1, t)
            counts[tag] += 1
            max_age = max(age or 0, max_age)
            mid[i] += qty*m
            bid[i] += qty*q

    cash = (START*100+np.cumsum(flows))/100
    nav, bid_nav, settled = (np.round(cash+x, 6) for x in (mid, bid, locked/100))
    if cash.min() < 0 or np.any(bid_nav > nav) or round(cash[-1]*100) != round(100*(START+sum(t["pnl"] for t in trades))):
        raise ValueError("Unreconciled portfolio")
    total = sum(counts.values())
    return dict(nav=nav.tolist(), bid_nav=bid_nav.tolist(), settled_nav=settled.tolist(),
                cash=cash.tolist(), coverage=dict(leg_days=total, fresh=counts["fresh"],
                stale=counts["stale"], fallback=counts["fallback"], max_quote_age_hours=max_age/3600,
                fresh_pct=100*counts["fresh"]/total if total else None))


def run():
    panel = DATA/"pit_store/dynamic_pure.parquet"
    archives = [DATA/"kalshi_rt_candles.jsonl", DATA/"phase6_extra_candles.jsonl", *dyn.SUPPLEMENT[1:]]
    hashes = {path.as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in
              [DATA/"early.json", DATA/"dynamic.json", panel, *archives, Path("scripts/daily_marks.py")]}
    early, dynamic = [json.loads((DATA/name).read_text(encoding="utf8")) for name in ("early.json","dynamic.json")]
    if early["dynamic_run"] != dynamic["run_id"] or any(
            study["hashes"][panel.as_posix()] != hashes[panel.as_posix()] for study in (early,dynamic)):
        raise ValueError("Study versions differ")
    with duckdb.connect() as con:
        lo, hi = con.execute("SELECT min(entry_ts),max(label_ts) FROM read_parquet(?)",[str(panel)]).fetchone()
    days = range(lo//DAY, hi//DAY+1)
    dates = [datetime.fromtimestamp(i*DAY,timezone.utc).date().isoformat() for i in days]
    studies = {"A2":early, "S3-NO":early, "S3-2":dynamic}
    needed = {t["ticker"] for name, study in studies.items() for t in study["trades"][name]}
    extra = {}
    for path in dyn.SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                extra[row["ticker"]] = row
    bars = {r["ticker"]:ladder(r["candles"]) for r in dyn.combined_bars(extra) if r["ticker"] in needed}
    accounts = {}
    for name, study in studies.items():
        expected = next(r for r in study["results"] if r["strategy"] == name)
        book = replay(study["trades"][name], bars, days)
        book["metrics"] = {k:metrics(book[v], book["cash"], dates)
                           for k,v in (("mid","nav"),("bid","bid_nav"),("settled","settled_nav"))}
        if any(book[key][-1] != expected["ending_equity"] for key in ("nav","bid_nav","settled_nav","cash")):
            raise ValueError("Terminal equity differs from study")
        accounts[name] = book
        print(name,book["coverage"],book["metrics"]["mid"],book["metrics"]["bid"]["max_dd_pct"])
    report = dict(run_id=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16],
                  early_run=early["run_id"],dynamic_run=dynamic["run_id"],hashes=hashes,
                  start=dates[0],end=dates[-1],dates=dates,strategies=accounts,
                  method="UTC day-end, last completed valid bid and ask through close. Carry marks older than 24h and flag them. Entry price if missing. NO bid = 1 - YES ask. Bid marks assume full depth and omit exit fees. Entry fees booked immediately for mid and bid. Settled series holds at fee-inclusive cost. Fixed $10,000 fills. Daily 365.25 and weekly 52 annualization including idle periods and partial endpoints. Zero cash yield and risk-free rate.")
    (DATA/"daily_marks.json").write_text(json.dumps(report,allow_nan=False, separators=(",",":"))+"\n",encoding="utf8")


if __name__ == "__main__":
    run()

