"""Public data only. Record simultaneous prospective NO paper decisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import html
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
if __package__:
    from . import four_ledger as ledger, live_four_signals as model
else:
    import four_ledger as ledger, live_four_signals as model
from rt_quant.ingestion import kalshi_live as k, rt_live
from rt_quant.ingestion.tmdb import TMDBCollector
from rt_quant.models.prior import market_ladder_to_beta

DAY = 86400


def _market_page():
    """Recover the whole series when Kalshi rate-limits nested events."""
    page = k._get_json("markets",dict(series_ticker="KXRT",status="open",limit=1000))
    if page.get("cursor"):
        raise RuntimeError("Incomplete fallback market list")
    grouped = {}
    for market in page["markets"]:
        key = market["event_ticker"]
        title = market["title"].removesuffix(" Rotten Tomatoes score?")
        event = grouped.setdefault(key,dict(event_ticker=key,title=title,markets=[]))
        event["markets"].append(market)
    return dict(events=list(grouped.values()))


def discover():
    params = dict(series_ticker="KXRT",status="open",with_nested_markets="true",limit=50)
    events, seen = {}, set()
    while True:
        try:
            page = k._get_json("events",params)
        except HTTPError as exc:
            if exc.code != 429:
                raise
            page = _market_page()
            events.clear()
        ts = int(time.time())
        for ev in page["events"]:
            key = ev["event_ticker"]
            if not key.startswith("KXRT-"):
                continue
            title = k._clean_live_title(ev["title"])
            rows = []
            for m in ev.get("markets") or []:
                if m["status"] not in ("active","open") or m.get("strike_type")!="greater":
                    continue
                close = k._parse_iso_ts(m["close_time"])
                bid = k._parse_prob(m,"yes_bid_dollars","yes_bid")
                ask = k._parse_prob(m,"yes_ask_dollars","yes_ask")
                strike = k.parse_strike_from_market(m)
                if not close or close<=ts or None in (bid,ask,strike) or not 0<bid<ask<1:
                    continue
                rows.append(dict(ticker=m["ticker"],strike=strike,yes_bid=bid,yes_ask=ask,
                    mid_price=round((bid+ask)/2,4),snapshot_ts=ts,close_ts=close,
                    yes_bid_depth=int(float(m.get("yes_bid_size_fp") or 0))))
            if rows and len({r["close_ts"] for r in rows})==1:
                events[key] = (title,rows[0]["close_ts"],sorted(rows,key=lambda r:r["strike"]))
        cursor = page.get("cursor")
        if not cursor:
            break
        if cursor in seen:
            raise RuntimeError("Repeated Kalshi cursor")
        seen.add(cursor)
        params["cursor"] = cursor
    if not events:
        raise RuntimeError("No usable KXRT quotes returned. Retaining prior scan.")
    return events


def review_count(page,title,close):
    head = re.search(r"<title>(.*?)</title>",page,re.S|re.I)
    date = re.search(r'"dateCreated"\s*:\s*"(\d{4}-\d\d-\d\d)',page)
    card = re.search(r'<script[^>]+id="media-scorecard-json"[^>]*>(.*?)</script>',page,re.S)
    if not (head and date and card):
        return None
    name = html.unescape(head[1].split("|")[0]).strip()
    name = name.removesuffix(f" ({date[1][:4]})")
    if model._name(name)!=model._name(title):
        return None
    try:
        deadline = datetime.fromtimestamp(close,timezone.utc).date()
        critics = json.loads(card[1])["criticsScore"]
        count = critics["reviewCount"]
        if type(count) is not int or count < 0:
            return None
        if abs((deadline-datetime.fromisoformat(date[1]).date()).days)<=60:
            if count or (critics.get("score") is None and not critics.get("scorePercent")):
                return count
        # A festival premiere can precede theatrical release by months.
        # The alternative date can only block trading, never certify zero reviews.
        module = re.search(r'<script[^>]*data-json="rateAndReviewModule"[^>]*>(.*?)</script>',page,re.S)
        if count and module:
            data = json.loads(module[1])
            release = datetime.strptime(data["releaseDate"],"%b %d, %Y").date()
            if (data["mediaType"]=="movie" and data["title"]==name
                    and abs((deadline-release).days)<=60):
                return count
    except (ValueError,KeyError,TypeError):
        pass
    return None


def check(event):
    title,close,_ = event
    meta = dict(rt_checked=False,reviews=None,rt_url=None,festival=None)
    release = datetime.fromtimestamp(close,timezone.utc)-timedelta(days=3)
    try:
        data = TMDBCollector(timeout=5).collect_movie(title,release.date().isoformat())
        if data and "is_festival_premiere" in data:
            meta["festival"] = bool(int(data["is_festival_premiere"]))
    except Exception:
        pass  # Optional metadata. Never imply a verified festival date.
    slug = rt_live._slugify_rt(title)
    candidates = [slug,slug+"_"+str(release.year),slug.removeprefix("the_")]
    previous = (release-timedelta(days=57)).year
    if previous != release.year:
        candidates.append(f"{slug}_{previous}")
    for candidate in dict.fromkeys(candidates):
        url = "https://www.rottentomatoes.com/m/"+candidate
        n = review_count(rt_live._fetch_html(url) or "",title,close)
        if n is not None and (n or candidate in candidates[:3]):
            meta.update(rt_checked=True,reviews=n,rt_url=url)
            break
    return meta


def drift(ticker):
    end = int(time.time())
    candles = k.fetch_market_candles("KXRT",ticker,end-10*DAY,end)
    mids = [(c["bid"]+c["ask"])/2 for c in candles if c["ts"]<=end and
            c.get("bid") is not None and c.get("ask") is not None]
    return round(mids[-1]-mids[0],4) if len(mids)>=2 else 0.


def finalized(ticker):
    try:
        m = k.fetch_market_status(ticker)
    except Exception:
        raw = k._get_json("historical/markets/"+ticker)["market"]
        m = dict(raw,settled_at=raw.get("settlement_ts") or raw.get("settlement_time"))
    if m["status"]=="finalized":
        ts = k._parse_iso_ts(m["settled_at"])
        if not ts or m["result"] not in ("yes","no"):
            raise ValueError("Missing binary settlement")
        return dict(ticker=ticker,status="finalized",result=m["result"],settlement_ts=ts)


def gate(meta,prior,remaining):
    if not 5*DAY<=remaining<=14*DAY:
        return "Outside T-14 to T-5"
    if not meta["rt_checked"]:
        return "Critic count unverified"
    if meta["reviews"] or any(p.get("reviews") for p in prior):
        return "Reviews published"
    if meta["festival"] or any(p.get("festival") for p in prior):
        return "Festival premiere"
    values = [p["implied_mean"] for p in prior+[meta] if p.get("implied_mean") is not None]
    if values and any(abs(v-values[0])>=8 for v in values):
        return "Implied score moved 8 points"
    return None


def scan(daily=False,db=ledger.DB,preview=False):
    start = int(time.time())
    state = ledger.snapshot(db)
    if daily and state["last_scan"] and state["last_scan"]["ts"]//DAY==start//DAY:
        return state
    settlements, warnings = [], []
    for ticker in sorted({t["ticker"] for t in state["trades"] if t["status"]=="open"}):
        try:
            result = finalized(ticker)
            if result:
                settlements.append(result)
        except Exception as exc:
            warnings.append(f"Settlement pending for {ticker} ({type(exc).__name__})")
    events = discover()
    watch = {i:v for i,v in events.items() if 5*DAY<=v[1]-start<=14*DAY}
    with ThreadPoolExecutor(5) as pool:
        checks = dict(zip(watch,pool.map(check,watch.values())))
        clean = [i for i in watch if checks[i]["reviews"]==0]
        articles = {i:pool.submit(model.resolve_article,*watch[i][:2]) for i in clean}
        tickers = [r["ticker"] for i in clean for r in watch[i][2]]
        changes = dict(zip(tickers,pool.map(drift,tickers)))
        articles = {i:f.result() for i,f in articles.items()}
    latest = discover()
    now = int(time.time())
    decisions = []
    for i,(title,close,rows) in sorted(latest.items(),key=lambda item:(item[1][1],item[0])):
        meta = dict(rt_checked=False,reviews=None,rt_url=None,festival=None)
        if i in watch and watch[i][:2]==(title,close):
            meta.update(checks[i])
        mean = market_ladder_to_beta([(r["strike"],r["mid_price"]) for r in rows]).mean_score
        meta.update(markets=rows,implied_mean=round(float(mean),2))
        prior = [d["meta"] for d in reversed(state["decisions"]) if d["strategy"]=="A2" and
                 d["event_id"]==i and 5*DAY<=d["close_ts"]-d["entry_ts"]<=14*DAY]
        reason = gate(meta,prior,close-now)
        signals = model.Signals()
        if not reason:
            signals = model.signals([dict(r,event_id=i,title=title,entry_ts=now,
                                    live_drift=changes.get(r["ticker"],0.)) for r in rows],articles.get(i))
            meta.update(signals.metadata)
        for strategy,legs in signals.items():
            decisions.append(dict(strategy=strategy,event_id=i,title=title,close_ts=close,
                                  reason=reason or signals.reasons[strategy],legs=legs,meta=meta))
    decisions = json.loads(json.dumps(decisions,allow_nan=False,default=lambda v:v.item()))
    if preview:
        return decisions
    return ledger.record_scan(("daily-"+str(now//DAY)) if daily else uuid4().hex,now,decisions,
        settlements,db,dict(started_at=start,warnings=warnings,source="daily" if daily else "manual"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["report","preview","scan","daily"])
    action = parser.parse_args().action
    if action=="preview":
        for d in scan(preview=True):
            print(d["title"],d["strategy"],d["meta"]["reviews"],d["reason"],[l["ticker"] for l in d["legs"]])
    else:
        result = ledger.snapshot() if action=="report" else scan(action=="daily")
        print(json.dumps(dict(accounts=result["accounts"],scans=result["scans"],
            last=(result["last_scan"] or {}).get("meta")),indent=2))
