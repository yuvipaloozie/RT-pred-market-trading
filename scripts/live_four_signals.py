"""Offline-capable paper signal calculation. Call once per verified event and UTC day.

Rows must already pass the live review, festival and implied shift gates. The
caller owns entry deduplication, balances and the final rounded S3 fee check.
"""
from datetime import datetime, timezone, timedelta
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd
import requests

if __package__:
    from . import dynamic_inputs as dyn, dynamic_replay as replay, early_features as wiki, early_study as early
else:
    import dynamic_inputs as dyn, dynamic_replay as replay, early_features as wiki, early_study as early

CACHE = Path("data/live_four/wiki")
STRATEGIES = ("A2","Price","S3-NO","T21")


class Signals(dict):
    def __init__(self):
        super().__init__((s, []) for s in STRATEGIES)
        self.reasons = {s:"No qualifying contract" for s in STRATEGIES}
        self.metadata = {}


def _day(close_ts):
    return datetime.fromtimestamp(close_ts,timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)


def _name(value):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\s*\((?:\d{4} )?film\)$", "",value.replace("_"," "),flags=re.I).lower())


def _revision(title, end, content):
    # A fixed host and request path. Article names are never treated as URLs.
    params = dict(action="query", prop="revisions", titles=title, rvprop="ids|timestamp",
                  rvlimit=500, rvdir="older", rvstart=end, format="json", formatversion=2)
    if content:
        params.update(rvprop="ids|timestamp|size|content", rvslots="main", rvlimit=1)
    r = requests.get("https://en.wikipedia.org/w/api.php", params=params,
        headers={"User-Agent":"RTQuantResearch/1.0 (https://github.com/yuvipaloozie/RT-pred-market-trading)"},
        timeout=5, allow_redirects=False)
    r.raise_for_status()
    return r.json()["query"]["pages"][0].get("revisions",[])


def _verified(revisions, year):
    if not revisions:
        return False
    text = revisions[0].get("slots",{}).get("main",{}).get("content","")
    match = re.search(r"(?im)^\s*\|\s*(?:released|release_date)\s*=([^\n]*)",text)
    return bool(re.search(r"(?i)\{\{infobox[ _]+film\b",text) and match
                and str(year) in match[1].split("<ref")[0])


def _dated(article, close, horizon, allow_fetch):
    cutoff = close - timedelta(days=horizon)
    end = cutoff.date().isoformat()+"T23:59:59Z"
    key = hashlib.sha256(f"v1|{article}|{end}|{horizon}".encode()).hexdigest()
    path = CACHE/(key+".json")
    if path.exists():
        record = json.loads(path.read_text(encoding="utf8"))
    elif allow_fetch:
        content = _revision(article,end,True)
        if not _verified(content,close.year):
            return None
        history = _revision(article,end,False)
        record = wiki.record(article,article,close,horizon,history,content)
        if record["status"] != "ok":
            return None
        CACHE.mkdir(parents=True,exist_ok=True)
        tmp = CACHE/(uuid4().hex+".tmp")
        tmp.write_text(json.dumps(record,allow_nan=False),encoding="utf8")
        tmp.replace(path)
    else:
        return None
    if (record.get("wiki_article") != article or record.get("horizon") != horizon
            or record.get("cutoff_ts") != int(cutoff.timestamp())+86400 or record.get("status") != "ok"):
        return None
    early.design(record, record["cutoff_ts"]+1)
    return record


def _safe_record(article, close, h, allow_fetch):
    try:
        return _dated(article, close, h, allow_fetch)
    except (OSError, ValueError, KeyError, IndexError, TypeError, requests.RequestException):
        return None


def resolve_article(title, close_ts, *, allow_fetch=True):
    """Resolve exact title variants only, requiring an archived film infobox and release year."""
    close = _day(close_ts)
    if not title or any(c in title for c in "|[]{}\n") or len(title)>200:
        return None
    for article in (f"{title} ({close.year} film)", f"{title} (film)", title):
        if _safe_record(article, close, 21, allow_fetch):
            return article
    return None


@lru_cache(maxsize=1)
def _frozen():
    reports = [early.read(Path(f"data/{s}.json")) for s in ("early","dynamic_inputs")]
    for report in reports:
        for path,digest in report["hashes"].items():
            if early.digest(Path(path)) != digest:
                raise ValueError(f"Frozen training input changed: {path}")
    panel = duckdb.read_parquet(str(early.PANEL)).df()
    training = duckdb.read_parquet("data/pit_store/early_predictions.parquet").df()
    return panel, training, reports[0]["run_id"]


def _ridge(training, entry, quotes, record):
    # Collapse historical decision clocks only after selecting settled labels.
    # This invokes the frozen estimator once at the actual decision time.
    past = training[training.label_ts < entry].assign(entry_ts=0)
    design = early.design(record, entry)
    targets = pd.DataFrame([dict(entry_ts=entry, event_id=r.event_id, label_ts=entry+1,
                                 mid_price=r.mid_price, outcome_yes=np.nan,
                                 **{f"T21_{i}":x for i,x in enumerate(design)}) for r in quotes])
    return early.predict(pd.concat([past,targets],ignore_index=True)).tail(len(quotes))


@lru_cache(maxsize=1)
def _history():
    raw = dyn.load()
    wiki_map = duckdb.read_parquet(str(dyn.STORE/"wiki_revisions_pit.parquet")).df().set_index("movie_id").to_dict("index")
    prod = duckdb.read_parquet(str(dyn.DATA/"phase2b/wiki_t14_production.parquet")).df().set_index("movie_id").to_dict("index")
    for mapping,path in [(wiki_map,dyn.REVISIONS),(prod,dyn.PRODUCTION)]:
        for mid,r in early.read(path).items():
            mapping.setdefault(mid,r)
    return raw, wiki_map, prod


@lru_cache(maxsize=32)
def _film_fit(h, cutoff, original_order=False):
    raw, revisions, production = _history()
    # The ongoing three-account paper cohort retains its original fitting order.
    order = "entry_ts" if original_order else ["entry_ts", "event_id"]
    day = raw[raw.horizon_days==h].sort_values(order).drop_duplicates("event_id")
    rows = []
    for r in day[day.label_ts<=cutoff].itertuples():
        rows.append(dict(**dyn.film.features(r.title,r.entry_ts,revisions.get(r.movie_id),production.get(r.movie_id)),
                         event_id=r.event_id,entry_ts=r.entry_ts,label_ts=r.label_ts,source="kalshi",
                         release_date=str(pd.Timestamp(r.entry_ts,unit="s").date()),final_rt_score=r.actual_score))
    return dyn.film.fit(pd.DataFrame(rows),dyn.film.FEATURES)


def _s3(panel, rows, h, records, *, original_order=False):
    first = rows[0]
    entry = first.entry_ts
    raw = _history()[0]
    # Reconstruct the latest six-settlement refresh as of this scan.
    day = raw[raw.horizon_days==h].sort_values("entry_ts").drop_duplicates("event_id")
    past = day[day.label_ts < entry]
    prior = panel[(panel.horizon_days==h)&(panel.entry_ts<entry)]
    previous_n = int(prior.film_train_n.max()) if len(prior) else 0
    last = int(prior.film_train_ts.max()) if previous_n else 0
    if len(past)>=10 and (not previous_n or len(past)-previous_n>=6):
        last = int(past.label_ts.max())
    model = _film_fit(h,last,original_order) if last else None
    features = dyn.film.features(first.title, entry, records.get(7), records.get(14))
    prior_mean = dyn.film.forecast(model,features,pd.DataFrame([vars(r) for r in rows]))["score"]
    market = dyn.p6.market_ladder_to_beta([(r.strike,r.mid_price) for r in rows]).mean_score
    theta, latest = dyn.legacy_fit(panel[panel.horizon_days==7],entry)
    for r in rows:
        x = [dyn.p6.logit(np.clip(r.mid_price,.01,.99)), (prior_mean-market)/25, 0., r.live_drift]
        r.p_s3 = float(np.clip(dyn.p6.sigmoid(theta[0]+x@theta[1:]),.005,.995))
    return dict(film_mean=prior_mean,film_train_ts=last,s3_train_ts=latest,horizon=h)


def _rank(rows, baseline):
    choices = [c for r in rows if (c:=replay._candidate(r,baseline)) and c[3]=="NO"]
    return sorted(choices,key=lambda c:(-c[0],c[2].strike,c[2].ticker))[:2]


def _legs(choices, cap=3000):
    total = sum(c[1] for c in choices)
    return [dict(ticker=r.ticker, strike=float(r.strike), side="NO", price=q/100,
                 depth=int(getattr(r,"yes_bid_depth",0) or 0),quote_ts=int(r.snapshot_ts),
                 fraction=min(cap,total)/100000*weight/total, weight=weight,prob=float(prob),
                 edge=float(prob-q/100-.07*q/100*(1-q/100)))
            for _,weight,r,_,prob,q in choices]


def signals(rows, wiki_article=None, *, allow_fetch=True):
    """One externally verified event scan. No order or ledger access."""
    out = Signals()
    rows = [SimpleNamespace(**r) for r in rows]
    if not rows:
        return out
    first = rows[0]
    entry, close = int(first.entry_ts), _day(first.close_ts)
    days = (first.close_ts-entry)/86400
    if not 5 <= days <= 14:
        raise ValueError("Outside the T14 through T5 window")
    if len({r.ticker for r in rows}) != len(rows):
        raise ValueError("Repeated contract")
    for r in rows:
        if (r.event_id,r.entry_ts,r.close_ts) != (first.event_id,entry,first.close_ts):
            raise ValueError("Mixed event or clock")
        if not 0 <= entry-r.snapshot_ts <= 86400 or not 0 < r.yes_bid <= r.yes_ask < 1:
            raise ValueError("Invalid quote")
        r.mid_price = round((r.yes_bid+r.yes_ask)/2,4)
        r.embargo_proxy_ok = bool(getattr(r,"embargo_proxy_ok",True))
        r.live_drift = float(getattr(r,"live_drift",0.) or 0.) if .05<=r.mid_price<=.95 else 0.
    base = _rank(rows,True)
    out["A2"] = _legs(base)
    if not base:
        return out
    panel,training,run = _frozen()
    records = {}
    article = unquote(str(wiki_article or "")).replace("_"," ").strip()
    if article and _name(article)==_name(first.title) and not any(c in article for c in "|[]{}\n"):
        for h in (21,14,7):
            if (close-timedelta(days=h-1)).timestamp() < entry:
                records[h] = _safe_record(article,close,h,allow_fetch)
    t21 = records.get(21)
    out.metadata.update(run_id=run, sources={str(h):v["source"] for h,v in records.items() if v})
    out.metadata.update(_s3(panel,rows,round(days),records))
    out["S3-NO"] = _legs(_rank(rows,False))
    forecasts = _ridge(training,entry,[c[2] for c in base],t21)
    out.metadata.update(n_train=int(forecasts.n_train.iloc[0]),last_label=int(forecasts.last_label.iloc[0]))
    for strategy in ("Price","T21"):
        if strategy=="T21" and t21 is None:
            out.reasons[strategy] = "No verified T21 article revision"
            continue
        accepted = []
        for c,p in zip(base, forecasts[strategy]):
            _,weight,r,side,prob,q = c
            if out.metadata["n_train"]>=early.MIN_FILMS:
                prob = 1-float(p)
                cost = q/100
                if not math.isfinite(prob) or prob-cost-.07*cost*(1-cost) < early.EDGE-1e-9:
                    continue
            accepted.append((0,weight,r,side,prob,q))
        out[strategy] = _legs(accepted)
    for name,legs in out.items():
        if legs:
            out.reasons[name] = "Eligible"
    return out

