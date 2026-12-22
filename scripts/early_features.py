"""Frozen UTC T-21/T-30 production NLP and edit counts. t14_* are legacy feature names."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import re
import sys
import threading
import time
import duckdb
import pandas as pd
import requests

# The two standalone legacy collectors prepend a Python-version-specific
# dependency folder. Do not leak that search path into other research tasks.
_paths = sys.path[:]
try:
    if __package__:
        from .phase2b.ingest_wiki_t14_production import _extract_features_from_wikitext
        from .upgrade2_wiki_revisions import _strip_wiki_markup_for_nlp, TROUBLE_PATTERN
    else:
        from phase2b.ingest_wiki_t14_production import _extract_features_from_wikitext
        from upgrade2_wiki_revisions import _strip_wiki_markup_for_nlp, TROUBLE_PATTERN
finally:
    sys.path[:] = _paths

DEST = Path("data/early")
LOCK = threading.Lock()
LOCAL = threading.local()
NEXT = 0.


def get(title, end, content):
    global NEXT
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update({"User-Agent":"RTQuantResearch/1.0 (https://github.com/yuvipaloozie/RT-pred-market-trading)"})
    params = dict(action="query", prop="revisions", titles=title, rvprop="ids|timestamp",
                  rvlimit=500, rvdir="older", rvstart=end, redirects=1, format="json", formatversion=2)
    if content:
        params.update(rvprop="ids|timestamp|size|content", rvslots="main",rvlimit=1)
    for attempt in range(5):
        with LOCK:
            time.sleep(max(0., NEXT-time.monotonic()))
            NEXT = time.monotonic()+.22
        try:
            r = LOCAL.session.get("https://en.wikipedia.org/w/api.php",params=params,timeout=15)
            if r.status_code == 429:
                with LOCK:
                    NEXT = max(NEXT,time.monotonic()+float(r.headers.get("Retry-After",5)))
            r.raise_for_status()
            return r.json()["query"]["pages"][0].get("revisions",[])
        except (requests.RequestException, KeyError, ValueError, IndexError) as exc:
            if attempt == 4:
                print(title,str(exc)[:100],flush=True)
                return None
            time.sleep(2**attempt)


def record(movie, title, close, h, revisions, content):
    boundary = close - timedelta(days=h-1)
    day = (boundary-timedelta(days=1)).date().isoformat()
    row = dict(movie_id=movie, wiki_article=title, horizon=h, close_date=close.date().isoformat(),
               cutoff_date=day, cutoff_t14=day, cutoff_ts=int(boundary.timestamp()),
               latest_rev_ts=None, t14_rev_ts=None, status="unavailable")
    if content is None or revisions is None:
        return dict(row,status="error")
    if not content:
        return row
    rev = content[0]
    text = rev.get("slots",{}).get("main",{}).get("content","")
    if not text or text.lstrip().lower().startswith("#redirect"):
        return row
    stamp = rev["timestamp"]
    if stamp > day+"T23:59:59Z":
        raise ValueError("Late revision")
    history = [r for r in revisions if r["timestamp"] <= day+"T23:59:59Z"]
    if not history or history[0]["revid"] != rev["revid"]:
        return dict(row,status="incomplete_history")
    start = (boundary-timedelta(days=30)).strftime("%Y-%m-%dT00:00:00Z")
    if len(revisions) >= 500 and history[-1]["timestamp"] >= start:
        return dict(row,status="incomplete_history")
    count = len(TROUBLE_PATTERN.findall(_strip_wiki_markup_for_nlp(text)))
    row.update(_extract_features_from_wikitext(text))
    row.update(status="ok", t14_rev_ts=stamp, latest_rev_ts=stamp, wiki_bytes_pre=rev["size"],
               t14_wiki_bytes=rev["size"], wiki_edits_pre_100=min(100,len(history)),
               wiki_edits_30d=sum(r["timestamp"]>=start for r in history),
               trouble_nlp_count=count, has_trouble_nlp=int(count>0),
               source=f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}")
    return row


def fetch(job):
    movie,title,close = job
    cache = DEST/"cache"/(movie.split(":")[1]+".json")
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf8"))
        if all(r["status"]=="ok" and r["wiki_article"]==title and r["close_date"]==close.date().isoformat()
               for r in cached.values()):
            return movie,cached
    def end(h):
        return (close-timedelta(days=h)).date().isoformat()+"T23:59:59Z"
    history = get(title,end(21),False)
    result = {}
    for h in (21,30):
        result[str(h)] = record(movie,title,close,h,history,get(title,end(h),True))
    cache.write_text(json.dumps(result,allow_nan=False),encoding="utf8")
    return movie,result


def check_ids(result):
    """Audit the archived revision itself, never a current page summary."""
    targets = {int(row["source"].split("=")[-1]): row for rows in result.values()
               for row in rows.values() if row.get("status") == "ok"}
    checks = {}
    ids = sorted(targets)
    for i in range(0, len(ids), 25):
        params = dict(action="query", prop="revisions", revids="|".join(map(str, ids[i:i+25])),
                      rvprop="ids|timestamp|content", rvslots="main",format="json",formatversion=2)
        for attempt in range(4):
            try:
                resp = requests.get("https://en.wikipedia.org/w/api.php",params=params,timeout=25,
                    headers={"User-Agent":"RTQuantResearch/1.0 (https://github.com/yuvipaloozie/RT-pred-market-trading)"})
                resp.raise_for_status()
                pages = resp.json()["query"]["pages"]
                break
            except (requests.RequestException, ValueError, KeyError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        for page in pages:
            for rev in page["revisions"]:
                rid = rev["revid"]
                row = targets[rid]
                if rev["timestamp"] != row["latest_rev_ts"]:
                    raise ValueError(rid)
                text = rev["slots"]["main"]["content"]
                field = re.search(r"(?im)^\s*\|\s*(?:released|release_date)\s*=([^\n]*)",text)
                release = field.group(1).split("<ref")[0] if field else ""
                year = row["close_date"][:4]
                infobox = bool(re.search(r"(?i)\{\{infobox[ _]+film\b",text))
                checks[rid] = dict(movie_id=row["movie_id"], source=row["source"],
                    title=row["wiki_article"], year=year, film_infobox=infobox, release=release[:170],
                    year_found=bool(year in release), direct_match=bool(year in release and infobox))
        time.sleep(.3)
    if len(checks) != len(ids):
        raise ValueError("Incomplete revision audit")
    (DEST/"identities.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
    return checks


def run():
    (DEST/"cache").mkdir(parents=True,exist_ok=True)
    titles = dict(duckdb.sql("select movie_id,wiki_article from 'data/phase2b/wiki_t14_production.parquet'").fetchall())
    for mid,r in json.loads(Path("data/backfill/production.json").read_text(encoding="utf8")).items():
        titles.setdefault(mid,r["wiki_article"])
    # Bare names resolved to works from 1997 and 1922 in the archived pages.
    titles["kalshi:KXLASTSUMMER"] = "I Know What You Did Last Summer (2025 film)"
    titles["kalshi:KXRTNOSFERATU"] = "Nosferatu (2024 film)"
    movies = duckdb.sql("select movie_id,min(close_ts) from 'data/pit_store/dynamic_pure.parquet' group by 1 order by 1").fetchall()
    jobs = [(mid,titles[mid],datetime.fromtimestamp(ts,timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)) for mid,ts in movies]
    print(len(jobs),jobs[0],flush=True)
    with ThreadPoolExecutor(3) as pool:
        result = dict(pool.map(fetch,jobs))
    check_ids(result)
    (DEST/"features.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print({h:sum(rows[h]["status"]=="ok" for rows in result.values()) for h in ("21","30")})


if __name__ == "__main__":
    run()
