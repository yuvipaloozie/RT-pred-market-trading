"""Reconstruct T-14 production records using the earliest contract close date per film."""
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from time import sleep
from urllib.parse import unquote, urlencode
from urllib.request import Request, urlopen

import duckdb, numpy, pandas, requests  # Load the active environment before the legacy path override.
from phase2b.ingest_wiki_t14_production import _extract_features_from_wikitext

DATA = Path(__file__).resolve().parents[1]/"data"
BACK = DATA/"backfill"


def production(event, title, close):
    cutoff = (date.fromisoformat(close)-timedelta(days=14)).isoformat()
    end = cutoff+"T23:59:59Z"
    row = dict(movie_id="kalshi:"+event, wiki_article=title, release_date=close, cutoff_t14=cutoff,
               status="unavailable", t14_rev_ts=None)
    params = dict(action="query", prop="revisions", titles=title, rvprop="ids|timestamp|size|content",
                  rvslots="main",rvlimit=1,rvdir="older",rvstart=end,redirects=1,format="json",formatversion=2)
    req = Request("https://en.wikipedia.org/w/api.php?"+urlencode(params),
                  headers={"User-Agent":"RTQuantResearch/1.0 (https://github.com/yuvipaloozie/RT-pred-market-trading)"})
    for i in range(3):
        try:
            with urlopen(req,timeout=12) as resp:
                page = json.load(resp)["query"]["pages"][0]
            break
        except (OSError, KeyError, ValueError, IndexError) as exc:
            print(event,exc,flush=True)
            if i == 2:
                return row
            sleep(2**i)
    if not page.get("revisions"):
        return row
    rev = page["revisions"][0]
    text = rev["slots"]["main"].get("content","")
    if not text or not rev.get("timestamp") or text.lstrip().lower().startswith("#redirect"):
        return row
    if rev["timestamp"] > end:
        raise ValueError(event)
    row.update(_extract_features_from_wikitext(text))
    row.update(t14_rev_ts=rev["timestamp"], t14_wiki_bytes=rev["size"], status="ok",
               source=f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}")
    return row


def main():
    names = json.loads((BACK/"festivals.json").read_text("utf8"))
    markets = json.loads((BACK/"kalshi/markets.json").read_text("utf8"))
    markets += json.loads((DATA/"kalshi_rt_markets.json").read_text("utf-8-sig"))
    result = {}
    for event, info in names.items():
        title = unquote(info["source"].split("/wiki/")[1].split("?")[0]).replace("_"," ")
        close = min(m["close_time"][:10] for m in markets if m["event_ticker"] == event)
        row = production(event,title,close)
        result[row["movie_id"]] = row
        print(event,close,row["status"],row["t14_rev_ts"],flush=True)
        sleep(.35)
    print(Counter(x["status"] for x in result.values()))
    (BACK/"production.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
