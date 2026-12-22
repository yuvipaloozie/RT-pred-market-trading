"""Use the same article and UTC close date as backfill_production.py."""
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb, numpy, pandas, requests  # Import before legacy dependency path changes.
from upgrade2_wiki_revisions import fetch_movie_pit_wiki

BACK = Path(__file__).resolve().parents[1]/"data/backfill"


def retrieve(record):
    row = fetch_movie_pit_wiki(record["movie_id"],record["wiki_article"],record["release_date"])
    if row["status"] == "ok" and not (row["latest_rev_ts"] and row["latest_rev_ts"] <= row["cutoff_date"]+"T23:59:59Z"):
        raise ValueError(row["movie_id"])
    print(row["movie_id"],row["status"],flush=True)
    return {k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in row.items()}


if __name__ == "__main__":
    records = json.loads((BACK/"production.json").read_text("utf8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = {r["movie_id"]:r for r in pool.map(retrieve,records.values())}
    print(Counter(r["status"] for r in result.values()))
    (BACK/"revisions.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
