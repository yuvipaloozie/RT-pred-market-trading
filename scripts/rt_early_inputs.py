"""Verified early Wikipedia inputs for the full S3 training cohort.

From the repo root, python -m scripts.rt_early_inputs fetch-missing creates
a separate supplement. Model fits only read the two archived datasets.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd

from . import fundamental_pit as film


ORIGINAL = Path("data/early")
EXTRA = Path("data/rt_early_extra")
VINTAGES = (21, 30)
# Venue spelling, English Wikipedia spelling. Avoid fuzzy matches to remakes.
ALIASES = {
    "kalshi:KXRTUNBREAKABLEBOY": ("Unbreakable Boy", "The Unbreakable Boy"),
    "kalshi:KXRTSNOWWHITE": ("Disney's Snow White", "Snow White"),
    "kalshi:KXRTJWBALLERINA": ("From the World of John Wick: Ballerina", "Ballerina"),
    "kalshi:KXRT-STA": ("Star Wars: The Mandalorian and Grogu", "The Mandalorian and Grogu"),
}


def _name(title):
    title = re.sub(r"\s+\((?:\d{4} (?:American )?)?film\)$", "", title.replace("_", " "))
    return "".join(c for c in unicodedata.normalize("NFKD", title.lower()) if c.isalnum())


def _clock(row, h, entry):
    """The entire cutoff day, including all counted edits, must have ended."""
    close = datetime.fromisoformat(row["close_date"]).replace(tzinfo=timezone.utc)
    cutoff = close - timedelta(days=h)
    end = int(cutoff.timestamp()) + 86400
    if (row["horizon"] != h or row["cutoff_date"] != cutoff.date().isoformat()
            or row["cutoff_t14"] != row["cutoff_date"] or row["cutoff_ts"] != end
            or end >= entry):
        raise ValueError("Invalid or unavailable early feature cutoff")
    stamp = pd.Timestamp(row["latest_rev_ts"])
    if (stamp.tzinfo is None or row["latest_rev_ts"] != row["t14_rev_ts"]
            or not stamp.timestamp() < end):
        raise ValueError("Invalid early revision timestamp")


def _validate(row, ids, movie_id, title, close, h, entry):
    if row.get("status") != "ok":
        raise ValueError(row.get("status", "missing"))
    if row["movie_id"] != movie_id or row["close_date"] != close:
        raise ValueError("Wrong movie or close date")
    _clock(row, h, entry)
    source = re.fullmatch(r"https://en\.wikipedia\.org/w/index\.php\?oldid=(\d+)",row["source"])
    audit = ids.get(source[1]) if source else None
    if (not audit or audit["movie_id"] != movie_id or audit["source"] != row["source"]
            or audit["title"] != row["wiki_article"] or audit["year"] != close[:4]
            or not audit["film_infobox"] or not audit["direct_match"]):
        raise ValueError("Unverified Wikipedia revision identity")
    names = (_name(title), _name(row["wiki_article"]))
    alias = tuple(map(_name, ALIASES.get(movie_id, ())))
    if names[0] != names[1] and names != alias:
        raise ValueError("Article title mismatch")


def _read(raw):
    snapshots, ids = {}, {}
    for folder in (ORIGINAL, EXTRA):
        if folder == EXTRA and not (folder/"features.json").exists():
            continue
        rows = json.loads((folder/"features.json").read_bytes())
        checks = json.loads((folder/"identities.json").read_bytes())
        if snapshots.keys() & rows.keys() or ids.keys() & checks.keys():
            raise ValueError("Overlapping early feature archives")
        snapshots.update(rows)
        ids.update(checks)
    result, failures = {}, {}
    films = raw.groupby("movie_id").agg(title=("title","first"), close=("close_ts","min"),
                                        entry=("entry_ts","min"))
    for mid, r in films.iterrows():
        close = datetime.fromtimestamp(r.close,timezone.utc).date().isoformat()
        result[mid] = {}
        for h in VINTAGES:
            row = snapshots.get(mid,{}).get(str(h),{})
            try:
                _validate(row, ids, mid, r.title, close, h, r.entry)
            except (KeyError, TypeError, ValueError) as exc:
                failures.setdefault(mid,{})[str(h)] = str(exc)
            else:
                result[mid][str(h)] = row
    return result, failures


def load(raw, *, allow_partial=False):
    data, failures = _read(raw)
    if failures and not allow_partial:
        raise ValueError(f"Incomplete early coverage: {failures}")
    return data


def issues(raw):
    return _read(raw)[1]


def enrich(history, archive, horizon=21, only_missing=True):
    """Fill the two feature families independently, retaining the current clock."""
    if horizon not in VINTAGES or not history.index.is_unique:
        raise ValueError("Require one row per event and a 21 or 30 day vintage")
    fields = {"wiki": ["wiki","edits","bytes","trouble","wiki_ts"],
              "production": ["production",*film.PRODUCTION,"production_ts","production_rev_ts"]}
    additions = []
    for event, prior in history.iterrows():
        mid = "kalshi:"+event
        vintages = archive.get(mid,{})
        h = 30 if only_missing and horizon == 21 and not vintages.get("21") else horizon
        source = vintages.get(str(h))
        if source:
            if source["movie_id"] != mid or source["status"] != "ok":
                raise ValueError("Invalid early input")
            _clock(source,h,prior.entry_ts)
        fresh = film.features("",prior.entry_ts,source,source)
        additions.append({k: (prior[k] if only_missing and prior[flag] else fresh[k])
                          for flag, keys in fields.items() for k in keys})
    result = history.copy()
    updates = pd.DataFrame(additions,index=history.index)
    for k in updates:
        result[k] = updates[k]
    return result


def pair(history, archive):
    """Add two dated sets of transformed features for trend experiments."""
    result = enrich(history, archive)
    for h in VINTAGES:
        vintage = enrich(history, archive, horizon=h, only_missing=False)
        for key in ("edits","bytes","t14_prod_section_bytes","wiki_ts","production_ts"):
            result[f"t{h}_{key}"] = vintage[key]
    return result


def fetch_missing(raw):
    """Run the existing collector in a separate location for missing titles only."""
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    import duckdb
    from . import early_features as collector

    if (EXTRA/"features.json").exists() or (EXTRA/"identities.json").exists():
        raise FileExistsError("Use a new archive path to avoid changing historical inputs")
    (EXTRA/"cache").mkdir(parents=True,exist_ok=True)
    old = json.loads((ORIGINAL/"features.json").read_bytes())
    titles = dict(duckdb.sql("select movie_id,wiki_article from 'data/phase2b/wiki_t14_production.parquet'").fetchall())
    for mid, row in json.loads(Path("data/backfill/production.json").read_bytes()).items():
        titles.setdefault(mid, row["wiki_article"])
    jobs = [(mid, titles[mid], datetime.fromtimestamp(ts,timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0))
            for mid,ts in raw.groupby("movie_id").close_ts.min().items() if mid not in old]
    with patch.object(collector,"DEST",EXTRA):
        with ThreadPoolExecutor(3) as pool:
            result = dict(pool.map(collector.fetch,jobs))
        collector.check_ids(result)
    (EXTRA/"features.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    import argparse
    from . import dynamic_inputs
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["verify","fetch-missing"],default="verify",nargs="?")
    action = parser.parse_args().action
    raw = dynamic_inputs.load()
    if action == "fetch-missing":
        fetch_missing(raw)
    archive = load(raw)
    print(len(archive), "films with both dated snapshots")

