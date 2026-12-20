"""Upgrade 2: Strictly Point-in-Time Wikipedia Pre-Release Edit Velocity & Production-Trouble NLP.

For every queried movie released on `release_date`:
  - Hard temporal cutoff: `cutoff = release_date - 7 days` (`<cutoff>T23:59:59Z`).
  - Queries MediaWiki API (`rvdir=older`, `rvstart=<cutoff>T23:59:59Z`) so ZERO
    revisions or reception text published after `release_date - 7d` are ever read.
  - Extracts:
      * `wiki_edits_30d`: count of revisions strictly in `[release_date - 37d, release_date - 7d]`
      * `wiki_edits_pre_100`: count of pre-release revisions (capped at 100)
      * `wiki_bytes_pre`: byte size of latest revision strictly `<= release_date - 7d`
      * `trouble_nlp_count`: count of production-trouble signals in pre-release wikitext
      * `has_trouble_nlp`: 1 if `trouble_nlp_count >= 1` else 0
      * `lead_actor`: first actor from infobox `| starring =`
      * `producer`: first producer from infobox `| producer =`
  - Merges cleanly into `data/pit_store/movies.parquet` and verifies `PITStore.assert_no_lookahead()`.
"""

from __future__ import annotations

import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import requests

from rt_quant.store import PITStore

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "RTPredMarketResearch/1.0 (https://github.com/rt-pred-market-trading; research@rtquant.org)"

TROUBLE_PATTERN = re.compile(
    r"\b(?:reshoots?|creative\s+differences|development\s+hell|replaced|postponed|delayed|rewrites|shelved)\b",
    flags=re.IGNORECASE,
)

_THREAD_LOCAL = threading.local()


class _AdaptiveRateLimiter:
    """Thread-safe polite rate limiter with global 429 cooldown support."""

    def __init__(self, rps: float = 8.0) -> None:
        self._lock = threading.Lock()
        self._min_interval = 1.0 / max(rps, 0.5)
        self._next_allowed = 0.0

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                wait = self._next_allowed - now
                if wait <= 0.0:
                    self._next_allowed = now + self._min_interval
                    return
            time.sleep(min(wait, 2.0))

    def penalize(self, retry_after_s: float) -> None:
        with self._lock:
            now = time.monotonic()
            cooldown = max(float(retry_after_s), 2.0) + random.uniform(0.2, 0.8)
            self._next_allowed = max(self._next_allowed, now + cooldown)
            # Gently slow down steady-state rate up to 0.25s/req (4 rps)
            self._min_interval = min(self._min_interval * 1.15, 0.25)


_LIMITER = _AdaptiveRateLimiter(rps=8.0)


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        _THREAD_LOCAL.session = sess
    return sess


def _wiki_get(params: dict[str, Any], max_retries: int = 6) -> Optional[dict[str, Any]]:
    sess = _get_session()
    for attempt in range(max_retries):
        _LIMITER.acquire()
        try:
            resp = sess.get(WIKI_API, params=params, timeout=20)
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    time.sleep(0.5)
                    continue
            if resp.status_code == 429:
                ra = resp.headers.get("Retry-After")
                try:
                    wait_s = float(ra) if ra else (2.0 * (attempt + 1))
                except ValueError:
                    wait_s = 3.0 * (attempt + 1)
                _LIMITER.penalize(wait_s)
                continue
            if resp.status_code in (500, 502, 503, 504):
                sleep_s = (0.7 * (2 ** attempt)) + random.uniform(0.1, 0.4)
                time.sleep(sleep_s)
                continue
            return None
        except requests.RequestException:
            sleep_s = (0.5 * (2 ** attempt)) + random.uniform(0.1, 0.3)
            time.sleep(sleep_s)
    return None


def _strip_wiki_markup_for_nlp(wikitext: str) -> str:
    """Remove HTML comments and raw URLs so NLP counts reflect pre-release prose."""
    txt = re.sub(r"<!--.*?-->", " ", wikitext, flags=re.DOTALL)
    txt = re.sub(r"https?://\S+", " ", txt)
    return txt


def _extract_infobox_first_person(wikitext: str, field_name: str) -> str:
    """Extract the first clean person name from an Infobox `| <field_name> =` block."""
    if not wikitext:
        return "Unknown"
    # Match `| starring = ...` up to next top-level infobox parameter `\n| ... =` or end of template `\n}}`
    m = re.search(
        rf"^\s*\|\s*{re.escape(field_name)}\s*=\s*(.*?)(?=\n\s*\|\s*[a-zA-Z0-9_ ]+\s*=|\n\s*\}}\}}|\Z)",
        wikitext,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if not m:
        return "Unknown"

    block = m.group(1)
    # Strip comments and refs
    block = re.sub(r"<!--.*?-->", " ", block, flags=re.DOTALL)
    block = re.sub(r"<ref[^>]*>.*?</ref>", " ", block, flags=re.IGNORECASE | re.DOTALL)
    block = re.sub(r"<ref[^/]*/>", " ", block, flags=re.IGNORECASE)

    # Convert wiki links: [[Target|Display]] -> Display, [[Target]] -> Target
    block = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", block)
    block = re.sub(r"\[\[([^\]]+)\]\]", r"\1", block)

    # Remove common list wrapper template openings
    block = re.sub(
        r"\{\{\s*(?:plainlist|plain\s+list|ubl|unbulleted\s+list|flatlist|hlist|collapsible\s+list|ublist)\s*\|?",
        "\n",
        block,
        flags=re.IGNORECASE,
    )
    # Remove any remaining small templates like {{small|...}} or {{nowrap|...}}
    block = re.sub(r"\{\{[^{}|]+\|([^{}]+)\}\}", r"\1", block)
    block = re.sub(r"\{\{[^{}]*\}\}", " ", block)
    block = block.replace("}}", "\n").replace("{{", "\n")

    # Normalize line breaks and separators
    block = re.sub(r"<br\s*/?>", "\n", block, flags=re.IGNORECASE)
    block = re.sub(r"</?small>|</?span[^>]*>|</?div[^>]*>|'''|''", "", block, flags=re.IGNORECASE)

    # Split into candidate entries
    candidates = re.split(r"[\n*•|]", block)
    skip_tokens = {
        "plainlist", "plain list", "ubl", "unbulleted list", "flatlist", "hlist",
        "collapsible list", "see below", "various", "none", "tba", "tbd", "title",
        "class", "style", "list_style", "bullets", "unknown",
    }

    for raw in candidates:
        s = raw.strip()
        # Strip leading/trailing punctuation and bullet artifacts
        s = re.sub(r"^[\s\-–—:,;.()'\"]+|[\s\-–—:,;.()'\"]+$", "", s)
        # If there's a comma-separated list on one line (e.g. "Brad Pitt, Damson Idris")
        if "," in s and len(s) > 3:
            s = s.split(",", 1)[0].strip()
        # Remove key=value template parameters like `class=nowrap`
        if "=" in s:
            continue
        # Remove trailing parenthetical disambiguators if any
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
        if not s or len(s) < 2 or len(s) > 60:
            continue
        if s.lower() in skip_tokens:
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        return s

    return "Unknown"


def fetch_movie_pit_wiki(movie_id: str, wiki_article: str, release_date: str) -> dict[str, Any]:
    """Fetch strictly PIT Wikipedia revision stats & pre-release NLP for one movie."""
    rel_dt = datetime.strptime(release_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    cutoff_dt = rel_dt - timedelta(days=7)
    window_start_dt = rel_dt - timedelta(days=37)
    cutoff_iso = cutoff_dt.strftime("%Y-%m-%dT23:59:59Z")
    cutoff_end_dt = cutoff_dt.replace(hour=23, minute=59, second=59)

    out: dict[str, Any] = {
        "movie_id": movie_id,
        "wiki_article": wiki_article,
        "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
        "wiki_edits_30d": np.nan,
        "wiki_edits_pre_100": np.nan,
        "wiki_bytes_pre": np.nan,
        "trouble_nlp_count": np.nan,
        "has_trouble_nlp": np.nan,
        "lead_actor": "Unknown",
        "producer": "Unknown",
        "status": "error",
        "latest_rev_ts": None,
    }

    if not wiki_article or str(wiki_article).strip().lower() in ("", "nan", "none"):
        out["status"] = "no_article"
        return out

    # 1. Fetch up to 100 revision metadata rows strictly <= cutoff_iso
    meta_params = {
        "action": "query",
        "titles": wiki_article,
        "prop": "revisions",
        "rvprop": "timestamp|size",
        "rvlimit": "100",
        "rvstart": cutoff_iso,
        "rvdir": "older",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }
    meta_json = _wiki_get(meta_params)
    if not meta_json or "query" not in meta_json:
        return out

    pages = meta_json["query"].get("pages", [])
    if not pages:
        out["status"] = "missing"
        return out

    page = pages[0]
    if page.get("missing"):
        out["status"] = "missing"
        return out

    revs = page.get("revisions", [])
    if not revs:
        # Article existed on Wikipedia later, but had 0 revisions strictly <= release_date - 7d
        out["wiki_edits_30d"] = 0.0
        out["wiki_edits_pre_100"] = 0.0
        out["wiki_bytes_pre"] = 0.0
        out["trouble_nlp_count"] = 0.0
        out["has_trouble_nlp"] = 0.0
        out["status"] = "no_pre_rev"
        return out

    # Strictly enforce zero-lookahead on returned timestamps
    valid_revs = []
    edits_30d = 0
    for rv in revs:
        ts_str = rv.get("timestamp")
        if not ts_str:
            continue
        ts_dt = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if ts_dt > cutoff_end_dt:
            continue  # Hard zero-lookahead guard
        valid_revs.append((ts_dt, rv))
        if window_start_dt <= ts_dt <= cutoff_end_dt:
            edits_30d += 1

    if not valid_revs:
        out["wiki_edits_30d"] = 0.0
        out["wiki_edits_pre_100"] = 0.0
        out["wiki_bytes_pre"] = 0.0
        out["trouble_nlp_count"] = 0.0
        out["has_trouble_nlp"] = 0.0
        out["status"] = "no_pre_rev"
        return out

    latest_ts_dt, latest_rv = valid_revs[0]
    out["wiki_edits_30d"] = float(edits_30d)
    out["wiki_edits_pre_100"] = float(len(valid_revs))
    out["wiki_bytes_pre"] = float(latest_rv.get("size", 0) or 0)
    out["latest_rev_ts"] = latest_ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 2. Fetch the single pre-release revision wikitext strictly <= cutoff_iso
    content_params = {
        "action": "query",
        "titles": wiki_article,
        "prop": "revisions",
        "rvlimit": "1",
        "rvprop": "timestamp|content",
        "rvslots": "main",
        "rvstart": cutoff_iso,
        "rvdir": "older",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }
    content_json = _wiki_get(content_params)
    wikitext = ""
    if content_json and "query" in content_json:
        cpages = content_json["query"].get("pages", [])
        if cpages and not cpages[0].get("missing"):
            crevs = cpages[0].get("revisions", [])
            if crevs:
                cts_str = crevs[0].get("timestamp")
                if cts_str:
                    cts_dt = datetime.strptime(cts_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    if cts_dt <= cutoff_end_dt:
                        wikitext = (
                            crevs[0].get("slots", {}).get("main", {}).get("content", "") or ""
                        )

    if wikitext:
        clean_txt = _strip_wiki_markup_for_nlp(wikitext)
        trouble_hits = TROUBLE_PATTERN.findall(clean_txt)
        t_cnt = len(trouble_hits)
        out["trouble_nlp_count"] = float(t_cnt)
        out["has_trouble_nlp"] = 1.0 if t_cnt >= 1 else 0.0
        out["lead_actor"] = _extract_infobox_first_person(wikitext, "starring")
        out["producer"] = _extract_infobox_first_person(wikitext, "producer")
        out["status"] = "ok"
    else:
        out["trouble_nlp_count"] = 0.0
        out["has_trouble_nlp"] = 0.0
        out["status"] = "meta_only"

    return out


def select_target_movies(movies_df: pd.DataFrame, target_hist_n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Select all 86 Kalshi movies + chronological stratified sample of 450+ historical films (2016-2024)."""
    df = movies_df.copy()
    df["rel_year"] = df["release_date"].astype(str).str.slice(0, 4).astype(int)

    kalshi_df = df[df["source"] == "kalshi+wikipedia"].copy()
    hist_pool = df[(df["source"] != "kalshi+wikipedia") & (df["rel_year"].between(2016, 2024))].copy()

    rng = np.random.default_rng(seed)
    years = sorted(hist_pool["rel_year"].unique())
    per_year = int(np.ceil(target_hist_n / len(years)))

    sampled_parts = []
    for yr in years:
        sub = hist_pool[hist_pool["rel_year"] == yr].sort_values(["release_date", "movie_id"])
        n_take = min(per_year, len(sub))
        # Stratified chronological selection across the year
        idx = np.linspace(0, len(sub) - 1, n_take, dtype=int)
        # Ensure unique indices
        idx = np.unique(idx)
        if len(idx) < n_take:
            rem = np.setdiff1d(np.arange(len(sub)), idx)
            extra = rng.choice(rem, size=n_take - len(idx), replace=False)
            idx = np.sort(np.concatenate([idx, extra]))
        sampled_parts.append(sub.iloc[idx])

    hist_sample = pd.concat(sampled_parts, ignore_index=True)
    combined = pd.concat([hist_sample, kalshi_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["movie_id"]).sort_values(["release_date", "movie_id"]).reset_index(drop=True)
    return combined


def main() -> None:
    t0 = time.time()
    store_dir = ROOT / "data" / "pit_store"
    with PITStore(store_dir) as store:
        store.register_existing()
        movies_df = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()

    print(f"Loaded {len(movies_df):,} movies from {store_dir / 'movies.parquet'}", flush=True)

    target_df = select_target_movies(movies_df, target_hist_n=470, seed=42)
    n_kalshi = int((target_df["source"] == "kalshi+wikipedia").sum())
    n_hist = len(target_df) - n_kalshi
    print(f"Selected {len(target_df)} target films ({n_kalshi} Kalshi + {n_hist} stratified 2016-2024 historical)", flush=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = {
            ex.submit(
                fetch_movie_pit_wiki,
                str(r["movie_id"]),
                str(r["wiki_article"]),
                str(r["release_date"]),
            ): str(r["movie_id"])
            for _, r in target_df.iterrows()
        }
        done_cnt = 0
        for fut in as_completed(futures):
            results.append(fut.result())
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(futures):
                elapsed = time.time() - t0
                print(f"  Fetched {done_cnt}/{len(futures)} films ({elapsed:.1f}s)", flush=True)

    res_df = pd.DataFrame(results)
    print("\nFetch status breakdown:")
    print(res_df["status"].value_counts().to_string())

    # Verify zero-lookahead on every fetched revision timestamp
    rel_map = dict(zip(movies_df["movie_id"], pd.to_datetime(movies_df["release_date"])))
    lookahead_violations = 0
    for _, rr in res_df.iterrows():
        if rr["latest_rev_ts"]:
            rev_dt = pd.to_datetime(rr["latest_rev_ts"]).tz_localize(None)
            cutoff_dt = rel_map[rr["movie_id"]] - pd.Timedelta(days=7) + pd.Timedelta(hours=23, minutes=59, seconds=59)
            if rev_dt > cutoff_dt:
                lookahead_violations += 1
    assert lookahead_violations == 0, f"CRITICAL: {lookahead_violations} lookahead violations detected!"
    print(f"Strict PIT Revision Audit: 0/{len(res_df)} lookahead violations (all revisions <= release_date - 7d).")

    # Save raw PIT revision cache
    cache_path = store_dir / "wiki_revisions_pit.parquet"
    import duckdb
    con_tmp = duckdb.connect(":memory:")
    con_tmp.register("_res", res_df)
    con_tmp.execute(f"COPY _res TO '{str(cache_path).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con_tmp.close()
    print(f"Saved raw PIT cache to {cache_path}")

    # Merge new strictly PIT columns cleanly into movies.parquet
    new_cols = [
        "wiki_edits_30d",
        "wiki_edits_pre_100",
        "wiki_bytes_pre",
        "trouble_nlp_count",
        "has_trouble_nlp",
        "lead_actor",
        "producer",
    ]
    base_df = movies_df.drop(columns=[c for c in new_cols if c in movies_df.columns]).copy()
    merge_sub = res_df[["movie_id"] + new_cols].copy()
    merged = base_df.merge(merge_sub, on="movie_id", how="left")

    # Fill unqueried historical films with NaN for revision stats and "Unknown" for actor/producer
    merged["lead_actor"] = merged["lead_actor"].fillna("Unknown").replace("", "Unknown")
    merged["producer"] = merged["producer"].fillna("Unknown").replace("", "Unknown")

    # Persist via PITStore and verify structural PIT invariants
    with PITStore(store_dir) as store:
        store.write_table("movies", merged)
        store.register_existing()
        checks = store.assert_no_lookahead()

    print(f"\nMerged {len(merged):,} movies into movies.parquet with {len(merged.columns)} columns.")
    print(f"PITStore.assert_no_lookahead(): {checks}")
    assert all(checks.values()), f"PITStore lookahead check failed: {checks}"

    # Summary stats
    kalshi_m = merged[merged["source"] == "kalshi+wikipedia"]
    queried_m = merged[merged["wiki_bytes_pre"].notna()]
    print("\n=== COVERAGE SUMMARY ===")
    print(f"  Total movies with PIT wiki stats : {len(queried_m)} / {len(merged)}")
    print(f"  Kalshi movies with PIT wiki stats: {kalshi_m['wiki_bytes_pre'].notna().sum()} / {len(kalshi_m)}")
    print(f"  Kalshi movies with trouble_nlp=1 : {int((kalshi_m['has_trouble_nlp'] == 1).sum())} / {len(kalshi_m)}")
    print(f"  All queried with trouble_nlp=1   : {int((queried_m['has_trouble_nlp'] == 1).sum())} / {len(queried_m)}")
    print(f"  Lead actor non-Unknown (queried) : {int((queried_m['lead_actor'] != 'Unknown').sum())} / {len(queried_m)}")
    print(f"  Producer non-Unknown (queried)   : {int((queried_m['producer'] != 'Unknown').sum())} / {len(queried_m)}")
    print(f"  Total elapsed time               : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
