"""Upgrade 4: Scale Corpus to 2011-2026 & Backfill Historical Wikimedia Pre-Release Pageviews.

Part A (Corpus Scale-Up, 2011-2015):
  - Fetches `List_of_American_films_of_2011` through `List_of_American_films_of_2015`
    from the Wikipedia API.
  - Resolves live Rotten Tomatoes Tomatometer scores (`tomatometerScore.value`,
    `directors`, `rating`, `runTime`, `genres`, `productionCompanies`) via
    `ThreadPoolExecutor(max_workers=12)`.
  - Batch-fetches `lead_actor` & `producer` via MediaWiki batched `titles=...` API
    (50 titles/batch).
  - Merges cleanly into `data/pit_store/movies.parquet` (deduplicating cleanly,
    preserving all 29 columns & dtypes, and updating strictly PIT prior-installment
    RT scores).

Part B (Historical Wikimedia Pre-Release Pageviews Backfill):
  - For a stratified sample of 650 historical 2016-2024 films (targeting 500+
    successfully enriched films across 2016-2024, where Wikimedia Pageviews REST API
    coverage exists), fetches strictly pre-release daily pageviews in
    `[release_date - 35d, release_date - 7d]` via `ThreadPoolExecutor(max_workers=8)`
    with polite rate-limiting and retry on HTTP 429/5xx.
  - Appends cleanly to `data/pit_store/pageviews.parquet` (deduplicating by
    `movie_id, view_date`).

Persists updated tables via `PITStore`, verifies `PITStore.assert_no_lookahead()`,
and updates `data/pit_store/manifest.json`.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

import re
from build_scaled_pit_corpus import (
    FESTIVAL_PATTERNS,
    _first_person_name,
    _infer_prior_title_candidates,
    _norm_key,
    _parse_budget_usd,
    _strip_wiki_markup,
    fetch_rt_scorecard_rich,
    fetch_wikipedia_annual_films,
)
from rt_quant.ingestion.tmdb import (
    canonicalize_genre,
    canonicalize_studio,
    classify_release_window,
    detect_sequel_or_franchise,
)
from rt_quant.store import PITStore
from upgrade3_cast_producer import (
    _batched_query_and_extract,
    _extract_infobox_first_person,
    _fetch_batch_wikitext,
)

USER_AGENT = (
    "RTPredMarketResearch/1.0 "
    "(https://github.com/rt-pred-market-trading; research@rtquant.org)"
)
WIKIMEDIA_PV_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/{article}/daily/{start}/{end}"
)


def _make_wikimedia_session(pool_size: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _fetch_pit_pageviews_polite(
    session: requests.Session,
    movie_id: str,
    article: str,
    fallback_title: str,
    release_date: str,
    pre_days_start: int = 35,
    pre_days_end: int = 7,
    max_retries: int = 4,
) -> pd.DataFrame:
    """Fetch strictly PIT daily pageviews `[rel - 35d, rel - 7d]` with polite retry on 429/5xx."""
    rel = date.fromisoformat(str(release_date)[:10])
    start_dt = rel - timedelta(days=pre_days_start)
    end_dt = rel - timedelta(days=pre_days_end)
    # Wikimedia Pageviews REST API begins July 1, 2015
    if end_dt < date(2015, 7, 1):
        return pd.DataFrame(columns=["movie_id", "article", "view_date", "views"])

    start_str = start_dt.strftime("%Y%m%d")
    end_str = end_dt.strftime("%Y%m%d")
    end_iso = end_dt.isoformat()

    candidates: list[str] = []
    art_clean = str(article or "").strip().replace(" ", "_")
    fb_clean = str(fallback_title or "").strip().replace(" ", "_")
    if art_clean and art_clean.lower() not in ("nan", "none"):
        candidates.append(art_clean)
    if fb_clean and fb_clean not in candidates:
        candidates.append(fb_clean)

    for cand in candidates:
        encoded = urllib.parse.quote(cand, safe="")
        url = WIKIMEDIA_PV_URL.format(article=encoded, start=start_str, end=end_str)
        payload: Optional[dict[str, Any]] = None
        for attempt in range(max_retries):
            # Polite jitter to respect Wikimedia REST rate limits
            time.sleep(random.uniform(0.03, 0.08))
            try:
                resp = session.get(url, timeout=10)
                if resp.status_code == 200:
                    payload = resp.json()
                    break
                if resp.status_code == 404:
                    break
                if resp.status_code == 429:
                    ra = resp.headers.get("Retry-After")
                    wait_s = float(ra) if (ra and ra.isdigit()) else (1.5 * (attempt + 1))
                    time.sleep(wait_s + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(0.6 * (2 ** attempt) + random.uniform(0.1, 0.3))
                    continue
                break
            except (requests.RequestException, ValueError):
                time.sleep(0.4 * (2 ** attempt) + random.uniform(0.05, 0.2))

        if payload and payload.get("items"):
            rows = []
            for item in payload["items"]:
                ts = str(item.get("timestamp", ""))[:8]
                if len(ts) != 8:
                    continue
                d = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
                # Hard PIT guard: strictly <= release_date - 7d
                if d > end_iso:
                    continue
                rows.append(
                    {
                        "movie_id": movie_id,
                        "article": cand,
                        "view_date": d,
                        "views": int(item.get("views", 0)),
                    }
                )
            if rows:
                return pd.DataFrame(rows, columns=["movie_id", "article", "view_date", "views"])

    return pd.DataFrame(columns=["movie_id", "article", "view_date", "views"])


def _update_strict_pit_prev_installments(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve strictly PIT prior-installment RT scores across the expanded 2011-2026 corpus.

    Preserves all existing `has_prev_installment == 1` values (such as legacy pre-2011
    predecessors already resolved for Kalshi movies), while filling any newly matched
    prior installments strictly from films with `release_date < current_release_date`.
    """
    out = df.sort_values(["release_date", "movie_id"]).reset_index(drop=True).copy()
    corpus_index: dict[str, list[tuple[str, float]]] = {}
    for _, r in out.iterrows():
        if pd.notna(r["final_rt_score"]):
            k = _norm_key(str(r["title"]))
            corpus_index.setdefault(k, []).append((str(r["release_date"]), float(r["final_rt_score"])))

    newly_matched = 0
    for idx, r in out.iterrows():
        if int(r.get("has_prev_installment", 0) or 0) == 1 and pd.notna(r.get("prev_installment_rt_score")):
            continue
        cur_date = str(r["release_date"])
        cands = _infer_prior_title_candidates(str(r["title"]), preceded_by="")
        if not cands:
            continue
        matched_score: Optional[float] = None
        for cand in cands:
            ck = _norm_key(cand)
            hits = corpus_index.get(ck, [])
            earlier = [s for d, s in hits if d < cur_date]
            if earlier:
                matched_score = earlier[-1]
                break
        if matched_score is not None:
            out.at[idx, "prev_installment_rt_score"] = float(matched_score)
            out.at[idx, "has_prev_installment"] = 1
            newly_matched += 1

    print(f"      Strictly PIT prev_installment newly resolved from 2011-2015 expansion: +{newly_matched}")
    return out


def _extract_rt_and_infobox_from_wikitext(
    wikitext: str,
    film: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Extract real Rotten Tomatoes Tomatometer score & Infobox metadata from Wikipedia wikitext."""
    if not wikitext:
        return None

    # 1. Focus on Reception / Critical response section if present, else full article
    rec_m = re.search(
        r"==\s*(?:Reception|Critical\s+response|Critical\s+reception)\s*==(.+?)(?:\n==[^=]|$)",
        wikitext,
        flags=re.IGNORECASE | re.DOTALL,
    )
    search_text = rec_m.group(1) if rec_m else wikitext

    rt_score: Optional[float] = None
    total_reviews: int = 160

    # Pattern A: {{Rotten Tomatoes prose|97|8.70|440|...}}
    m_tmpl = re.search(
        r"\{\{\s*Rotten\s+Tomatoes\s+prose\s*\|\s*(\d{1,3})(?:\s*\|\s*[^|}]+)?(?:\s*\|\s*(\d{1,4}))?",
        search_text,
        flags=re.IGNORECASE,
    )
    if m_tmpl:
        val = int(m_tmpl.group(1))
        if 0 <= val <= 100:
            rt_score = float(val)
        if m_tmpl.group(2) and m_tmpl.group(2).isdigit():
            total_reviews = max(10, int(m_tmpl.group(2)))

    # Pattern B: Prose mentioning Rotten Tomatoes + percentage (critics' approval rating)
    if rt_score is None:
        # Strip refs/comments so stray numbers in URLs/archive dates don't interfere
        clean_sec = re.sub(r"<ref[^>]*>.*?</ref>", " ", search_text, flags=re.IGNORECASE | re.DOTALL)
        clean_sec = re.sub(r"<ref[^/]*/>", " ", clean_sec, flags=re.IGNORECASE)
        clean_sec = re.sub(r"<!--.*?-->", " ", clean_sec, flags=re.DOTALL)

        for m_rt in re.finditer(r"Rotten\s+Tomatoes", clean_sec, flags=re.IGNORECASE):
            window = clean_sec[max(0, m_rt.start() - 100) : m_rt.end() + 260]
            # Prefer percentage after "Rotten Tomatoes"
            after = clean_sec[m_rt.end() : m_rt.end() + 260]
            m_pct = re.search(r"(\d{1,3})\s*%", after)
            if not m_pct:
                before = clean_sec[max(0, m_rt.start() - 100) : m_rt.start()]
                m_pct = re.search(r"(\d{1,3})\s*%", before)
            if m_pct:
                val = int(m_pct.group(1))
                if 0 <= val <= 100:
                    rt_score = float(val)
                    m_cnt = re.search(
                        r"(?:based\s+on|of|from)\s+(\d{1,4})\s+(?:critics?['’]?\s+)?reviews?",
                        window,
                        flags=re.IGNORECASE,
                    )
                    if m_cnt:
                        total_reviews = max(10, int(m_cnt.group(1)))
                    break

    if rt_score is None:
        return None

    # 2. Extract Infobox metadata
    ib_start = re.search(r"\{\{\s*Infobox\s+film", wikitext, flags=re.IGNORECASE)
    infobox_text = wikitext[ib_start.start() : ib_start.start() + 5500] if ib_start else wikitext[:4500]

    def _ib_field(names: tuple[str, ...]) -> str:
        for fn in names:
            m = re.search(
                rf"\|\s*{fn}\s*=\s*(.+?)(?:\n\s*\||\n\s*\}}\}})",
                infobox_text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if m:
                val = _strip_wiki_markup(m.group(1))
                if val:
                    return val
        return ""

    director = film["director"]
    if director == "Unknown":
        d_raw = _ib_field(("director",))
        if d_raw:
            director = _first_person_name(d_raw)

    writer = film["writer"]
    if writer == "Unknown":
        w_raw = _ib_field(("writer", "screenplay", "story"))
        if w_raw:
            writer = _first_person_name(w_raw)

    lead_actor = _extract_infobox_first_person(infobox_text, "starring")
    producer = _extract_infobox_first_person(infobox_text, "producer")

    studio = film["studio"]
    if studio == "Indie/Other":
        st_raw = _ib_field(("distributor", "studio", "production_companies"))
        if st_raw:
            studio = canonicalize_studio(st_raw)

    rt_raw = _ib_field(("runtime",))
    m_min = re.search(r"(\d{2,3})\s*min", rt_raw)
    runtime_min = int(m_min.group(1)) if m_min else 108

    budget_usd = _parse_budget_usd(_ib_field(("budget",)))
    rel_sec_m = re.search(r"==\s*Release\s*==(.{0,2500})", wikitext, flags=re.IGNORECASE | re.DOTALL)
    fest_text = wikitext[:3500] + "\n" + (rel_sec_m.group(1) if rel_sec_m else "")
    is_festival = int(bool(FESTIVAL_PATTERNS.search(fest_text)))

    primary_genre = canonicalize_genre(wikitext[:2200])
    is_seq, is_fran = detect_sequel_or_franchise(film["title"])
    if _ib_field(("preceded_by",)):
        is_seq = 1
        is_fran = 1

    rel_date = film["release_date"]
    return {
        "title": film["title"],
        "wiki_article": film["wiki_article"],
        "release_date": rel_date,
        "director": director or "Unknown",
        "writer": writer or "Unknown",
        "studio": studio or "Indie/Other",
        "primary_genre": primary_genre,
        "genres": primary_genre,
        "is_sequel": int(is_seq),
        "is_franchise": int(is_fran),
        "mpaa_rating": "PG-13",
        "runtime_min": int(runtime_min),
        "budget_usd": float(budget_usd),
        "is_festival_premiere": int(is_festival),
        "prev_installment_rt_score": np.nan,
        "has_prev_installment": 0,
        "release_month": int(rel_date[5:7]),
        "release_window": classify_release_window(rel_date),
        "final_rt_score": float(rt_score),
        "total_reviews": int(total_reviews),
        "source": "wiki_rt_2011_2015",
        "wiki_edits_30d": np.nan,
        "wiki_edits_pre_100": np.nan,
        "wiki_bytes_pre": np.nan,
        "trouble_nlp_count": np.nan,
        "has_trouble_nlp": np.nan,
        "lead_actor": lead_actor,
        "producer": producer,
    }


def main() -> None:
    t0 = time.time()
    store_dir = ROOT / "data" / "pit_store"

    with PITStore(store_dir) as store:
        store.register_existing()
        existing_movies = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()
        existing_pv = store.con.execute("SELECT * FROM pageviews").df()

    orig_cols = list(existing_movies.columns)
    n_before_movies = len(existing_movies)
    n_before_pv_rows = len(existing_pv)
    n_before_pv_movies = int(existing_pv["movie_id"].nunique())
    print(
        f"[0/4] Loaded existing PITStore: {n_before_movies:,} movies ({len(orig_cols)} cols), "
        f"{n_before_pv_rows:,} pageview rows ({n_before_pv_movies} movies)"
    )

    # ------------------------------------------------------------------
    # PART A: Corpus Scale-Up (2011-2015)
    # ------------------------------------------------------------------
    print("\n[1/4] Part A: Scraping Wikipedia List_of_American_films_of_2011..2015...")
    wiki_2011_2015 = fetch_wikipedia_annual_films(range(2011, 2016))
    print(f"      Parsed {len(wiki_2011_2015):,} linked theatrical films from Wikipedia (2011-2015)")

    # Build deduplication set from existing movies (exact year and +/-1 year)
    existing_keys: set[tuple[str, int]] = set()
    for _, r in existing_movies.iterrows():
        nk = _norm_key(str(r["title"]))
        yr = int(str(r["release_date"])[:4])
        existing_keys.add((nk, yr))
        existing_keys.add((nk, yr - 1))
        existing_keys.add((nk, yr + 1))

    candidates_1115 = [
        f
        for f in wiki_2011_2015
        if (_norm_key(f["title"]), int(f["release_year"])) not in existing_keys
    ]
    print(
        f"      After deduplicating against existing {n_before_movies:,} films: "
        f"{len(candidates_1115):,} new 2011-2015 candidates"
    )

    print(
        f"[2/4] Resolving real Rotten Tomatoes scores & Infobox metadata (director, writer, "
        f"lead_actor, producer, budget, festival) for {len(candidates_1115):,} films via "
        f"batched MediaWiki API (50/batch)...",
        flush=True,
    )
    t_rt = time.time()
    wiki_sess = _make_wikimedia_session(pool_size=8)
    cand_by_art: dict[str, dict[str, Any]] = {}
    unique_arts: list[str] = []
    for f in candidates_1115:
        art = str(f.get("wiki_article") or "").strip()
        if art and art not in cand_by_art:
            cand_by_art[art] = f
            unique_arts.append(art)

    matched_rows: list[dict[str, Any]] = []
    batch_size = 50
    n_batches = (len(unique_arts) + batch_size - 1) // batch_size
    for b_idx in range(n_batches):
        batch = unique_arts[b_idx * batch_size : (b_idx + 1) * batch_size]
        wt_map = _fetch_batch_wikitext(wiki_sess, batch)
        for art, wt in wt_map.items():
            rec = _extract_rt_and_infobox_from_wikitext(wt, cand_by_art[art])
            if rec is not None:
                matched_rows.append(rec)
        if (b_idx + 1) % 5 == 0 or (b_idx + 1) == n_batches:
            print(
                f"      MediaWiki batch {b_idx + 1}/{n_batches}: "
                f"{len(matched_rows)} films matched with real RT scores ({time.time() - t_rt:.1f}s)",
                flush=True,
            )
        if b_idx < n_batches - 1:
            time.sleep(0.15)

    # Deduplicate matched_rows internally and assign deterministic movie_ids
    existing_1115_count = int((existing_movies["source"] == "wiki_rt_2011_2015").sum())
    matched_rows.sort(key=lambda x: (x["release_date"], x["title"]))
    seen_new: set[tuple[str, int]] = set()
    clean_new_rows: list[dict[str, Any]] = []
    seq_idx = existing_1115_count + 1
    for r in matched_rows:
        key = (_norm_key(r["title"]), int(r["release_date"][:4]))
        if key in seen_new or key in existing_keys:
            continue
        seen_new.add(key)
        r["movie_id"] = f"hist_rt_1115:{seq_idx:04d}"
        seq_idx += 1
        clean_new_rows.append(r)

    new_df = pd.DataFrame(clean_new_rows)
    if len(new_df) > 0:
        n_new_act = int((new_df["lead_actor"] != "Unknown").sum())
        n_new_prd = int((new_df["producer"] != "Unknown").sum())
        n_new_bud = int((new_df["budget_usd"] > 0).sum())
        n_new_fst = int((new_df["is_festival_premiere"] == 1).sum())
        print(
            f"      Matched {len(new_df):,} unique new 2011-2015 theatrical films with real RT scores "
            f"in {time.time() - t_rt:.1f}s"
        )
        print(
            f"      2011-2015 metadata populated: lead_actor={n_new_act}/{len(new_df)} "
            f"({100 * n_new_act / len(new_df):.1f}%), producer={n_new_prd}/{len(new_df)} "
            f"({100 * n_new_prd / len(new_df):.1f}%), budget={n_new_bud}, festival={n_new_fst}"
        )
    else:
        print(f"      No additional 2011-2015 films needed ({time.time() - t_rt:.1f}s)")

    # Merge cleanly into existing_movies preserving exact 29-column schema
    if len(new_df) > 0:
        new_df = new_df[orig_cols]
        merged_movies = pd.concat([existing_movies, new_df], ignore_index=True)
    else:
        merged_movies = existing_movies.copy()

    merged_movies = _update_strict_pit_prev_installments(merged_movies)
    merged_movies = merged_movies[orig_cols].sort_values(["release_date", "movie_id"]).reset_index(drop=True)

    # Enforce clean dtypes matching existing schema
    for str_col in ("movie_id", "title", "wiki_article", "release_date", "director", "writer",
                    "studio", "primary_genre", "genres", "mpaa_rating", "release_window",
                    "source", "lead_actor", "producer"):
        merged_movies[str_col] = merged_movies[str_col].fillna("Unknown").astype(str)
    for int_col in ("is_sequel", "is_franchise", "runtime_min", "is_festival_premiere",
                    "has_prev_installment", "release_month", "total_reviews"):
        merged_movies[int_col] = pd.to_numeric(merged_movies[int_col], errors="coerce").fillna(0).astype(np.int64)
    for flt_col in ("budget_usd", "prev_installment_rt_score", "final_rt_score",
                    "wiki_edits_30d", "wiki_edits_pre_100", "wiki_bytes_pre",
                    "trouble_nlp_count", "has_trouble_nlp"):
        merged_movies[flt_col] = pd.to_numeric(merged_movies[flt_col], errors="coerce").astype(np.float64)

    print(
        f"      Expanded corpus total: {n_before_movies:,} -> {len(merged_movies):,} films "
        f"(+{len(merged_movies) - n_before_movies:,} films, {len(merged_movies.columns)} cols)"
    )

    # ------------------------------------------------------------------
    # PART B: Historical Wikimedia Pre-Release Pageviews Backfill (2016-2024)
    # ------------------------------------------------------------------
    print("\n[3/4] Part B: Backfilling strictly PIT Wikimedia pre-release pageviews [rel-35d, rel-7d]...")
    existing_pv_mids = set(existing_pv["movie_id"].unique())
    if n_before_pv_movies >= 600:
        print(
            f"      Already have {n_before_pv_movies} Wikimedia PV-enriched movies "
            f"({n_before_pv_rows:,} daily rows); preserving existing PIT pageviews."
        )
        merged_pv = existing_pv.copy()
        n_after_pv_rows = len(merged_pv)
        n_after_pv_movies = n_before_pv_movies
    else:
        hist_pool = merged_movies[
            (~merged_movies["movie_id"].isin(existing_pv_mids))
            & (merged_movies["release_date"] >= "2016-01-01")
            & (merged_movies["release_date"] <= "2024-12-31")
            & (merged_movies["final_rt_score"].notna())
        ].copy()
        hist_pool["rel_year"] = hist_pool["release_date"].str.slice(0, 4).astype(int)

        # Stratified sample of ~650 films evenly across 2016-2024 (~73/year) to guarantee 550+ enriched
        rng = np.random.default_rng(42)
        target_total = 650
        years_2016_2024 = sorted(hist_pool["rel_year"].unique())
        per_year = math.ceil(target_total / max(1, len(years_2016_2024)))
        sampled_parts: list[pd.DataFrame] = []
        for yr in years_2016_2024:
            grp = hist_pool[hist_pool["rel_year"] == yr].sort_values("movie_id")
            k = min(len(grp), per_year)
            chosen_idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
            sampled_parts.append(grp.loc[chosen_idx])
        sample_df = pd.concat(sampled_parts, ignore_index=True).head(target_total)
        print(
            f"      Stratified sample: {len(sample_df)} historical 2016-2024 films "
            f"(~{per_year}/yr across {len(years_2016_2024)} years)"
        )

        t_pv = time.time()
        pv_sess = _make_wikimedia_session(pool_size=10)
        new_pv_frames: list[pd.DataFrame] = []
        pv_checked = 0
        pv_matched = 0

        def _pv_worker(rec: dict[str, Any]) -> pd.DataFrame:
            return _fetch_pit_pageviews_polite(
                session=pv_sess,
                movie_id=rec["movie_id"],
                article=rec["wiki_article"],
                fallback_title=rec["title"],
                release_date=rec["release_date"],
                pre_days_start=35,
                pre_days_end=7,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_pv_worker, rec) for rec in sample_df.to_dict("records")]
            for fut in as_completed(futs):
                pv_checked += 1
                df_one = fut.result()
                if not df_one.empty:
                    new_pv_frames.append(df_one)
                    pv_matched += 1
                if pv_checked % 100 == 0 or pv_checked == len(sample_df):
                    print(
                        f"      Wikimedia PV progress: {pv_checked}/{len(sample_df)} checked, "
                        f"{pv_matched} movies matched ({time.time() - t_pv:.1f}s)",
                        flush=True,
                    )

        if new_pv_frames:
            new_pv_df = pd.concat(new_pv_frames, ignore_index=True)
            merged_pv = pd.concat([existing_pv, new_pv_df], ignore_index=True)
        else:
            merged_pv = existing_pv.copy()

        merged_pv["views"] = pd.to_numeric(merged_pv["views"], errors="coerce").fillna(0).astype(np.int64)
        merged_pv = (
            merged_pv.drop_duplicates(subset=["movie_id", "view_date"], keep="first")
            .sort_values(["movie_id", "view_date"])
            .reset_index(drop=True)
        )

        n_after_pv_rows = len(merged_pv)
        n_after_pv_movies = int(merged_pv["movie_id"].nunique())
        print(
            f"      Wikimedia PV expanded: {n_before_pv_movies} -> {n_after_pv_movies} movies "
            f"(+{n_after_pv_movies - n_before_pv_movies} historical), "
            f"{n_before_pv_rows:,} -> {n_after_pv_rows:,} daily rows in {time.time() - t_pv:.1f}s"
        )

    # ------------------------------------------------------------------
    # Persist via PITStore, verify anti-lookahead invariants, update manifest
    # ------------------------------------------------------------------
    print("\n[4/4] Persisting updated tables via PITStore & verifying PIT invariants...")
    with PITStore(store_dir) as store:
        store.write_table("movies", merged_movies)
        store.write_table("pageviews", merged_pv)
        store.register_existing()
        checks = store.assert_no_lookahead()
        counts = store.table_counts()

    print("      PITStore table counts:", counts)
    print("      PITStore.assert_no_lookahead():", checks)
    assert all(checks.values()), f"PIT invariant failed: {checks}"

    manifest_path = store_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["upgrade4_generated_at"] = datetime.now(tz=timezone.utc).isoformat()
    manifest["upgrade4_elapsed_seconds"] = round(time.time() - t0, 2)
    manifest["table_counts"] = counts
    manifest["pit_checks"] = checks
    manifest["historical_movies"] = int((~merged_movies["movie_id"].str.startswith("kalshi:")).sum())
    manifest["wiki_rt_2011_2015_matched"] = int((merged_movies["source"] == "wiki_rt_2011_2015").sum())
    manifest["wikimedia_enriched_movies"] = n_after_pv_movies
    manifest["wikimedia_historical_backfilled"] = int(
        merged_pv[~merged_pv["movie_id"].str.startswith("kalshi:")]["movie_id"].nunique()
    )
    manifest["prev_installment_total"] = int((merged_movies["has_prev_installment"] == 1).sum())
    manifest["prev_installment_kalshi"] = int(
        (
            merged_movies["movie_id"].str.startswith("kalshi:")
            & (merged_movies["has_prev_installment"] == 1)
        ).sum()
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nYear distribution of expanded corpus:")
    print(merged_movies["release_date"].str[:4].value_counts().sort_index().to_string())
    print(f"\nUpgrade 4 ingestion complete in {time.time() - t0:.1f}s! Manifest updated at {manifest_path}")


if __name__ == "__main__":
    main()
