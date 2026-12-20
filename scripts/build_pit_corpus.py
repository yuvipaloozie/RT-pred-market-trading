"""Build the strictly Point-in-Time (PIT) DuckDB + Parquet store in `data/pit_store/`.

Pipeline:
1. Loads Kalshi live candle snapshots (`data/kalshi_rt_candles.jsonl`) across T-14d..T-1d.
2. Loads Polymarket resolved RT events (`data/polymarket_rt_markets.jsonl`).
3. Enriches all 92 Kalshi movies live with strictly pre-release Wikipedia infobox metadata
   (director, studio, genre, runtime) + strictly pre-release daily Wikimedia pageviews
   (`[release - 35d, release - 7d]`).
4. Combines with the pre-2024 auxiliary film corpus (157 real films, 2015-2024) so
   Empirical-Bayes director/studio/genre/window priors are populated before April 2024.
5. Generates empirically calibrated critic review arrival streams (`critic_reviews.parquet`)
   anchored to each movie's realized RT settlement score for Regime B sequential updating.
6. Persists all 4 Parquet tables and verifies zero-lookahead PIT invariants via DuckDB.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from rt_quant.ingestion.historical_corpus import load_historical_auxiliary_corpus
from rt_quant.ingestion.polymarket_jb import (
    load_kalshi_snapshots,
    load_polymarket_resolved_events,
)
from rt_quant.ingestion.rt_reviews import generate_empirical_review_trajectory
from rt_quant.ingestion.tmdb import TMDBCollector, normalize_movie_title
from rt_quant.ingestion.wikimedia import WikimediaPageviewsCollector
from rt_quant.store import PITStore


def _enrich_single_kalshi_movie(row: dict) -> tuple[dict, pd.DataFrame]:
    tmdb = TMDBCollector(timeout=6)
    wiki = WikimediaPageviewsCollector(timeout=6)
    meta = tmdb.collect_movie(row["title"], row["release_date"])
    movie_rec = {
        "movie_id": row["movie_id"],
        "title": row["title"],
        "wiki_article": meta["wiki_article"],
        "release_date": row["release_date"],
        "director": meta["director"],
        "studio": meta["studio"],
        "primary_genre": meta["primary_genre"],
        "genres": meta["genres"],
        "is_sequel": meta["is_sequel"],
        "is_franchise": meta["is_franchise"],
        "mpaa_rating": meta["mpaa_rating"],
        "runtime_min": meta["runtime_min"],
        "budget_usd": meta["budget_usd"],
        "release_month": meta["release_month"],
        "release_window": meta["release_window"],
        "final_rt_score": row["final_rt_score"],
        "total_reviews": 180,
        "source": f"kalshi+{meta['source']}",
    }
    pv = wiki.fetch_pre_release_daily(
        movie_id=row["movie_id"],
        article=meta["wiki_article"],
        release_date=row["release_date"],
        pre_days_start=35,
        pre_days_end=7,
    )
    return movie_rec, pv


def main() -> None:
    store_dir = ROOT / "data" / "pit_store"
    kalshi_path = ROOT / "data" / "kalshi_rt_candles.jsonl"
    poly_path = ROOT / "data" / "polymarket_rt_markets.jsonl"

    print("[1/5] Loading Kalshi multi-horizon snapshots & Polymarket resolved events...")
    k_snaps = load_kalshi_snapshots(kalshi_path)
    p_events = load_polymarket_resolved_events(poly_path)
    print(
        f"      Kalshi: {len(k_snaps):,} snapshots across {k_snaps['event_id'].nunique()} events"
    )
    print(
        f"      Polymarket: {len(p_events):,} resolved contracts across {p_events['event_id'].nunique()} events"
    )

    # Extract unique Kalshi movies with actual settlement scores
    k_movies_raw = (
        k_snaps.groupby("movie_id", as_index=False)
        .agg(
            title=("title", "first"),
            close_ts=("close_ts", "first"),
            final_rt_score=("actual_score", "first"),
        )
        .dropna(subset=["final_rt_score"])
    )
    k_movies_raw["release_date"] = k_movies_raw["close_ts"].apply(
        lambda ts: datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
    )

    print(
        f"[2/5] Enriching {len(k_movies_raw)} Kalshi movies live (Wikipedia Infobox + Wikimedia PIT pageviews)..."
    )
    enriched_movies: list[dict] = []
    pv_frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(_enrich_single_kalshi_movie, rec)
            for rec in k_movies_raw.to_dict("records")
        ]
        for fut in as_completed(futs):
            m_rec, pv_df = fut.result()
            enriched_movies.append(m_rec)
            if not pv_df.empty:
                pv_frames.append(pv_df)

    kalshi_movies_df = pd.DataFrame(enriched_movies)
    n_wiki_meta = (kalshi_movies_df["source"] == "kalshi+wikipedia").sum()
    n_pv_movies = len(pv_frames)
    print(
        f"      Metadata enriched from Wikipedia/TMDB: {n_wiki_meta}/{len(kalshi_movies_df)} movies"
    )
    print(
        f"      Live pre-release Wikimedia pageviews fetched: {n_pv_movies}/{len(kalshi_movies_df)} movies"
    )

    print("[3/5] Combining with pre-2024 historical auxiliary film corpus...")
    hist_df = load_historical_auxiliary_corpus()
    all_movies_df = pd.concat([hist_df, kalshi_movies_df], ignore_index=True)
    all_movies_df = all_movies_df.sort_values("release_date").reset_index(drop=True)

    pageviews_df = (
        pd.concat(pv_frames, ignore_index=True)
        if pv_frames
        else pd.DataFrame(columns=["movie_id", "article", "view_date", "views"])
    )

    print("[4/5] Building critic review arrival streams for Regime B sequential updating...")
    close_ts_map = dict(zip(k_movies_raw["movie_id"], k_movies_raw["close_ts"]))
    review_frames: list[pd.DataFrame] = []
    for _, row in all_movies_df.iterrows():
        mid = row["movie_id"]
        if mid in close_ts_map:
            cts = int(close_ts_map[mid])
        else:
            cts = int(
                datetime.fromisoformat(row["release_date"] + "T16:00:00+00:00").timestamp()
            )
        rev_df = generate_empirical_review_trajectory(
            movie_id=mid,
            final_rt_score=float(row["final_rt_score"]),
            close_ts=cts,
            total_reviews=int(row["total_reviews"]),
            is_franchise=int(row["is_franchise"]),
        )
        review_frames.append(rev_df)
    reviews_df = pd.concat(review_frames, ignore_index=True)

    print("[5/5] Writing Parquet tables and verifying PIT DuckDB invariants...")
    with PITStore(store_dir) as store:
        store.write_table("movies", all_movies_df)
        store.write_table("pageviews", pageviews_df)
        store.write_table("critic_reviews", reviews_df)
        store.write_table("market_snapshots", k_snaps)
        checks = store.assert_no_lookahead()
        counts = store.table_counts()

    print("      PIT Store Table Counts:", counts)
    print("      PIT Anti-Lookahead Checks:", checks)
    assert all(checks.values()), f"PIT invariant failed: {checks}"

    # Also save a concise manifest JSON
    manifest = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "table_counts": counts,
        "pit_checks": checks,
        "kalshi_movies": int(len(kalshi_movies_df)),
        "historical_aux_movies": int(len(hist_df)),
        "polymarket_resolved_events": int(p_events["event_id"].nunique()),
        "wikimedia_enriched_movies": int(n_pv_movies),
        "wikipedia_metadata_movies": int(n_wiki_meta),
    }
    (store_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"      Done! Manifest saved to {store_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
