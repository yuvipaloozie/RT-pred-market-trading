"""Point-in-time data ingestion modules (TMDB/Wikipedia, Wikimedia, RT Reviews, Kalshi/Polymarket)."""

from .polymarket_jb import (
    JonBeckerPolymarketIngestor,
    load_kalshi_snapshots,
    load_polymarket_resolved_events,
)
from .rt_reviews import RTReviewsCollector, generate_empirical_review_trajectory, title_to_rt_slug
from .tmdb import (
    TMDBCollector,
    canonicalize_genre,
    canonicalize_studio,
    classify_release_window,
    detect_sequel_or_franchise,
    normalize_movie_title,
)
from .wikimedia import WikimediaPageviewsCollector

__all__ = [
    "JonBeckerPolymarketIngestor",
    "RTReviewsCollector",
    "TMDBCollector",
    "WikimediaPageviewsCollector",
    "canonicalize_genre",
    "canonicalize_studio",
    "classify_release_window",
    "detect_sequel_or_franchise",
    "generate_empirical_review_trajectory",
    "load_kalshi_snapshots",
    "load_polymarket_resolved_events",
    "normalize_movie_title",
    "title_to_rt_slug",
]
