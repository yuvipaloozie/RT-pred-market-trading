"""Point-in-Time YouTube Official Trailer engagement ingestor.

Fetches official trailer metadata (video_id, publish_date, views, likes,
like_to_view_ratio, trailer_lead_days) using public YouTube search + watch
pages (no API key required) and optional Return YouTube Dislike (RYD) vote
ratios for live/audit diagnostics.

PIT Discipline Note:
- `trailer_publish_date` and `trailer_lead_days = (release_date - publish_date).days`
  are 100% strictly Point-in-Time even when backfilled historically, provided
  we enforce `publish_date < release_date - 7 days`.
- `views`, `likes`, and `dislikes` backfilled *after* theatrical release contain
  some post-release accumulation/sentiment drift (ex-post proxy). In Phase 4 live
  paper trading, `fetch_trailer_snapshot()` is called at `T-14d` before release,
  making every metric 100% strictly Point-in-Time.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from typing import Any, Optional

import numpy as np
import pandas as pd


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_OFFICIAL_CHANNELS = (
    "universal", "warner", "sony", "disney", "pixar", "marvel", "paramount",
    "lionsgate", "a24", "neon", "searchlight", "focus features", "20th century",
    "mgm", "amazon", "apple tv", "netflix", "rotten tomatoes trailers",
    "ign", "fandango", "one media", "kino check", "filmselect", "ifc",
    "bleecker", "mubi", "blumhouse", "dreamworks", "illumination", "peacock",
    "hbo", "hulu", "max", "stx", "miramax", "columbia", "tristar",
)


def _http_get(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _parse_int(val: Optional[str]) -> Optional[int]:
    if not val:
        return None
    cleaned = re.sub(r"[^\d]", "", val)
    return int(cleaned) if cleaned else None


def _title_tokens(text: str) -> set[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is"}
    return {t for t in clean.split() if len(t) > 1 and t not in stop}


def search_trailer_candidates(title: str, year: Optional[int], max_candidates: int = 4) -> list[str]:
    """Return top YouTube videoIds for '<title> <year> official trailer'."""
    q_str = f"{title} {year} official trailer" if year else f"{title} official trailer"
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q_str)}"
    html = _http_get(url, timeout=12)
    raw_ids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
    seen: list[str] = []
    for vid in raw_ids:
        if vid not in seen:
            seen.append(vid)
        if len(seen) >= max_candidates:
            break
    return seen


def fetch_watch_metadata(video_id: str) -> dict[str, Any]:
    """Parse viewCount, likeCount, publishDate, title, channel from YouTube watch HTML."""
    html = _http_get(f"https://www.youtube.com/watch?v={video_id}", timeout=12)

    title_m = re.search(r'"title":"([^"]+)"', html)
    author_m = re.search(r'"author":"([^"]+)"', html)
    views_m = re.search(r'"viewCount":"(\d+)"', html)
    pub_m = re.search(r'"publishDate":"([^"]+)"', html)
    dur_m = re.search(r'"lengthSeconds":"(\d+)"', html)

    # Like count appears in several possible JSON shapes
    likes_m = (
        re.search(r'"likeCount":(\d+)', html)
        or re.search(r'"label":"([\d,]+) likes"', html)
        or re.search(r'"accessibilityText":"like this video along with ([\d,]+) other people"', html)
        or re.search(r'"defaultText":\{"accessibility":\{"accessibilityData":\{"label":"([\d,]+) likes"', html)
    )

    pub_date: Optional[str] = None
    if pub_m:
        pub_date = pub_m.group(1)[:10]

    return {
        "video_id": video_id,
        "video_title": title_m.group(1) if title_m else "",
        "channel": author_m.group(1) if author_m else "",
        "views": _parse_int(views_m.group(1)) if views_m else None,
        "likes": _parse_int(likes_m.group(1)) if likes_m else None,
        "publish_date": pub_date,
        "duration_sec": _parse_int(dur_m.group(1)) if dur_m else None,
    }


def fetch_ryd_votes(video_id: str) -> dict[str, Any]:
    """Optional Return YouTube Dislike API lookup (rate-limited ~100/min)."""
    try:
        raw = _http_get(f"https://returnyoutubedislikeapi.com/votes?videoId={video_id}", timeout=8)
        d = json.loads(raw)
        likes = d.get("likes")
        dislikes = d.get("dislikes")
        ratio = None
        if likes is not None and dislikes is not None and (likes + dislikes) > 0:
            ratio = float(likes) / float(likes + dislikes)
        return {
            "ryd_likes": likes,
            "ryd_dislikes": dislikes,
            "ryd_like_ratio": ratio,
            "ryd_rating": d.get("rating"),
        }
    except Exception:
        return {
            "ryd_likes": None,
            "ryd_dislikes": None,
            "ryd_like_ratio": None,
            "ryd_rating": None,
        }


def fetch_movie_trailer(
    movie_id: str,
    title: str,
    release_date: Optional[str],
    fetch_ryd: bool = False,
) -> dict[str, Any]:
    """Find best matching pre-release official trailer for a movie."""
    rel_dt: Optional[date] = None
    year: Optional[int] = None
    if release_date:
        try:
            rel_dt = datetime.strptime(str(release_date)[:10], "%Y-%m-%d").date()
            year = rel_dt.year
        except Exception:
            pass

    base = {
        "movie_id": movie_id,
        "title": title,
        "release_date": str(release_date)[:10] if release_date else None,
        "video_id": None,
        "video_title": None,
        "channel": None,
        "publish_date": None,
        "trailer_lead_days": None,
        "views": None,
        "likes": None,
        "like_view_ratio": None,
        "duration_sec": None,
        "is_pre_release_pit": False,
        "ryd_dislikes": None,
        "ryd_like_ratio": None,
        "ryd_rating": None,
        "snapshot_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }

    try:
        candidates = search_trailer_candidates(title, year, max_candidates=3)
    except Exception:
        return base

    t_tokens = _title_tokens(title)
    best: Optional[dict[str, Any]] = None
    best_score = -1e9

    for vid in candidates:
        try:
            meta = fetch_watch_metadata(vid)
        except Exception:
            continue

        vt = (meta.get("video_title") or "").lower()
        ch = (meta.get("channel") or "").lower()
        views = meta.get("views") or 0
        dur = meta.get("duration_sec") or 0

        # Skip full movies, reactions, reviews, and >6-min videos
        if any(bad in vt for bad in ("reaction", "review", "breakdown", "explained", "ending", "full movie")):
            continue
        if dur > 420 or (dur > 0 and dur < 30):
            continue

        # Title token overlap check
        vt_tokens = _title_tokens(vt)
        overlap = len(t_tokens & vt_tokens) / max(len(t_tokens), 1)
        if overlap < 0.45 and title.lower() not in vt:
            continue

        # Check publish date vs release date
        lead_days: Optional[int] = None
        is_pre = False
        if rel_dt and meta.get("publish_date"):
            try:
                p_dt = datetime.strptime(meta["publish_date"], "%Y-%m-%d").date()
                lead_days = (rel_dt - p_dt).days
                # Official theatrical trailers drop 7 to 550 days before release
                if 7 <= lead_days <= 550:
                    is_pre = True
                elif lead_days < -30 or lead_days > 900:
                    continue
            except Exception:
                pass

        score = math.log1p(views) + 3.0 * overlap
        if "trailer" in vt or "teaser" in vt:
            score += 3.0
        if "official" in vt:
            score += 2.0
        if any(oc in ch for oc in _OFFICIAL_CHANNELS):
            score += 2.5
        if is_pre:
            score += 4.0

        if score > best_score:
            best_score = score
            best = {**meta, "trailer_lead_days": lead_days, "is_pre_release_pit": is_pre}

    if not best:
        return base

    views = best.get("views")
    likes = best.get("likes")
    lvr = (float(likes) / float(views)) if (likes is not None and views and views > 0) else None

    out = {
        **base,
        "video_id": best["video_id"],
        "video_title": best["video_title"],
        "channel": best["channel"],
        "publish_date": best["publish_date"],
        "trailer_lead_days": best["trailer_lead_days"],
        "views": views,
        "likes": likes,
        "like_view_ratio": lvr,
        "duration_sec": best["duration_sec"],
        "is_pre_release_pit": best["is_pre_release_pit"],
    }

    if fetch_ryd and best.get("video_id"):
        ryd = fetch_ryd_votes(best["video_id"])
        out["ryd_dislikes"] = ryd["ryd_dislikes"]
        out["ryd_like_ratio"] = ryd["ryd_like_ratio"]
        out["ryd_rating"] = ryd["ryd_rating"]

    return out


def ingest_trailers_batch(
    movies_df: pd.DataFrame,
    max_workers: int = 6,
    ryd_movie_ids: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Concurrently fetch trailer metadata for a DataFrame of movies."""
    ryd_set = ryd_movie_ids or set()
    rows: list[dict[str, Any]] = []

    def _task(rec: dict[str, Any]) -> dict[str, Any]:
        mid = str(rec["movie_id"])
        return fetch_movie_trailer(
            movie_id=mid,
            title=str(rec["title"]),
            release_date=rec.get("release_date"),
            fetch_ryd=(mid in ryd_set),
        )

    records = movies_df[["movie_id", "title", "release_date"]].to_dict("records")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_task, r) for r in records]
        for f in as_completed(futs):
            try:
                rows.append(f.result())
            except Exception:
                pass

    return pd.DataFrame(rows)
