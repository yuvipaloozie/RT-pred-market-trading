"""Live Rotten Tomatoes critic review-count & Tomatometer status checker.

Used as a hard Regime A pre-embargo gate in Phase 4 live paper trading:
if `critic_review_count > 0` (or a live Tomatometer score is already posted,
e.g. after a NYFF / Sundance / TIFF festival premiere), the film is immediately
classified as `POST_EMBARGO` (Regime B) and blocked from Regime A `BUY NO`,
regardless of `days_to_close`.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any, Optional

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _slugify_rt(title: str) -> str:
    clean = re.sub(r"[^a-z0-9\s]", "", title.lower()).strip()
    return re.sub(r"\s+", "_", clean)


def _fetch_html(url: str, timeout: int = 6) -> Optional[str]:
    try:
        req = urllib.request.Request(url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    return None


def _parse_rt_page(html: str) -> tuple[int, Optional[float]]:
    """Extract (critic_review_count, tomatometer_score) from an RT movie page."""
    review_count = 0
    score: Optional[float] = None

    # 1. Try embedded JSON-LD or media-scorecard-json
    m_sc = re.search(
        r'<script[^>]+id="media-scorecard-json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if m_sc:
        try:
            d = json.loads(m_sc.group(1))
            crit = d.get("criticsScore") or {}
            rc = crit.get("reviewCount")
            sc = crit.get("score") or crit.get("scorePercent")
            if rc is not None:
                review_count = max(review_count, int(re.sub(r"[^\d]", "", str(rc)) or 0))
            if sc is not None and str(sc).strip():
                sv = float(re.sub(r"[^\d.]", "", str(sc)))
                if 0.0 <= sv <= 100.0:
                    score = sv
        except Exception:
            pass

    # 2. Try JSON-LD aggregateRating
    for m_ld in re.finditer(
        r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        try:
            obj = json.loads(m_ld.group(1))
            if isinstance(obj, dict):
                ar = obj.get("aggregateRating") or {}
                rc = ar.get("reviewCount") or ar.get("ratingCount")
                sv = ar.get("ratingValue")
                if rc is not None:
                    review_count = max(review_count, int(re.sub(r"[^\d]", "", str(rc)) or 0))
                if score is None and sv is not None:
                    fsv = float(sv)
                    if 0.0 <= fsv <= 100.0:
                        score = fsv
        except Exception:
            continue

    # 3. Regex fallback for reviewCount / criticsScore in hydrated props
    if review_count == 0:
        m_rc = re.search(r'"reviewCount"\s*:\s*(\d+)', html)
        if m_rc:
            review_count = int(m_rc.group(1))
    if score is None:
        m_cs = re.search(r'"tomatometerscore"\s*:\s*"?(\d{1,3})"?', html, flags=re.IGNORECASE)
        if m_cs:
            score = float(m_cs.group(1))

    return review_count, score


def fetch_rt_review_status(
    title: str,
    year: Optional[int] = None,
    timeout: int = 6,
) -> dict[str, Any]:
    """Fetch live Rotten Tomatoes critic review count & score for an upcoming movie.

    Returns `{critic_review_count, rt_score_live, rt_url, checked}` without raising.
    """
    slug = _slugify_rt(title)
    candidates: list[str] = []
    if year:
        candidates.append(f"https://www.rottentomatoes.com/m/{slug}_{year}")
    candidates.append(f"https://www.rottentomatoes.com/m/{slug}")
    if slug.startswith("the_"):
        candidates.append(f"https://www.rottentomatoes.com/m/{slug[4:]}")

    for url in candidates:
        html = _fetch_html(url, timeout=timeout)
        if not html:
            continue
        # Basic title sanity check to avoid unrelated older movies with the same slug
        if year:
            # If the page explicitly mentions a much older release year (>3 yrs prior) without our year, skip
            y_str = str(year)
            prev_y = str(year - 1)
            if y_str not in html and prev_y not in html and f"_{year}" not in url:
                continue
        rc, sc = _parse_rt_page(html)
        return {
            "critic_review_count": int(rc),
            "rt_score_live": sc,
            "rt_url": url,
            "checked": True,
        }

    return {
        "critic_review_count": 0,
        "rt_score_live": None,
        "rt_url": None,
        "checked": False,
    }
