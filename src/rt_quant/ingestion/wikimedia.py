"""Strictly point-in-time Wikimedia pre-release daily pageviews collector.

Fetches daily English Wikipedia pageviews strictly up to `as_of_date` (typically
`release_date - 7d`, i.e., before critic review embargoes lift) so hype velocity
and attention levels are 100% free of post-release lookahead.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd

DEFAULT_UA = (
    "RTPredMarketResearch/1.0 "
    "(https://github.com/rt-pred-market-trading; research@rtquant.org)"
)


class WikimediaPageviewsCollector:
    """Client for the Wikimedia REST Pageviews API with strict pre-release windows."""

    BASE_URL = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        "en.wikipedia/all-access/user/{article}/daily/{start}/{end}"
    )

    def __init__(self, timeout: int = 8, user_agent: str = DEFAULT_UA) -> None:
        self.timeout = timeout
        self.user_agent = user_agent

    def fetch_pre_release_daily(
        self,
        movie_id: str,
        article: str,
        release_date: str | date | datetime,
        pre_days_start: int = 35,
        pre_days_end: int = 7,
    ) -> pd.DataFrame:
        """Fetch daily pageviews strictly within `[release - pre_days_start, release - pre_days_end]`."""
        if isinstance(release_date, datetime):
            rel = release_date.date()
        elif isinstance(release_date, date):
            rel = release_date
        else:
            rel = date.fromisoformat(str(release_date)[:10])

        start_dt = rel - timedelta(days=int(pre_days_start))
        end_dt = rel - timedelta(days=int(pre_days_end))
        if end_dt < start_dt:
            raise ValueError("pre_days_end must be <= pre_days_start")

        encoded = urllib.parse.quote(article.replace(" ", "_"), safe="")
        url = self.BASE_URL.format(
            article=encoded,
            start=start_dt.strftime("%Y%m%d"),
            end=end_dt.strftime("%Y%m%d"),
        )
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return pd.DataFrame(columns=["movie_id", "article", "view_date", "views"])

        rows = []
        for item in payload.get("items", []):
            ts = str(item.get("timestamp", ""))[:8]
            if len(ts) != 8:
                continue
            d = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
            # Hard PIT guard: never emit a row after end_dt
            if d > end_dt.isoformat():
                continue
            rows.append(
                {
                    "movie_id": movie_id,
                    "article": article,
                    "view_date": d,
                    "views": int(item.get("views", 0)),
                }
            )
        return pd.DataFrame(rows, columns=["movie_id", "article", "view_date", "views"])

    @staticmethod
    def summarize_hype_features(pv_df: pd.DataFrame) -> dict[str, float]:
        """Compute PIT pre-release hype level and momentum from daily pageviews."""
        if pv_df.empty:
            return {
                "wiki_views_7d_mean": 0.0,
                "wiki_views_21d_mean": 0.0,
                "log_wiki_views_7d": 0.0,
                "wiki_momentum": 0.0,
            }
        ordered = pv_df.sort_values("view_date")
        recent_7 = float(ordered.tail(7)["views"].mean())
        prior = ordered.iloc[:-7]
        prior_mean = float(prior["views"].mean()) if len(prior) > 0 else recent_7
        import math

        log_7 = math.log1p(max(0.0, recent_7))
        momentum = math.log1p(max(0.0, recent_7)) - math.log1p(max(0.0, prior_mean))
        return {
            "wiki_views_7d_mean": recent_7,
            "wiki_views_21d_mean": prior_mean,
            "log_wiki_views_7d": log_7,
            "wiki_momentum": momentum,
        }
