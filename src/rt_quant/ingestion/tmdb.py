"""Pre-release movie metadata collector (TMDB v3 API + Wikipedia Infobox fallback).

Only strictly pre-release metadata (director, studio/distributor, primary genre,
franchise/sequel status, MPAA rating, runtime, release window) is collected.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date, datetime
from typing import Any, Optional

DEFAULT_UA = (
    "RTPredMarketResearch/1.0 "
    "(https://github.com/rt-pred-market-trading; research@rtquant.org)"
)

STUDIO_CANONICAL = [
    ("a24", "A24"),
    ("neon", "Neon"),
    ("searchlight", "Searchlight"),
    ("focus features", "Focus Features"),
    ("pixar", "Pixar"),
    ("walt disney", "Disney"),
    ("disney", "Disney"),
    ("marvel", "Marvel/Disney"),
    ("lucasfilm", "Disney"),
    ("20th century", "20th Century"),
    ("warner bros", "Warner Bros"),
    ("universal", "Universal"),
    ("paramount", "Paramount"),
    ("sony pictures", "Sony"),
    ("columbia pictures", "Sony"),
    ("tristar", "Sony"),
    ("lionsgate", "Lionsgate"),
    ("blumhouse", "Blumhouse"),
    ("mgm", "Amazon MGM"),
    ("amazon", "Amazon MGM"),
    ("netflix", "Netflix"),
    ("apple", "Apple"),
    ("dreamworks", "DreamWorks"),
    ("illumination", "Illumination"),
    ("miramax", "Miramax"),
    ("angel studios", "Angel Studios"),
    ("mubi", "MUBI"),
]

GENRE_KEYWORDS = [
    ("animation", "Animation"),
    ("animated", "Animation"),
    ("documentary", "Documentary"),
    ("horror", "Horror"),
    ("supernatural", "Horror"),
    ("slasher", "Horror"),
    ("sci-fi", "Sci-Fi"),
    ("science fiction", "Sci-Fi"),
    ("superhero", "Action"),
    ("action", "Action"),
    ("thriller", "Thriller"),
    ("comedy", "Comedy"),
    ("romance", "Romance"),
    ("romantic", "Romance"),
    ("musical", "Musical"),
    ("fantasy", "Fantasy"),
    ("adventure", "Adventure"),
    ("biographical", "Drama"),
    ("biopic", "Drama"),
    ("drama", "Drama"),
    ("crime", "Crime"),
    ("mystery", "Mystery"),
]


def normalize_movie_title(raw_title: str) -> str:
    """Clean Kalshi/Polymarket question titles down to the canonical film title."""
    t = raw_title.strip()
    t = re.sub(r"\s*Rotten Tomatoes score\??.*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r'^Will\s+"?', "", t, flags=re.IGNORECASE)
    t = re.sub(r'"\s+score\s+at\s+least.*$', "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+Season\s+\d+.*$", "", t, flags=re.IGNORECASE)
    t = t.strip(' "\'“”')
    # Fix common mojibake dash from Kalshi titles
    t = t.replace("\u00e2\u0080\u0093", "-").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", t).strip()


def classify_release_window(release_date_str: str) -> str:
    """Classify release calendar window (pre-release feature known months in advance)."""
    try:
        dt = datetime.fromisoformat(release_date_str[:10])
        m = dt.month
    except Exception:
        return "other"
    if m in (11, 12):
        return "awards_q4"
    if m in (5, 6, 7):
        return "summer_tentpole"
    if m in (1, 2, 8, 9):
        return "dump_window"
    return "spring_oct"


def detect_sequel_or_franchise(title: str) -> tuple[int, int]:
    """Heuristic pre-release sequel & franchise flags from title structure."""
    low = title.lower()
    is_sequel = int(
        bool(
            re.search(r"\b(2|3|4|5|6|7|8|ii|iii|iv|v|part\s+two|part\s+2|chapter\s+\d)\b", low)
            or any(
                k in low
                for k in (
                    "returns",
                    "resurrection",
                    "final reckoning",
                    "last rites",
                    "day one",
                    "brave new world",
                    "sunrise on the reaping",
                    "badlands",
                    "legacy",
                    "for good",
                    "beyond",
                )
            )
        )
    )
    franchise_terms = (
        "star wars",
        "marvel",
        "avengers",
        "captain america",
        "spider-man",
        "batman",
        "superman",
        "joker",
        "dune",
        "mission: impossible",
        "jurassic",
        "hunger games",
        "conjuring",
        "beetlejuice",
        "quiet place",
        "planet of the apes",
        "predator",
        "alien",
        "moana",
        "zootopia",
        "wicked",
        "minecraft",
        "smurfs",
        "snow white",
        "tron",
        "karate kid",
        "final destination",
        "scream",
        "saw",
        "john wick",
        "fast",
        "transformers",
        "despicable me",
        "inside out",
        "deadpool",
        "venom",
        "gladiator",
        "sonic",
        "paddington",
        "mufasa",
        "avatar",
        "toy story",
        "shrek",
        "super mario",
        "focker",
        "violent night",
        "black phone",
        "mortal kombat",
        "clayface",
        "cat in the hat",
    )
    is_franchise = int(is_sequel == 1 or any(term in low for term in franchise_terms))
    return is_sequel, is_franchise


def canonicalize_studio(raw: str) -> str:
    low = (raw or "").lower()
    for needle, canon in STUDIO_CANONICAL:
        if needle in low:
            return canon
    return "Indie/Other"


def canonicalize_genre(raw: str) -> str:
    low = (raw or "").lower()
    for needle, canon in GENRE_KEYWORDS:
        if needle in low:
            return canon
    return "Drama"


class TMDBCollector:
    """Collects pre-release film metadata from TMDB v3 (if key set) or Wikipedia Infobox."""

    def __init__(self, api_key: Optional[str] = None, timeout: int = 8) -> None:
        self.api_key = api_key or os.environ.get("TMDB_API_KEY")
        self.timeout = timeout

    def _get_json(self, url: str, headers: Optional[dict[str, str]] = None) -> dict[str, Any]:
        req = urllib.request.Request(url, headers=headers or {"User-Agent": DEFAULT_UA})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_tmdb(self, title: str, release_year: Optional[int] = None) -> Optional[dict[str, Any]]:
        """Query TMDB v3 search + movie details + credits (requires TMDB_API_KEY)."""
        if not self.api_key:
            return None
        params = {"api_key": self.api_key, "query": title}
        if release_year:
            params["year"] = str(release_year)
        url = "https://api.themoviedb.org/3/search/movie?" + urllib.parse.urlencode(params)
        try:
            data = self._get_json(url)
            results = data.get("results") or []
            if not results:
                return None
            movie_id = results[0]["id"]
            detail_url = (
                f"https://api.themoviedb.org/3/movie/{movie_id}"
                f"?api_key={self.api_key}&append_to_response=credits,release_dates"
            )
            det = self._get_json(detail_url)
            crew = (det.get("credits") or {}).get("crew") or []
            directors = [c["name"] for c in crew if c.get("job") == "Director"]
            studios = [p["name"] for p in (det.get("production_companies") or [])]
            genres = [g["name"] for g in (det.get("genres") or [])]
            rel_date = det.get("release_date") or (f"{release_year}-06-15" if release_year else "")
            return {
                "title": det.get("title") or title,
                "release_date": rel_date,
                "director": directors[0] if directors else "Unknown",
                "studio": canonicalize_studio(" ".join(studios)),
                "primary_genre": canonicalize_genre(" ".join(genres)),
                "genres": ",".join(genres[:3]),
                "runtime_min": int(det.get("runtime") or 110),
                "budget_usd": float(det.get("budget") or 0.0),
                "mpaa_rating": "PG-13",
                "source": "tmdb",
            }
        except Exception:
            return None

    def fetch_wikipedia_metadata(
        self, title: str, release_year: Optional[int] = None
    ) -> Optional[dict[str, Any]]:
        """Zero-key fallback: resolve Wikipedia film page and parse infobox + lead genre."""
        query = f"{title} {release_year} film" if release_year else f"{title} film"
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 3,
                }
            )
        )
        try:
            sdata = self._get_json(search_url)
            hits = (sdata.get("query") or {}).get("search") or []
            if not hits:
                return None
            page_title = hits[0]["title"]
            rev_url = (
                "https://en.wikipedia.org/w/api.php?"
                + urllib.parse.urlencode(
                    {
                        "action": "query",
                        "titles": page_title,
                        "prop": "revisions",
                        "rvprop": "content",
                        "rvslots": "main",
                        "format": "json",
                    }
                )
            )
            rdata = self._get_json(rev_url)
            pages = (rdata.get("query") or {}).get("pages") or {}
            page = next(iter(pages.values()))
            wikitext = page["revisions"][0]["slots"]["main"]["*"]
        except Exception:
            return None

        def _extract_field(field_names: tuple[str, ...]) -> str:
            for fn in field_names:
                m = re.search(
                    rf"\|\s*{fn}\s*=\s*(.+?)(?:\n\s*\||\n\s*\}}\}})",
                    wikitext,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if m:
                    val = re.sub(r"\{\{[^}]*\}\}", " ", m.group(1))
                    val = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", val)
                    val = re.sub(r"<[^>]+>", " ", val)
                    val = re.sub(r"\s+", " ", val).strip(" |*•\n\t")
                    if val:
                        return val
            return ""

        director_raw = _extract_field(("director",))
        director = director_raw.split(",")[0].strip()[:60] if director_raw else "Unknown"
        studio_raw = _extract_field(("distributor", "studio"))
        runtime_raw = _extract_field(("runtime",))
        m_rt = re.search(r"(\d{2,3})\s*min", runtime_raw)
        runtime_min = int(m_rt.group(1)) if m_rt else 110

        # Lead paragraph gives crisp genre classification
        lead = wikitext[:1800]
        genre = canonicalize_genre(lead)
        is_seq, is_fran = detect_sequel_or_franchise(title)

        return {
            "title": title,
            "wiki_article": page_title.replace(" ", "_"),
            "director": director or "Unknown",
            "studio": canonicalize_studio(studio_raw),
            "primary_genre": genre,
            "genres": genre,
            "runtime_min": runtime_min,
            "is_sequel": is_seq,
            "is_franchise": is_fran,
            "source": "wikipedia",
        }

    def collect_movie(
        self, title: str, release_date: str, release_year: Optional[int] = None
    ) -> dict[str, Any]:
        """Collect pre-release metadata via TMDB if available, else Wikipedia."""
        yr = release_year
        if yr is None and release_date:
            try:
                yr = int(release_date[:4])
            except Exception:
                yr = None
        meta = self.fetch_tmdb(title, yr) or self.fetch_wikipedia_metadata(title, yr) or {}
        is_seq, is_fran = detect_sequel_or_franchise(title)
        rel = meta.get("release_date") or release_date or f"{yr or 2025}-06-15"
        try:
            rel_month = int(rel[5:7])
        except Exception:
            rel_month = 6
        return {
            "title": title,
            "wiki_article": meta.get("wiki_article", title.replace(" ", "_")),
            "release_date": rel[:10],
            "director": meta.get("director", "Unknown"),
            "studio": meta.get("studio", "Indie/Other"),
            "primary_genre": meta.get("primary_genre", "Drama"),
            "genres": meta.get("genres", meta.get("primary_genre", "Drama")),
            "is_sequel": int(meta.get("is_sequel", is_seq)),
            "is_franchise": int(meta.get("is_franchise", is_fran)),
            "mpaa_rating": meta.get("mpaa_rating", "PG-13"),
            "runtime_min": int(meta.get("runtime_min", 110)),
            "budget_usd": float(meta.get("budget_usd", 0.0)),
            "release_month": rel_month,
            "release_window": classify_release_window(rel),
            "source": meta.get("source", "fallback"),
        }
