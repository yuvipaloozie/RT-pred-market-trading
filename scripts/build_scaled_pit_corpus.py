"""Build the scaled strictly Point-in-Time (PIT) DuckDB + Parquet store in `data/pit_store/`.

Scales the historical theatrical film corpus from ~250 films to 800-1,200+ real historical
theatrical films (2015-2026) with real Rotten Tomatoes Tomatometer scores, and enriches all
Kalshi prediction-market movies with high-signal pre-release features:
  - Wikipedia Infobox metadata: director, writer, studio, primary_genre, runtime_min,
    budget_usd, is_festival_premiere, preceded_by
  - Live Rotten Tomatoes scorecard fallback for pre-release metadata (director, mpaa_rating,
    runtime_min, genres)
  - Strictly PIT prior-installment RT score (`prev_installment_rt_score`, `has_prev_installment`)
    computed exclusively from films released strictly before `current_release_date`
  - Strictly PIT pre-release Wikimedia daily pageviews (`[release_date - 35d, release_date - 7d]`)
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from rt_quant.ingestion.historical_corpus import load_historical_auxiliary_corpus
from rt_quant.ingestion.polymarket_jb import (
    load_kalshi_snapshots,
    load_polymarket_resolved_events,
)
from rt_quant.ingestion.rt_reviews import (
    BROWSER_UA,
    generate_empirical_review_trajectory,
    title_to_rt_slug,
)
from rt_quant.ingestion.tmdb import (
    DEFAULT_UA,
    canonicalize_genre,
    canonicalize_studio,
    classify_release_window,
    detect_sequel_or_franchise,
    normalize_movie_title,
)
from rt_quant.ingestion.wikimedia import WikimediaPageviewsCollector
from rt_quant.store import PITStore

WIKI_API = "https://en.wikipedia.org/w/api.php"

MONTH_MAP = {
    "JANUARY": 1,
    "FEBRUARY": 2,
    "MARCH": 3,
    "APRIL": 4,
    "MAY": 5,
    "JUNE": 6,
    "JULY": 7,
    "AUGUST": 8,
    "SEPTEMBER": 9,
    "OCTOBER": 10,
    "NOVEMBER": 11,
    "DECEMBER": 12,
}

FESTIVAL_PATTERNS = re.compile(
    r"\b("
    r"cannes\s+film\s+festival|festival\s+de\s+cannes|premiered\s+at\s+(?:the\s+)?cannes|"
    r"venice\s+(?:international\s+)?film\s+festival|premiered\s+at\s+(?:the\s+)?venice|"
    r"sundance\s+film\s+festival|premiered\s+at\s+(?:the\s+)?sundance|"
    r"toronto\s+international\s+film\s+festival|\bTIFF\b|"
    r"south\s+by\s+southwest|\bSXSW\b|"
    r"telluride\s+film\s+festival|"
    r"berlin\s+international\s+film\s+festival|berlinale|"
    r"cinemacon"
    r")\b",
    flags=re.IGNORECASE,
)

# Franchise stem fallbacks for sequels whose title does not contain the exact prior title
FRANCHISE_STEM_ALIASES: dict[str, list[str]] = {
    "furiosa": ["mad max: fury road"],
    "mufasa": ["the lion king"],
    "twisters": ["twister"],
    "kingdom of the planet of the apes": ["war for the planet of the apes"],
    "deadpool & wolverine": ["deadpool 2", "deadpool"],
    "alien: romulus": ["alien: covenant"],
    "captain america: brave new world": ["captain america: civil war"],
    "jurassic world rebirth": ["jurassic world dominion"],
    "predator: badlands": ["prey"],
    "final destination bloodlines": ["final destination 5"],
    "28 years later": ["28 weeks later"],
    "karate kid: legends": ["the karate kid"],
    "tron: ares": ["tron: legacy"],
    "paddington in peru": ["paddington 2"],
    "wicked: for good": ["wicked"],
    "bad boys: ride or die": ["bad boys for life"],
    "a quiet place: day one": ["a quiet place part ii", "a quiet place"],
    "venom: the last dance": ["venom: let there be carnage", "venom"],
    "joker: folie a deux": ["joker"],
    "beetlejuice beetlejuice": ["beetlejuice"],
    "mission: impossible - the final reckoning": ["mission: impossible - dead reckoning"],
    "avatar: fire and ash": ["avatar: the way of water"],
    "now you see me: now you don't": ["now you see me 2", "now you see me"],
    "the hunger games: sunrise on the reaping": [
        "the hunger games: the ballad of songbirds & snakes"
    ],
    "spider-man: brand new day": ["spider-man: no way home"],
    "knives out": ["glass onion", "knives out"],
    "wake up dead man": ["glass onion", "knives out"],
    "glass onion": ["knives out"],
    "superman": ["man of steel"],
    "the fantastic four: first steps": ["fantastic four"],
}


def _norm_key(title: str) -> str:
    """Canonical lowercase alphanumeric key for deduplication and title lookup."""
    s = normalize_movie_title(title).lower()
    # Normalize common accented characters
    replacements = {
        "à": "a",
        "á": "a",
        "â": "a",
        "ä": "a",
        "é": "e",
        "è": "e",
        "ê": "e",
        "ë": "e",
        "í": "i",
        "î": "i",
        "ï": "i",
        "ó": "o",
        "ô": "o",
        "ö": "o",
        "ú": "u",
        "û": "u",
        "ü": "u",
        "ñ": "n",
        "ç": "c",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _strip_wiki_markup(text: str) -> str:
    """Strip common MediaWiki templates, links, refs, and HTML tags."""
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.S | re.I)
    s = re.sub(r"<ref[^/>]*/>", " ", s, flags=re.I)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    # Strip wrapper template openings like {{Plainlist|, {{ubl|, {{nowrap|
    s = re.sub(
        r"\{\{(?:plainlist|ubl|unbulleted list|hlist|flatlist|nowrap|US\$|usd)\s*\|?",
        " ",
        s,
        flags=re.I,
    )
    # Remove any remaining simple templates
    for _ in range(2):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = s.replace("{{", " ").replace("}}", " ")
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" |*•\n\t;")


def _first_person_name(raw: str) -> str:
    """Extract the first clean person name from a multi-value infobox string."""
    if not raw:
        return "Unknown"
    # Split on bullet '*', newline, pipe, semicolon, or comma
    parts = re.split(r"[\*\n|;,]", raw)
    for p in parts:
        cleaned = re.sub(r"\([^)]*\)", "", p).strip(" |*•\n\t;:-")
        if cleaned and len(cleaned) >= 2:
            return cleaned[:60]
    return "Unknown"


def _parse_runtime_str(runtime_str: Optional[str]) -> Optional[int]:
    """Parse RT runtime strings like '2h 46m', '1h 35m', '95m' into minutes."""
    if not runtime_str:
        return None
    h = 0
    m = 0
    mh = re.search(r"(\d+)\s*h", runtime_str, flags=re.I)
    mm = re.search(r"(\d+)\s*m", runtime_str, flags=re.I)
    if mh:
        h = int(mh.group(1))
    if mm:
        m = int(mm.group(1))
    total = h * 60 + m
    if total > 0:
        return total
    m_plain = re.search(r"(\d{2,3})", runtime_str)
    return int(m_plain.group(1)) if m_plain else None


def _parse_budget_usd(raw_budget: str) -> float:
    """Parse Wikipedia infobox budget strings into USD float (0.0 if unknown)."""
    if not raw_budget:
        return 0.0
    s = raw_budget.replace(",", "").replace("–", "-").replace("—", "-")
    # Look for $X-Y million or $X million or $X billion
    m = re.search(
        r"(?:US)?\$\s*(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?\s*(million|billion|thousand|m\b|b\b)?",
        s,
        flags=re.I,
    )
    if not m:
        return 0.0
    lo = float(m.group(1))
    hi = float(m.group(2)) if m.group(2) else lo
    val = 0.5 * (lo + hi)
    unit = (m.group(3) or "").lower()
    if unit.startswith("b"):
        return val * 1e9
    if unit.startswith("m"):
        return val * 1e6
    if unit.startswith("t"):
        return val * 1e3
    # If bare number >= 100000, assume already in USD
    if val >= 100_000:
        return val
    return 0.0


def _make_session(user_agent: str, pool_size: int = 16) -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": user_agent})
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


WIKI_SESSION = _make_session(DEFAULT_UA, pool_size=16)
RT_SESSION = _make_session(BROWSER_UA, pool_size=16)


def _wiki_get_json(params: dict[str, Any], timeout: int = 10) -> dict[str, Any]:
    resp = WIKI_SESSION.get(WIKI_API, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# 1. Wikipedia Annual Theatrical Film List Scraper (2016-2024)
# ---------------------------------------------------------------------------


def _parse_cast_and_crew(cell: str) -> tuple[str, str]:
    """Extract (director, writer) from the 'Cast and crew' cell in Wikipedia annual lists."""
    clean = _strip_wiki_markup(cell)
    segments = [seg.strip() for seg in clean.split(";") if seg.strip()]
    director = "Unknown"
    writer = "Unknown"
    for seg in segments:
        low = seg.lower()
        if director == "Unknown" and "director" in low:
            # Strip parenthetical role
            name_part = re.sub(r"\([^)]*\)", "", seg).strip(" ,;")
            if name_part:
                director = name_part.split(",")[0].strip()[:60]
        if writer == "Unknown" and any(
            kw in low for kw in ("screenplay", "writer", "written", "story")
        ):
            name_part = re.sub(r"\([^)]*\)", "", seg).strip(" ,;")
            if name_part:
                writer = name_part.split(",")[0].strip()[:60]
        if director != "Unknown" and writer != "Unknown":
            break
    return director or "Unknown", writer or "Unknown"


def fetch_wikipedia_annual_films(years: range = range(2016, 2025)) -> list[dict[str, Any]]:
    """Fetch and parse `List_of_American_films_of_<year>` for all requested years."""
    all_films: list[dict[str, Any]] = []

    def _fetch_year(year: int) -> list[dict[str, Any]]:
        try:
            data = _wiki_get_json(
                {
                    "action": "query",
                    "titles": f"List_of_American_films_of_{year}",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "format": "json",
                },
                timeout=15,
            )
            pages = (data.get("query") or {}).get("pages") or {}
            page = next(iter(pages.values()))
            wikitext = page["revisions"][0]["slots"]["main"]["*"]
        except Exception as exc:
            print(f"      [WARN] Failed to fetch Wikipedia list for {year}: {exc}")
            return []

        films: list[dict[str, Any]] = []
        # Extract all wikitable blocks after January
        start_m = re.search(r"==\s*January", wikitext, flags=re.I)
        body = wikitext[start_m.start() :] if start_m else wikitext

        current_month = 1
        current_day = 1

        # Split by table rows `|-`
        rows = re.split(r"\n\|-\s*", body)
        for row_text in rows:
            # Stop at non-film sections
            if re.search(r"==\s*(?:References|See also|External links)", row_text, flags=re.I):
                break

            lines = [ln.strip() for ln in row_text.splitlines() if ln.strip()]
            if not lines:
                continue

            # Check for month header cell (e.g. `! rowspan="18" ... | J<br />A<br />N...`)
            content_cells: list[str] = []
            for ln in lines:
                if ln.startswith("{|") or ln.startswith("|}") or ln.startswith("<!--"):
                    continue
                if ln.startswith("!"):
                    # Could be month cell or table header
                    parts = ln.split("|")
                    tail = parts[-1]
                    letters = re.sub(r"<br\s*/?>|\s+|'", "", tail, flags=re.I).upper()
                    if letters in MONTH_MAP:
                        current_month = MONTH_MAP[letters]
                    continue
                if ln.startswith("|"):
                    raw_ln = ln[1:].strip()
                    # Check if this line is a day cell like `rowspan="3" style=... | '''8'''`
                    day_m = re.match(
                        r"^(?:[^|]*\|\s*)?'''(\d{1,2})'''\s*$", raw_ln
                    )
                    if day_m:
                        d_val = int(day_m.group(1))
                        if 1 <= d_val <= 31:
                            current_day = d_val
                        continue
                    # Split inline `||` cells (avoiding `[[a|b]]` single pipe)
                    parts = re.split(r"\s*\|\|\s*", raw_ln)
                    for p in parts:
                        # Strip cell style attributes like `style="text-align:center;"| ...`
                        # Only if a single `|` appears before any `[[` or `''`
                        if re.match(r"^(?:style|align|rowspan|colspan)\s*=", p, flags=re.I):
                            idx_pipe = p.find("|")
                            if idx_pipe != -1:
                                p = p[idx_pipe + 1 :].strip()
                        content_cells.append(p)

            if len(content_cells) < 3:
                continue

            title_cell = content_cells[0]
            studio_cell = content_cells[1]
            crew_cell = content_cells[2]

            # Extract wiki_article and display title from title_cell
            link_m = re.search(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]", title_cell)
            if link_m:
                wiki_article = link_m.group(1).strip().replace(" ", "_")
                title = (link_m.group(2) or link_m.group(1)).strip()
            else:
                # Skip entries without a Wikipedia article link (mostly micro-budget VOD)
                continue

            title = _strip_wiki_markup(title)
            if not title or len(title) < 2:
                continue

            # Clamp day to valid calendar day
            max_day = 28 if current_month == 2 else (30 if current_month in (4, 6, 9, 11) else 31)
            safe_day = min(max(1, current_day), max_day)
            release_date = f"{year:04d}-{current_month:02d}-{safe_day:02d}"

            studio_raw = _strip_wiki_markup(studio_cell)
            studio = canonicalize_studio(studio_raw)
            director, writer = _parse_cast_and_crew(crew_cell)

            films.append(
                {
                    "title": title,
                    "wiki_article": wiki_article,
                    "release_date": release_date,
                    "release_year": year,
                    "studio_raw": studio_raw,
                    "studio": studio,
                    "director": director,
                    "writer": writer,
                }
            )
        return films

    with ThreadPoolExecutor(max_workers=9) as pool:
        futs = [pool.submit(_fetch_year, yr) for yr in years]
        for fut in as_completed(futs):
            all_films.extend(fut.result())

    # Deduplicate parsed Wikipedia rows by (norm_title, year)
    seen: set[tuple[str, int]] = set()
    deduped: list[dict[str, Any]] = []
    for f in sorted(all_films, key=lambda x: x["release_date"]):
        key = (_norm_key(f["title"]), int(f["release_year"]))
        if key not in seen:
            seen.add(key)
            deduped.append(f)
    return deduped


# ---------------------------------------------------------------------------
# 2. Rotten Tomatoes Live Scorecard Collector (with year verification)
# ---------------------------------------------------------------------------


def fetch_rt_scorecard_rich(
    title: str,
    target_year: Optional[int] = None,
    timeout: int = 4,
) -> Optional[dict[str, Any]]:
    """Fetch RT `/m/<slug>/reviews` JSON (trying `<slug>` and `<slug>_<year>`)."""
    base_slug = title_to_rt_slug(title)
    if not base_slug:
        return None

    candidate_slugs = [base_slug]
    if target_year is not None:
        candidate_slugs.append(f"{base_slug}_{target_year}")

    best_unverified: Optional[dict[str, Any]] = None

    for slug in candidate_slugs:
        url = f"https://www.rottentomatoes.com/m/{slug}/reviews"
        try:
            resp = RT_SESSION.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            html = resp.text
        except Exception:
            continue

        blocks = re.findall(
            r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', html, re.S
        )
        for blk in blocks:
            if '"emsId"' not in blk or '"tomatometerScore"' not in blk:
                continue
            try:
                data = json.loads(blk)
                media = data.get("media") or {}
                tm = media.get("tomatometerScore") or {}
                score_val = tm.get("value")
                rel_yr_raw = media.get("releaseYear")
                rel_yr = int(rel_yr_raw) if rel_yr_raw and str(rel_yr_raw).isdigit() else None

                dirs = [
                    d.get("name")
                    for d in (media.get("directors") or [])
                    if isinstance(d, dict) and d.get("name")
                ]
                genres_list = media.get("genres") or []
                if isinstance(genres_list, list):
                    genres_clean = [str(g).strip() for g in genres_list if g]
                else:
                    genres_clean = []

                rec = {
                    "rt_slug": slug,
                    "ems_id": media.get("emsId"),
                    "rt_score": float(score_val) if score_val is not None else None,
                    "rt_state": tm.get("state"),
                    "director": dirs[0] if dirs else None,
                    "mpaa_rating": media.get("rating"),
                    "runtime_min": _parse_runtime_str(media.get("runTime")),
                    "genres": genres_clean,
                    "production_companies": media.get("productionCompanies") or "",
                    "rt_release_year": rel_yr,
                }

                # Verify year match if target_year is known
                if target_year is not None and rel_yr is not None:
                    if abs(rel_yr - target_year) <= 1:
                        return rec
                    else:
                        # Wrong movie (e.g. original vs remake); keep trying `<slug>_<year>`
                        continue
                if best_unverified is None:
                    best_unverified = rec
                return rec
            except Exception:
                continue

    return best_unverified


# ---------------------------------------------------------------------------
# 3. Rich Wikipedia Infobox + Festival + Preceded_By + Wikimedia Collector
# ---------------------------------------------------------------------------


def fetch_rich_wikipedia_metadata(
    title: str,
    release_year: Optional[int] = None,
    timeout: int = 8,
) -> Optional[dict[str, Any]]:
    """Resolve Wikipedia film article and extract rich pre-release infobox & festival signals."""

    def _fetch_page_wikitext(page_titles: list[str]) -> Optional[tuple[str, str]]:
        try:
            rdata = _wiki_get_json(
                {
                    "action": "query",
                    "titles": "|".join(page_titles),
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "redirects": 1,
                    "format": "json",
                },
                timeout=timeout,
            )
            pages = (rdata.get("query") or {}).get("pages") or {}
            candidates: list[tuple[int, str, str]] = []
            for p in pages.values():
                if "missing" in p or "revisions" not in p:
                    continue
                pt = p.get("title", "")
                wt = p["revisions"][0]["slots"]["main"]["*"]
                has_infobox = 1 if re.search(r"\{\{\s*Infobox\s+film", wt, flags=re.I) else 0
                yr_match = (
                    1
                    if (release_year and (str(release_year) in pt or str(release_year) in wt[:1500]))
                    else 0
                )
                score = has_infobox * 10 + yr_match * 3
                candidates.append((score, pt, wt))
            if not candidates:
                return None
            candidates.sort(key=lambda x: x[0], reverse=True)
            if candidates[0][0] >= 10:
                return candidates[0][1], candidates[0][2]
            return None
        except Exception:
            return None

    # Step A: Direct title candidates (fast & exact)
    direct_titles = []
    if release_year:
        direct_titles.append(f"{title} ({release_year} film)")
        direct_titles.append(f"{title} ({release_year - 1} film)")
    direct_titles.append(f"{title} (film)")
    direct_titles.append(title)

    found = _fetch_page_wikitext(direct_titles)

    # Step B: Search fallback
    if found is None:
        query = f"{title} {release_year} film" if release_year else f"{title} film"
        try:
            sdata = _wiki_get_json(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 4,
                },
                timeout=timeout,
            )
            hits = (sdata.get("query") or {}).get("search") or []
            if hits:
                hit_titles = [h["title"] for h in hits[:3]]
                found = _fetch_page_wikitext(hit_titles)
                if found is None:
                    # Take top search hit even without Infobox film
                    rdata = _wiki_get_json(
                        {
                            "action": "query",
                            "titles": hits[0]["title"],
                            "prop": "revisions",
                            "rvprop": "content",
                            "rvslots": "main",
                            "redirects": 1,
                            "format": "json",
                        },
                        timeout=timeout,
                    )
                    pages = (rdata.get("query") or {}).get("pages") or {}
                    p = next(iter(pages.values()))
                    if "revisions" in p:
                        found = (p.get("title", hits[0]["title"]), p["revisions"][0]["slots"]["main"]["*"])
        except Exception:
            found = None

    if found is None:
        return None

    page_title, wikitext = found

    # Extract infobox slice to avoid matching fields elsewhere in article
    ib_start = re.search(r"\{\{\s*Infobox\s+film", wikitext, flags=re.I)
    infobox_text = wikitext[ib_start.start() : ib_start.start() + 5000] if ib_start else wikitext[:4000]

    def _extract_field(field_names: tuple[str, ...]) -> str:
        for fn in field_names:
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

    director_raw = _extract_field(("director",))
    director = _first_person_name(director_raw)

    writer_raw = _extract_field(("writer", "screenplay", "story"))
    writer = _first_person_name(writer_raw)

    studio_raw = _extract_field(("distributor", "studio", "production_companies"))
    runtime_raw = _extract_field(("runtime",))
    m_rt = re.search(r"(\d{2,3})\s*min", runtime_raw)
    runtime_min = int(m_rt.group(1)) if m_rt else None

    budget_raw = _extract_field(("budget",))
    budget_usd = _parse_budget_usd(budget_raw)

    preceded_by_raw = _extract_field(("preceded_by",))
    # Clean trailing year or notes from preceded_by
    preceded_by = re.sub(r"\s*\(\d{4}\).*$", "", preceded_by_raw).strip(" '\"")
    if len(preceded_by) < 2:
        preceded_by = ""

    # Festival premiere detection: check infobox released + lead + Release section
    rel_section_m = re.search(r"==\s*Release\s*==(.{0,2500})", wikitext, flags=re.I | re.S)
    festival_search_text = wikitext[:3500] + "\n" + (rel_section_m.group(1) if rel_section_m else "")
    is_festival_premiere = int(bool(FESTIVAL_PATTERNS.search(festival_search_text)))

    lead = wikitext[:2200]
    genre = canonicalize_genre(lead)
    is_seq, is_fran = detect_sequel_or_franchise(title)
    if preceded_by:
        is_seq = 1
        is_fran = 1

    return {
        "title": title,
        "wiki_article": page_title.replace(" ", "_"),
        "director": director or "Unknown",
        "writer": writer or "Unknown",
        "studio": canonicalize_studio(studio_raw),
        "primary_genre": genre,
        "genres": genre,
        "runtime_min": runtime_min,
        "budget_usd": budget_usd,
        "is_sequel": is_seq,
        "is_franchise": is_fran,
        "is_festival_premiere": is_festival_premiere,
        "preceded_by": preceded_by,
        "source": "wikipedia",
    }


def _enrich_single_kalshi_movie(row: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    title = row["title"]
    rel_date = row["release_date"]
    rel_year = int(rel_date[:4])
    rel_month = int(rel_date[5:7])

    wiki_meta = fetch_rich_wikipedia_metadata(title, release_year=rel_year, timeout=8) or {}
    rt_meta = fetch_rt_scorecard_rich(title, target_year=rel_year, timeout=7) or {}

    director = wiki_meta.get("director") or "Unknown"
    if director == "Unknown" and rt_meta.get("director"):
        director = str(rt_meta["director"])[:60]

    writer = wiki_meta.get("writer") or "Unknown"

    studio = wiki_meta.get("studio") or "Indie/Other"
    if studio == "Indie/Other" and rt_meta.get("production_companies"):
        studio = canonicalize_studio(str(rt_meta["production_companies"]))

    rt_genres = rt_meta.get("genres") or []
    primary_genre = wiki_meta.get("primary_genre") or "Drama"
    if primary_genre == "Drama" and rt_genres:
        primary_genre = canonicalize_genre(" ".join(rt_genres))
    genres_str = ",".join(rt_genres[:3]) if rt_genres else primary_genre

    runtime_min = wiki_meta.get("runtime_min") or rt_meta.get("runtime_min") or 110
    mpaa_rating = rt_meta.get("mpaa_rating") or "PG-13"
    budget_usd = float(wiki_meta.get("budget_usd") or 0.0)
    is_festival = int(wiki_meta.get("is_festival_premiere") or 0)
    preceded_by = wiki_meta.get("preceded_by") or ""

    is_seq, is_fran = detect_sequel_or_franchise(title)
    if wiki_meta.get("is_sequel"):
        is_seq = 1
    if wiki_meta.get("is_franchise") or preceded_by:
        is_fran = 1

    wiki_article = wiki_meta.get("wiki_article") or title.replace(" ", "_")
    src_tag = "kalshi+wikipedia" if wiki_meta else ("kalshi+rt" if rt_meta else "kalshi+fallback")

    movie_rec = {
        "movie_id": row["movie_id"],
        "title": title,
        "wiki_article": wiki_article,
        "release_date": rel_date,
        "director": director,
        "writer": writer,
        "studio": studio,
        "primary_genre": primary_genre,
        "genres": genres_str,
        "is_sequel": int(is_seq),
        "is_franchise": int(is_fran),
        "mpaa_rating": str(mpaa_rating),
        "runtime_min": int(runtime_min),
        "budget_usd": budget_usd,
        "is_festival_premiere": is_festival,
        "preceded_by": preceded_by,
        "release_month": rel_month,
        "release_window": classify_release_window(rel_date),
        "final_rt_score": float(row["final_rt_score"]),
        "total_reviews": 180,
        "source": src_tag,
    }

    wiki_pv = WikimediaPageviewsCollector(timeout=7)
    pv_df = wiki_pv.fetch_pre_release_daily(
        movie_id=row["movie_id"],
        article=wiki_article,
        release_date=rel_date,
        pre_days_start=35,
        pre_days_end=7,
    )
    # Fallback to raw title if disambiguated article returned empty
    if pv_df.empty and wiki_article != title.replace(" ", "_"):
        pv_df = wiki_pv.fetch_pre_release_daily(
            movie_id=row["movie_id"],
            article=title.replace(" ", "_"),
            release_date=rel_date,
            pre_days_start=35,
            pre_days_end=7,
        )

    return movie_rec, pv_df


# ---------------------------------------------------------------------------
# 4. Strictly PIT Prior-Installment RT Score Resolver
# ---------------------------------------------------------------------------


def _infer_prior_title_candidates(title: str, preceded_by: str = "") -> list[str]:
    """Generate ordered candidate prior-installment titles from infobox or title structure."""
    cands: list[str] = []
    if preceded_by:
        cands.append(preceded_by)

    norm = _norm_key(title)
    if norm in FRANCHISE_STEM_ALIASES:
        cands.extend(FRANCHISE_STEM_ALIASES[norm])

    # Numeric sequel: "Inside Out 2" -> "Inside Out"; "Sonic the Hedgehog 3" -> "Sonic the Hedgehog 2", "Sonic the Hedgehog"
    m_num = re.match(r"^(.+?)\s+(\d+)$", title.strip())
    if m_num:
        stem = m_num.group(1).strip(" :-")
        num = int(m_num.group(2))
        if num >= 3:
            cands.append(f"{stem} {num - 1}")
        if num >= 2:
            cands.append(stem)

    # Roman numeral sequel: "Gladiator II" -> "Gladiator"; "Creed III" -> "Creed II", "Creed"
    roman_map = {"ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
    m_rom = re.match(r"^(.+?)\s+(ii|iii|iv|v|vi)$", title.strip(), flags=re.I)
    if m_rom:
        stem = m_rom.group(1).strip(" :-")
        n = roman_map[m_rom.group(2).lower()]
        inv = {2: "II", 3: "III", 4: "IV", 5: "V"}
        if n >= 3:
            cands.append(f"{stem} {inv[n - 1]}")
            cands.append(f"{stem} {n - 1}")
        cands.append(stem)

    # "Part Two" / "Part 2" / "Chapter 2"
    m_part = re.match(r"^(.+?)(?:[:\-]\s*|\s+)(?:part|chapter)\s+(?:two|ii|2|three|iii|3|four|iv|4)$", title.strip(), flags=re.I)
    if m_part:
        cands.append(m_part.group(1).strip(" :-"))

    # Colon subtitle: "Dune: Part Two" -> "Dune", "Mission: Impossible - Dead Reckoning" -> prefix
    if ":" in title:
        prefix = title.split(":", 1)[0].strip()
        if len(prefix) >= 4:
            cands.append(prefix)

    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        k = _norm_key(c)
        if k and k != norm and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def compute_strict_pit_prev_installment_scores(
    df: pd.DataFrame,
    fetch_external_for_kalshi: bool = True,
) -> pd.DataFrame:
    """Compute `prev_installment_rt_score` and `has_prev_installment` strictly PIT.

    Only uses films with `release_date < current_release_date`. For Kalshi movies whose
    `preceded_by` or franchise predecessor was released before 2015 (not in our 2015-2026
    corpus), fetches the predecessor's historical RT score while verifying
    `rt_release_year < current_release_year`.
    """
    out = df.sort_values("release_date").reset_index(drop=True).copy()

    # Build lookup index of all corpus movies by normalized title -> list of (release_date, rt_score)
    corpus_index: dict[str, list[tuple[str, float]]] = {}
    for _, r in out.iterrows():
        if pd.notna(r["final_rt_score"]):
            k = _norm_key(str(r["title"]))
            corpus_index.setdefault(k, []).append((str(r["release_date"]), float(r["final_rt_score"])))

    prev_scores: list[float] = [math.nan] * len(out)
    has_prev: list[int] = [0] * len(out)

    # First pass: resolve from strictly earlier rows in our corpus
    external_lookups: list[tuple[int, str, int]] = []  # (row_idx, cand_title, current_year)

    for idx, r in out.iterrows():
        cur_date = str(r["release_date"])
        cur_year = int(cur_date[:4])
        preceded_by = str(r.get("preceded_by") or "").strip()
        cands = _infer_prior_title_candidates(str(r["title"]), preceded_by=preceded_by)
        if not cands:
            continue

        matched_score: Optional[float] = None
        for cand in cands:
            ck = _norm_key(cand)
            hits = corpus_index.get(ck, [])
            # Strictly earlier release date
            earlier = [s for d, s in hits if d < cur_date]
            if earlier:
                # Most recent prior installment
                matched_score = earlier[-1]
                break

        if matched_score is not None:
            prev_scores[idx] = float(matched_score)
            has_prev[idx] = 1
        elif fetch_external_for_kalshi and str(r["movie_id"]).startswith("kalshi:") and cands:
            # Queue legacy predecessor (e.g. Gladiator 2000, Beetlejuice 1988) for strict PIT RT lookup
            external_lookups.append((idx, cands[0], cur_year))

    # Second pass: fetch legacy predecessor RT scores in parallel (strictly rt_release_year < cur_year)
    if external_lookups:
        def _lookup_legacy(item: tuple[int, str, int]) -> tuple[int, Optional[float]]:
            r_idx, cand_title, cur_yr = item
            sc = fetch_rt_scorecard_rich(cand_title, target_year=None, timeout=6)
            if sc and sc.get("rt_score") is not None:
                rt_yr = sc.get("rt_release_year")
                # Hard PIT guard: must be strictly earlier than current release year
                if rt_yr is not None and int(rt_yr) < cur_yr:
                    return r_idx, float(sc["rt_score"])
            return r_idx, None

        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_lookup_legacy, item) for item in external_lookups]
            for fut in as_completed(futs):
                r_idx, score = fut.result()
                if score is not None:
                    prev_scores[r_idx] = score
                    has_prev[r_idx] = 1

    out["prev_installment_rt_score"] = prev_scores
    out["has_prev_installment"] = has_prev
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    store_dir = ROOT / "data" / "pit_store"
    kalshi_path = ROOT / "data" / "kalshi_rt_candles.jsonl"
    poly_path = ROOT / "data" / "polymarket_rt_markets.jsonl"

    print("[1/6] Loading Kalshi multi-horizon snapshots & Polymarket resolved events...")
    k_snaps = load_kalshi_snapshots(kalshi_path)
    p_events = load_polymarket_resolved_events(poly_path)
    print(
        f"      Kalshi: {len(k_snaps):,} snapshots across {k_snaps['event_id'].nunique()} events"
    )
    print(
        f"      Polymarket: {len(p_events):,} resolved contracts across {p_events['event_id'].nunique()} events"
    )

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
    kalshi_keys: set[tuple[str, int]] = set()
    for _, r in k_movies_raw.iterrows():
        nk = _norm_key(r["title"])
        yr = int(r["release_date"][:4])
        kalshi_keys.add((nk, yr))
        kalshi_keys.add((nk, yr - 1))

    print(
        f"[2/6] Enriching {len(k_movies_raw)} Kalshi movies live "
        "(Wikipedia Infobox + Festival/Budget/Sequel + RT fallback + Wikimedia PIT pageviews)..."
    )
    enriched_kalshi: list[dict[str, Any]] = []
    pv_frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [
            pool.submit(_enrich_single_kalshi_movie, rec)
            for rec in k_movies_raw.to_dict("records")
        ]
        for fut in as_completed(futs):
            m_rec, pv_df = fut.result()
            enriched_kalshi.append(m_rec)
            if not pv_df.empty:
                pv_frames.append(pv_df)

    kalshi_movies_df = pd.DataFrame(enriched_kalshi)
    n_wiki_meta = int((kalshi_movies_df["source"] == "kalshi+wikipedia").sum())
    n_rt_or_wiki = int((kalshi_movies_df["source"] != "kalshi+fallback").sum())
    n_pv_movies = len(pv_frames)
    n_kalshi_budget = int((kalshi_movies_df["budget_usd"] > 0).sum())
    n_kalshi_fest = int((kalshi_movies_df["is_festival_premiere"] == 1).sum())
    print(
        f"      Kalshi metadata: {n_wiki_meta}/{len(kalshi_movies_df)} Wikipedia, "
        f"{n_rt_or_wiki}/{len(kalshi_movies_df)} total enriched | "
        f"budget={n_kalshi_budget}, festival={n_kalshi_fest} | "
        f"Wikimedia PV={n_pv_movies}/{len(kalshi_movies_df)} ({time.time() - t0:.1f}s)"
    )

    print("[3/6] Scraping Wikipedia List_of_American_films_of_2016..2024...")
    wiki_annual = fetch_wikipedia_annual_films(range(2016, 2025))
    print(f"      Parsed {len(wiki_annual):,} linked theatrical films from Wikipedia (2016-2024)")

    # Filter out films already in Kalshi
    wiki_candidates = [
        f
        for f in wiki_annual
        if (_norm_key(f["title"]), int(f["release_year"])) not in kalshi_keys
    ]
    # Prioritize major/recognized studios first, then remaining linked films, up to 1,450 candidates
    major_films = [f for f in wiki_candidates if f["studio"] != "Indie/Other"]
    indie_films = [f for f in wiki_candidates if f["studio"] == "Indie/Other"]
    # Keep all major studio films + sample of indie films (evenly across years) to hit ~1,200 RT fetches
    max_candidates = 1200
    if len(major_films) + len(indie_films) > max_candidates:
        rem = max(0, max_candidates - len(major_films))
        step = max(1, len(indie_films) // max(1, rem))
        selected_indie = indie_films[::step][:rem]
        rt_candidates = major_films + selected_indie
    else:
        rt_candidates = major_films + indie_films

    print(
        f"[4/6] Fetching real Rotten Tomatoes scores for {len(rt_candidates):,} historical films "
        "(ThreadPoolExecutor max_workers=12)...",
        flush=True,
    )
    t_rt = time.time()
    wiki_rt_rows: list[dict[str, Any]] = []

    def _fetch_hist_rt(film: dict[str, Any]) -> Optional[dict[str, Any]]:
        sc = fetch_rt_scorecard_rich(
            film["title"], target_year=int(film["release_year"]), timeout=4
        )
        if not sc or sc.get("rt_score") is None:
            return None
        score_val = float(sc["rt_score"])
        if not (0.0 <= score_val <= 100.0):
            return None

        director = film["director"]
        if director == "Unknown" and sc.get("director"):
            director = str(sc["director"])[:60]

        studio = film["studio"]
        if studio == "Indie/Other" and sc.get("production_companies"):
            studio = canonicalize_studio(str(sc["production_companies"]))

        rt_genres = sc.get("genres") or []
        primary_genre = canonicalize_genre(" ".join(rt_genres)) if rt_genres else "Drama"
        genres_str = ",".join(rt_genres[:3]) if rt_genres else primary_genre

        runtime_min = int(sc.get("runtime_min") or 108)
        mpaa_rating = str(sc.get("mpaa_rating") or "PG-13")
        is_seq, is_fran = detect_sequel_or_franchise(film["title"])
        rel_date = film["release_date"]

        return {
            "title": film["title"],
            "wiki_article": film["wiki_article"],
            "release_date": rel_date,
            "director": director,
            "writer": film["writer"],
            "studio": studio,
            "primary_genre": primary_genre,
            "genres": genres_str,
            "is_sequel": int(is_seq),
            "is_franchise": int(is_fran),
            "mpaa_rating": mpaa_rating,
            "runtime_min": runtime_min,
            "budget_usd": 0.0,
            "is_festival_premiere": 0,
            "preceded_by": "",
            "release_month": int(rel_date[5:7]),
            "release_window": classify_release_window(rel_date),
            "final_rt_score": score_val,
            "total_reviews": 160,
            "source": "wiki_rt_2016_2024",
        }

    completed = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_fetch_hist_rt, f) for f in rt_candidates]
        for fut in as_completed(futs):
            completed += 1
            res = fut.result()
            if res is not None:
                wiki_rt_rows.append(res)
            if completed % 250 == 0 or completed == len(rt_candidates):
                print(
                    f"      RT progress: {completed}/{len(rt_candidates)} checked, "
                    f"{len(wiki_rt_rows)} matched ({time.time() - t_rt:.1f}s)",
                    flush=True,
                )

    print(
        f"      Matched {len(wiki_rt_rows):,}/{len(rt_candidates):,} historical films with real RT scores "
        f"in {time.time() - t_rt:.1f}s"
    )

    # Merge curated historical auxiliary corpus + wiki_rt_rows (deduplicating by norm_title + year)
    hist_aux = load_historical_auxiliary_corpus()
    hist_aux["writer"] = "Unknown"
    hist_aux["is_festival_premiere"] = 0
    hist_aux["preceded_by"] = ""

    # Index wiki_rt_rows by (norm_title, year) so we can enrich hist_aux with writer/rating/genres
    wiki_rt_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in wiki_rt_rows:
        yr = int(row["release_date"][:4])
        wiki_rt_by_key[(_norm_key(row["title"]), yr)] = row

    merged_hist_rows: list[dict[str, Any]] = []
    seen_hist_keys: set[tuple[str, int]] = set()

    # Keep curated historical_corpus films first (excluding any that collide with Kalshi)
    for _, r in hist_aux.iterrows():
        nk = _norm_key(r["title"])
        yr = int(r["release_date"][:4])
        if (nk, yr) in kalshi_keys:
            continue
        rec = r.to_dict()
        match = wiki_rt_by_key.get((nk, yr)) or wiki_rt_by_key.get((nk, yr - 1)) or wiki_rt_by_key.get((nk, yr + 1))
        if match:
            if rec.get("writer", "Unknown") == "Unknown" and match.get("writer", "Unknown") != "Unknown":
                rec["writer"] = match["writer"]
            if match.get("mpaa_rating"):
                rec["mpaa_rating"] = match["mpaa_rating"]
            if match.get("genres"):
                rec["genres"] = match["genres"]
            if match.get("wiki_article"):
                rec["wiki_article"] = match["wiki_article"]
        merged_hist_rows.append(rec)
        seen_hist_keys.add((nk, yr))

    # Append remaining unique wiki_rt_rows
    wiki_idx = 1
    for row in sorted(wiki_rt_rows, key=lambda x: x["release_date"]):
        nk = _norm_key(row["title"])
        yr = int(row["release_date"][:4])
        if (nk, yr) in kalshi_keys or (nk, yr) in seen_hist_keys or (nk, yr - 1) in seen_hist_keys or (nk, yr + 1) in seen_hist_keys:
            continue
        rec = dict(row)
        rec["movie_id"] = f"hist_rt:{wiki_idx:04d}"
        wiki_idx += 1
        merged_hist_rows.append(rec)
        seen_hist_keys.add((nk, yr))

    hist_all_df = pd.DataFrame(merged_hist_rows)
    print(
        f"      Combined unique historical corpus: {len(hist_all_df):,} films "
        f"(curated aux + Wikipedia/RT 2016-2024)"
    )

    # Combine historical + Kalshi and compute strictly PIT prev_installment_rt_score
    all_movies_df = pd.concat([hist_all_df, kalshi_movies_df], ignore_index=True)
    all_movies_df = compute_strict_pit_prev_installment_scores(
        all_movies_df, fetch_external_for_kalshi=True
    )

    # Drop helper column `preceded_by` or keep clean schema
    ordered_cols = [
        "movie_id",
        "title",
        "wiki_article",
        "release_date",
        "director",
        "writer",
        "studio",
        "primary_genre",
        "genres",
        "is_sequel",
        "is_franchise",
        "mpaa_rating",
        "runtime_min",
        "budget_usd",
        "is_festival_premiere",
        "prev_installment_rt_score",
        "has_prev_installment",
        "release_month",
        "release_window",
        "final_rt_score",
        "total_reviews",
        "source",
    ]
    all_movies_df = all_movies_df[ordered_cols].sort_values("release_date").reset_index(drop=True)

    # Ensure clean dtypes
    all_movies_df["writer"] = all_movies_df["writer"].fillna("Unknown").astype(str)
    all_movies_df["budget_usd"] = pd.to_numeric(all_movies_df["budget_usd"], errors="coerce").fillna(0.0)
    all_movies_df["is_festival_premiere"] = all_movies_df["is_festival_premiere"].fillna(0).astype(int)
    all_movies_df["has_prev_installment"] = all_movies_df["has_prev_installment"].fillna(0).astype(int)
    all_movies_df["prev_installment_rt_score"] = pd.to_numeric(
        all_movies_df["prev_installment_rt_score"], errors="coerce"
    )

    n_prev_all = int((all_movies_df["has_prev_installment"] == 1).sum())
    n_prev_kalshi = int(
        (
            all_movies_df["movie_id"].str.startswith("kalshi:")
            & (all_movies_df["has_prev_installment"] == 1)
        ).sum()
    )
    print(
        f"      Strictly PIT prior-installment RT scores: {n_prev_all} total "
        f"({n_prev_kalshi}/{len(kalshi_movies_df)} Kalshi movies)"
    )

    pageviews_df = (
        pd.concat(pv_frames, ignore_index=True)
        if pv_frames
        else pd.DataFrame(columns=["movie_id", "article", "view_date", "views"])
    )

    print(
        f"[5/6] Building critic review arrival streams for {len(all_movies_df):,} movies..."
    )
    close_ts_map = dict(zip(k_movies_raw["movie_id"], k_movies_raw["close_ts"]))
    review_frames: list[pd.DataFrame] = []
    for _, row in all_movies_df.iterrows():
        mid = row["movie_id"]
        if mid in close_ts_map:
            cts = int(close_ts_map[mid])
        else:
            cts = int(
                datetime.fromisoformat(str(row["release_date"]) + "T16:00:00+00:00").timestamp()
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

    print("[6/6] Writing Parquet tables and verifying PIT DuckDB invariants...")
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

    manifest = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "table_counts": counts,
        "pit_checks": checks,
        "kalshi_movies": int(len(kalshi_movies_df)),
        "historical_movies": int(len(hist_all_df)),
        "wiki_rt_2016_2024_matched": int(len(wiki_rt_rows)),
        "polymarket_resolved_events": int(p_events["event_id"].nunique()),
        "wikimedia_enriched_movies": int(n_pv_movies),
        "wikipedia_metadata_movies": int(n_wiki_meta),
        "kalshi_total_enriched_movies": int(n_rt_or_wiki),
        "kalshi_budget_populated": int(n_kalshi_budget),
        "kalshi_festival_premieres": int(n_kalshi_fest),
        "prev_installment_total": int(n_prev_all),
        "prev_installment_kalshi": int(n_prev_kalshi),
    }
    (store_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"      Done in {time.time() - t0:.1f}s! Manifest saved to {store_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
