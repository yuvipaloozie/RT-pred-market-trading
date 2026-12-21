"""Phase 2b (Base-Rate v2): Frozen T-14d Wikipedia Production & Prestige Collector.

For every target movie released on `release_date`:
  - HARD PIT INVARIANT: `cutoff_t14 = release_date - 14 days` (`<cutoff_t14>T23:59:59Z`).
  - Queries MediaWiki API (`rvdir=older`, `rvstart=<cutoff_t14>T23:59:59Z`, `rvlimit=1`)
    so ZERO revisions or reception/critic text published after `release_date - 14d` are ever read.
  - Asserts `rev_timestamp <= cutoff_t14 + 'T23:59:59Z'` on every fetched revision and
    runs a post-save DuckDB PIT audit on the output Parquet file.
  - Saves output via DuckDB to `data/phase2b/wiki_t14_production.parquet`.
"""

from __future__ import annotations

import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import duckdb
import numpy as np
import pandas as pd
import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "RTPredMarketResearch/1.0 (research@rtquant.org)"

OUT_PATH = ROOT / "data" / "phase2b" / "wiki_t14_production.parquet"

_THREAD_LOCAL = threading.local()


class _AdaptiveRateLimiter:
    """Thread-safe polite rate limiter (~8 rps) with global 429 cooldown."""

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
            resp = sess.get(WIKI_API, params=params, timeout=25)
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


# ---------------------------------------------------------------------------
# Wikitext section & infobox parsing
# ---------------------------------------------------------------------------

_TOP_HEADING_RE = re.compile(r"^==\s*([^=\n]+?)\s*==\s*$", flags=re.MULTILINE)


def _split_sections(wikitext: str) -> tuple[str, dict[str, str]]:
    """Split wikitext into (lead_raw, {lowercase_heading: section_raw})."""
    if not wikitext:
        return "", {}
    matches = list(_TOP_HEADING_RE.finditer(wikitext))
    if not matches:
        return wikitext, {}
    lead = wikitext[: matches[0].start()]
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        name = m.group(1).strip().lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(wikitext)
        body = wikitext[start:end]
        if name in sections:
            sections[name] = sections[name] + "\n" + body
        else:
            sections[name] = body
    return lead, sections


def _clean_prose(text: str) -> str:
    """Strip HTML comments, <ref> tags, raw URLs, and wiki link targets for clean NLP."""
    if not text:
        return ""
    s = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<ref[^/]*/>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"https?://\S+", " ", s)
    # Keep display text of wiki links: [[Target|Display]] -> Display, [[Target]] -> Target
    s = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    return s


def _extract_infobox_field_raw(wikitext: str, field_name: str) -> str:
    """Extract raw value of an Infobox `| <field_name> =` block."""
    if not wikitext:
        return ""
    m = re.search(
        rf"^\s*\|\s*{re.escape(field_name)}\s*=\s*(.*?)(?=\n\s*\|\s*[a-zA-Z0-9_ ]+\s*=|\n\s*\}}\}}|\Z)",
        wikitext,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    return m.group(1) if m else ""


def _extract_infobox_first_person(wikitext: str, field_name: str) -> str:
    """Extract the first clean person name from an Infobox `| <field_name> =` block."""
    block = _extract_infobox_field_raw(wikitext, field_name)
    if not block:
        return "Unknown"

    block = re.sub(r"<!--.*?-->", " ", block, flags=re.DOTALL)
    block = re.sub(r"<ref[^>]*>.*?</ref>", " ", block, flags=re.IGNORECASE | re.DOTALL)
    block = re.sub(r"<ref[^/]*/>", " ", block, flags=re.IGNORECASE)

    block = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", block)
    block = re.sub(r"\[\[([^\]]+)\]\]", r"\1", block)

    block = re.sub(
        r"\{\{\s*(?:plainlist|plain\s+list|ubl|unbulleted\s+list|flatlist|hlist|collapsible\s+list|ublist)\s*\|?",
        "\n",
        block,
        flags=re.IGNORECASE,
    )
    block = re.sub(r"\{\{[^{}|]+\|([^{}]+)\}\}", r"\1", block)
    block = re.sub(r"\{\{[^{}]*\}\}", " ", block)
    block = block.replace("}}", "\n").replace("{{", "\n")

    block = re.sub(r"<br\s*/?>", "\n", block, flags=re.IGNORECASE)
    block = re.sub(r"</?small>|</?span[^>]*>|</?div[^>]*>|'''|''", "", block, flags=re.IGNORECASE)

    candidates = re.split(r"[\n*•|]", block)
    skip_tokens = {
        "plainlist", "plain list", "ubl", "unbulleted list", "flatlist", "hlist",
        "collapsible list", "see below", "various", "none", "tba", "tbd", "title",
        "class", "style", "list_style", "bullets", "unknown",
    }

    for raw in candidates:
        s = raw.strip()
        s = re.sub(r"^[\s\-–—:,;.()'\"]+|[\s\-–—:,;.()'\"]+$", "", s)
        if "," in s and len(s) > 3:
            s = s.split(",", 1)[0].strip()
        if "=" in s:
            continue
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
        if not s or len(s) < 2 or len(s) > 60:
            continue
        if s.lower() in skip_tokens:
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        return s

    return "Unknown"


# ---------------------------------------------------------------------------
# Feature regexes
# ---------------------------------------------------------------------------

# Delay / reschedule mentions (explicitly excluding "moved up" / "advanced from")
DELAY_RE = re.compile(
    r"\b(?:"
    r"originally\s+(?:scheduled|set|slated|planned|dated|intended)"
    r"|delayed(?:\s+(?:from|to|until|by|due|indefinitely))?"
    r"|pushed\s+back"
    r"|postponed"
    r"|rescheduled"
    r"|moved\s+from\s+[^.;\n]{1,60}?\s+to\b"
    r"|shelved"
    r")\b",
    flags=re.IGNORECASE,
)

MOVED_UP_RE = re.compile(
    r"\b(?:moved\s+up|advanced\s+from|pushed\s+up|brought\s+forward)\b",
    flags=re.IGNORECASE,
)

RESHOOTS_RE = re.compile(
    r"\b(?:reshoots?|re-shoots?|additional\s+photography|pick-?ups)\b",
    flags=re.IGNORECASE,
)

CHURN_RE = re.compile(
    r"\b(?:creative\s+differences|replaced|exited|departed|stepped\s+down|dropped\s+out|rewrites?|development\s+hell)\b",
    flags=re.IGNORECASE,
)

STRIKE_RE = re.compile(
    r"\b(?:WGA|SAG-AFTRA|writers['’]?\s+strike|actors['’]?\s+strike|COVID-19\s+pandemic)\b",
    flags=re.IGNORECASE,
)

# Source-Material Prestige regexes
LITERARY_PROSE_RE = re.compile(
    r"\b(?:"
    r"novel|novella|memoir|short\s+story|Pulitzer|Booker\s+Prize|bestsell(?:er|ing)"
    r"|non-?fiction\s+book"
    r"|(?:based\s+on|adapted\s+from)\s+(?:the\s+)?(?:\d{4}\s+)?(?:children['’]s\s+|picture\s+)?(?<!comic\s)book"
    r")\b",
    flags=re.IGNORECASE,
)
LITERARY_BASED_ON_RE = re.compile(
    r"\b(?:novel|novella|memoir|short\s+story|Pulitzer|Booker|bestsell(?:er|ing)|(?<!comic\s)book)\b",
    flags=re.IGNORECASE,
)

STAGE_PROSE_RE = re.compile(
    r"\b(?:"
    r"stage\s+play|stage\s+musical|Broadway|opera|Tony\s+Award"
    r"|(?:based\s+on|adapted\s+from)\s+(?:the\s+)?(?:\d{4}\s+)?(?:[A-Za-z0-9'\-]+\s+){0,3}(?:play|musical)"
    r"|musical\s+of\s+the\s+same\s+name"
    r")\b",
    flags=re.IGNORECASE,
)
STAGE_BASED_ON_RE = re.compile(
    r"\b(?:play|musical|Broadway|stage|opera)\b",
    flags=re.IGNORECASE,
)

BIOPIC_RE = re.compile(
    r"\b(?:biographical|biopic|true\s+story|based\s+on\s+the\s+life|non-?fiction|real-?life\s+story)\b",
    flags=re.IGNORECASE,
)

COMIC_GAME_IP_RE = re.compile(
    r"\b(?:comic\s+book|comics?|Marvel\s+Comics|DC\s+Comics|video\s+game|toy\s+line|board\s+game|theme\s+park|anime|manga|graphic\s+novel)\b",
    flags=re.IGNORECASE,
)

PRESTIGE_PEDIGREE_CI_RE = re.compile(
    r"\b(?:"
    r"Academy\s+Award|Oscar-?winning|Cannes|Sundance"
    r"|Venice\s+(?:International\s+)?Film\s+Festival"
    r"|Toronto\s+International\s+Film\s+Festival|TIFF"
    r"|A24|Searchlight\s+Pictures|Fox\s+Searchlight|Focus\s+Features"
    r")\b",
    flags=re.IGNORECASE,
)

# Case-sensitive check for distributor "Neon" (avoids matching "neon lights")
PRESTIGE_NEON_RE = re.compile(
    r"\b(?:NEON|Neon\s*\(company\)|(?:distributed|acquired|released|produced)\s+by\s+Neon)\b"
)


def _extract_features_from_wikitext(wikitext: str) -> dict[str, Any]:
    """Extract all T-14d production, delay, trouble, prestige, and craft features."""
    lead_raw, sections = _split_sections(wikitext)

    # Exact `== Production ==` section character length
    prod_exact_raw = sections.get("production", "")
    t14_prod_section_bytes = len(prod_exact_raw)

    # Combine Production-related sections (strictly excluding Reception / Box office / etc.)
    prod_parts = []
    release_parts = []
    for sec_name, body in sections.items():
        if any(k in sec_name for k in ("production", "development", "filming", "casting", "writing")):
            prod_parts.append(body)
        if any(k in sec_name for k in ("release", "distribution", "marketing")):
            release_parts.append(body)

    prod_clean = _clean_prose("\n".join(prod_parts))
    release_clean = _clean_prose("\n".join(release_parts))
    lead_clean = _clean_prose(lead_raw)

    # Infobox fields
    based_on_raw = _extract_infobox_field_raw(wikitext, "based_on")
    based_on_clean = _clean_prose(based_on_raw)
    studio_raw = _extract_infobox_field_raw(wikitext, "studio")
    distributor_raw = _extract_infobox_field_raw(wikitext, "distributor")
    infobox_prestige_text = f"{studio_raw}\n{distributor_raw}"

    # 1. Release-date delay / reschedule features (Lead + Release + Production)
    delay_scope = f"{lead_clean}\n{release_clean}\n{prod_clean}"
    delay_matches = DELAY_RE.findall(delay_scope)
    t14_delay_count = int(len(delay_matches))
    t14_was_delayed = int(t14_delay_count >= 1)
    t14_moved_up = int(bool(MOVED_UP_RE.search(delay_scope)))

    # 2. Structured Production-Trouble features (strictly Production + Release)
    trouble_scope = f"{prod_clean}\n{release_clean}"
    t14_has_reshoots = int(bool(RESHOOTS_RE.search(trouble_scope)))
    t14_has_churn = int(bool(CHURN_RE.search(trouble_scope)))
    t14_has_strike_impact = int(bool(STRIKE_RE.search(trouble_scope)))
    t14_prod_trouble_score = float(
        2.0 * t14_has_churn + 1.5 * t14_has_reshoots + 1.0 * min(t14_delay_count, 3)
    )

    # 3. Source-Material Prestige features (Infobox based_on + Lead + Production)
    source_prose = f"{lead_clean}\n{prod_clean}"
    t14_is_literary_adapt = int(
        bool(LITERARY_BASED_ON_RE.search(based_on_clean))
        or bool(LITERARY_PROSE_RE.search(source_prose))
    )
    t14_is_stage_adapt = int(
        bool(STAGE_BASED_ON_RE.search(based_on_clean))
        or bool(STAGE_PROSE_RE.search(source_prose))
    )
    t14_is_biopic_true = int(
        bool(BIOPIC_RE.search(based_on_clean)) or bool(BIOPIC_RE.search(source_prose))
    )
    t14_is_comic_game_ip = int(
        bool(COMIC_GAME_IP_RE.search(based_on_clean))
        or bool(COMIC_GAME_IP_RE.search(source_prose))
    )
    prestige_scope = f"{infobox_prestige_text}\n{lead_clean}\n{prod_clean}\n{release_clean}"
    t14_has_prestige_pedigree = int(
        bool(PRESTIGE_PEDIGREE_CI_RE.search(prestige_scope))
        or bool(PRESTIGE_NEON_RE.search(prestige_scope))
        or bool(re.search(r"\bNeon\b", infobox_prestige_text))
    )
    t14_source_prestige_score = float(
        1.5 * t14_is_literary_adapt
        + 1.5 * t14_is_stage_adapt
        + 1.0 * t14_is_biopic_true
        + 1.0 * t14_has_prestige_pedigree
        - 1.0 * t14_is_comic_game_ip
    )

    # 4. Infobox Craft Fallback
    t14_cinematographer = _extract_infobox_first_person(wikitext, "cinematography")
    t14_editor = _extract_infobox_first_person(wikitext, "editing")
    t14_composer = _extract_infobox_first_person(wikitext, "music")

    return {
        "t14_prod_section_bytes": float(t14_prod_section_bytes),
        "t14_delay_count": float(t14_delay_count),
        "t14_was_delayed": float(t14_was_delayed),
        "t14_moved_up": float(t14_moved_up),
        "t14_has_reshoots": float(t14_has_reshoots),
        "t14_has_churn": float(t14_has_churn),
        "t14_has_strike_impact": float(t14_has_strike_impact),
        "t14_prod_trouble_score": float(t14_prod_trouble_score),
        "t14_is_literary_adapt": float(t14_is_literary_adapt),
        "t14_is_stage_adapt": float(t14_is_stage_adapt),
        "t14_is_biopic_true": float(t14_is_biopic_true),
        "t14_is_comic_game_ip": float(t14_is_comic_game_ip),
        "t14_has_prestige_pedigree": float(t14_has_prestige_pedigree),
        "t14_source_prestige_score": float(t14_source_prestige_score),
        "t14_cinematographer": t14_cinematographer,
        "t14_editor": t14_editor,
        "t14_composer": t14_composer,
    }


def fetch_movie_t14(movie_id: str, wiki_article: str, release_date: str) -> dict[str, Any]:
    """Fetch frozen T-14d Wikipedia revision and extract all production/prestige features."""
    rel_dt = datetime.strptime(release_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    cutoff_dt = rel_dt - timedelta(days=14)
    cutoff_date_str = cutoff_dt.strftime("%Y-%m-%d")
    cutoff_iso = f"{cutoff_date_str}T23:59:59Z"
    cutoff_end_dt = cutoff_dt.replace(hour=23, minute=59, second=59)

    out: dict[str, Any] = {
        "movie_id": movie_id,
        "wiki_article": wiki_article,
        "release_date": release_date[:10],
        "cutoff_t14": cutoff_date_str,
        "t14_rev_ts": None,
        "t14_wiki_bytes": np.nan,
        "t14_prod_section_bytes": np.nan,
        "t14_delay_count": np.nan,
        "t14_was_delayed": np.nan,
        "t14_moved_up": np.nan,
        "t14_has_reshoots": np.nan,
        "t14_has_churn": np.nan,
        "t14_has_strike_impact": np.nan,
        "t14_prod_trouble_score": np.nan,
        "t14_is_literary_adapt": np.nan,
        "t14_is_stage_adapt": np.nan,
        "t14_is_biopic_true": np.nan,
        "t14_is_comic_game_ip": np.nan,
        "t14_has_prestige_pedigree": np.nan,
        "t14_source_prestige_score": np.nan,
        "t14_cinematographer": "Unknown",
        "t14_editor": "Unknown",
        "t14_composer": "Unknown",
        "status": "error",
    }

    if not wiki_article or str(wiki_article).strip().lower() in ("", "nan", "none"):
        out["status"] = "no_article"
        return out

    params = {
        "action": "query",
        "prop": "revisions",
        "titles": wiki_article,
        "rvprop": "timestamp|size|content",
        "rvslots": "main",
        "rvlimit": "1",
        "rvdir": "older",
        "rvstart": cutoff_iso,
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }

    data = _wiki_get(params)
    if not data or "query" not in data:
        return out

    pages = data["query"].get("pages", [])
    if not pages:
        out["status"] = "missing"
        return out

    page = pages[0]
    if page.get("missing"):
        out["status"] = "missing"
        return out

    revs = page.get("revisions", [])
    if not revs:
        out["status"] = "no_rev_before_cutoff"
        return out

    rev = revs[0]
    rev_ts = rev.get("timestamp")
    if not rev_ts:
        out["status"] = "no_rev_before_cutoff"
        return out

    # HARD PIT INVARIANT ASSERTION
    rev_dt = datetime.strptime(rev_ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert rev_dt <= cutoff_end_dt, (
        f"PIT VIOLATION for {movie_id} ({wiki_article}): "
        f"rev_ts={rev_ts} > cutoff_iso={cutoff_iso}"
    )

    wikitext = ""
    slots = rev.get("slots", {})
    if isinstance(slots, dict) and "main" in slots:
        wikitext = slots["main"].get("content", "") or ""
    elif "content" in rev:
        wikitext = rev.get("content", "") or ""

    out["t14_rev_ts"] = rev_ts
    out["t14_wiki_bytes"] = float(rev.get("size", len(wikitext.encode("utf-8"))))
    out.update(_extract_features_from_wikitext(wikitext))
    out["status"] = "ok"
    return out


def build_target_universe() -> pd.DataFrame:
    """Build deduplicated target universe: OOS (83) U wiki_revisions_pit (563) U modern >= 2021-01-01."""
    con = duckdb.connect()
    q = f"""
    WITH oos AS (
        SELECT o.movie_id,
               COALESCE(m.wiki_article, w.wiki_article) AS wiki_article,
               COALESCE(m.release_date, o.release_date) AS release_date,
               'oos' AS grp
        FROM '{(ROOT / "data/pit_store/oos_movies.parquet").as_posix()}' o
        LEFT JOIN '{(ROOT / "data/pit_store/movies.parquet").as_posix()}' m ON o.movie_id = m.movie_id
        LEFT JOIN '{(ROOT / "data/pit_store/wiki_revisions_pit.parquet").as_posix()}' w ON o.movie_id = w.movie_id
    ),
    wr AS (
        SELECT w.movie_id,
               COALESCE(w.wiki_article, m.wiki_article) AS wiki_article,
               m.release_date,
               'wiki_pit' AS grp
        FROM '{(ROOT / "data/pit_store/wiki_revisions_pit.parquet").as_posix()}' w
        LEFT JOIN '{(ROOT / "data/pit_store/movies.parquet").as_posix()}' m ON w.movie_id = m.movie_id
    ),
    mod AS (
        SELECT m.movie_id,
               m.wiki_article,
               m.release_date,
               'modern_2021' AS grp
        FROM '{(ROOT / "data/pit_store/movies.parquet").as_posix()}' m
        WHERE m.release_date >= '2021-01-01'
    ),
    unioned AS (
        SELECT * FROM oos
        UNION ALL
        SELECT * FROM wr
        UNION ALL
        SELECT * FROM mod
    )
    SELECT movie_id,
           ANY_VALUE(wiki_article) AS wiki_article,
           ANY_VALUE(release_date) AS release_date,
           BOOL_OR(grp = 'oos') AS is_oos,
           BOOL_OR(grp = 'wiki_pit') AS in_wiki_pit,
           BOOL_OR(grp = 'modern_2021') AS is_modern_2021
    FROM unioned
    GROUP BY movie_id
    ORDER BY is_oos DESC, release_date DESC, movie_id
    """
    return con.execute(q).df()


def main() -> None:
    t0 = time.time()
    universe = build_target_universe()
    total = len(universe)
    n_oos = int(universe["is_oos"].sum())
    print(f"Target universe: {total} movies ({n_oos} Kalshi OOS, "
          f"{int(universe['in_wiki_pit'].sum())} wiki_revisions_pit, "
          f"{int(universe['is_modern_2021'].sum())} modern >= 2021-01-01)", flush=True)

    rows: list[dict[str, Any]] = []
    done = 0
    ok_cnt = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = {
            ex.submit(
                fetch_movie_t14,
                str(r.movie_id),
                str(r.wiki_article),
                str(r.release_date),
            ): str(r.movie_id)
            for r in universe.itertuples(index=False)
        }
        for fut in as_completed(futures):
            res = fut.result()
            rows.append(res)
            done += 1
            if res["status"] == "ok":
                ok_cnt += 1
            if done % 100 == 0 or done == total:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.01)
                print(
                    f"  Progress: {done}/{total} ({ok_cnt} ok) | {elapsed:.1f}s | {rate:.2f} req/s",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    # Attach group flags for easy auditing (keep clean column order)
    df = df.merge(
        universe[["movie_id", "is_oos"]],
        on="movie_id",
        how="left",
    )

    # Hard in-memory PIT assertion before writing
    valid_mask = df["t14_rev_ts"].notna()
    cutoff_iso_series = df.loc[valid_mask, "cutoff_t14"] + "T23:59:59Z"
    violations = df.loc[valid_mask][df.loc[valid_mask, "t14_rev_ts"] > cutoff_iso_series]
    assert len(violations) == 0, f"PIT VIOLATION DETECTED: {len(violations)} rows exceeded T-14d cutoff!"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("t14_df", df)
    con.execute(f"COPY t14_df TO '{OUT_PATH.as_posix()}' (FORMAT PARQUET)")

    # Post-save DuckDB PIT Verification Audit
    audit_violations = con.execute(
        f"""
        SELECT COUNT(*)
        FROM '{OUT_PATH.as_posix()}'
        WHERE t14_rev_ts IS NOT NULL
          AND t14_rev_ts > (cutoff_t14 || 'T23:59:59Z')
        """
    ).fetchone()[0]
    assert audit_violations == 0, f"POST-SAVE DUCKDB PIT AUDIT FAILED: {audit_violations} violations!"

    print(f"\nSaved {len(df)} rows to {OUT_PATH} in {time.time() - t0:.1f}s")
    print(f"PIT AUDIT PASSED: {audit_violations} violations across {int(valid_mask.sum())} frozen revisions.")

    # Summary statistics
    for label, sub in [("ALL CORPUS", df), ("KALSHI OOS (83)", df[df["is_oos"]])]:
        ok_sub = sub[sub["status"] == "ok"]
        print(f"\n=== {label} ===")
        print(f"Status counts: {sub['status'].value_counts().to_dict()}")
        print(f"Coverage (ok): {len(ok_sub)}/{len(sub)} ({100.0 * len(ok_sub) / max(len(sub), 1):.1f}%)")
        if len(ok_sub) > 0:
            print(f"  t14_wiki_bytes median:         {ok_sub['t14_wiki_bytes'].median():.0f}")
            print(f"  t14_prod_section_bytes median: {ok_sub['t14_prod_section_bytes'].median():.0f} "
                  f"(>0 in {100.0 * (ok_sub['t14_prod_section_bytes'] > 0).mean():.1f}%)")
            print(f"  t14_was_delayed:               {100.0 * ok_sub['t14_was_delayed'].mean():.1f}% "
                  f"(mean delay_count={ok_sub['t14_delay_count'].mean():.2f})")
            print(f"  t14_moved_up:                  {100.0 * ok_sub['t14_moved_up'].mean():.1f}%")
            print(f"  t14_has_reshoots:              {100.0 * ok_sub['t14_has_reshoots'].mean():.1f}%")
            print(f"  t14_has_churn:                 {100.0 * ok_sub['t14_has_churn'].mean():.1f}%")
            print(f"  t14_has_strike_impact:         {100.0 * ok_sub['t14_has_strike_impact'].mean():.1f}%")
            print(f"  t14_prod_trouble_score mean:   {ok_sub['t14_prod_trouble_score'].mean():.2f}")
            print(f"  t14_is_literary_adapt:         {100.0 * ok_sub['t14_is_literary_adapt'].mean():.1f}%")
            print(f"  t14_is_stage_adapt:            {100.0 * ok_sub['t14_is_stage_adapt'].mean():.1f}%")
            print(f"  t14_is_biopic_true:            {100.0 * ok_sub['t14_is_biopic_true'].mean():.1f}%")
            print(f"  t14_is_comic_game_ip:          {100.0 * ok_sub['t14_is_comic_game_ip'].mean():.1f}%")
            print(f"  t14_has_prestige_pedigree:     {100.0 * ok_sub['t14_has_prestige_pedigree'].mean():.1f}%")
            print(f"  t14_source_prestige_score mean:{ok_sub['t14_source_prestige_score'].mean():.2f}")
            for col in ("t14_cinematographer", "t14_editor", "t14_composer"):
                cov = (ok_sub[col] != "Unknown").mean() * 100.0
                print(f"  {col:28s}: {cov:.1f}% non-Unknown")


if __name__ == "__main__":
    main()
