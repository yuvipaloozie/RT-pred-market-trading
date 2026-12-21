"""
Sprint 2 PIT Crowd & Trailer NLP Collector (Phase 2b — Base-Rate v2).

Collects two strictly Point-In-Time (PIT) zero-key datasets on the 336-movie
modern + Kalshi OOS cohort (`data/pit_store/youtube_trailers.parquet`, which
includes all 83 Kalshi OOS movies from `data/pit_store/oos_movies.parquet`):

  PART A: Official `r/movies` Pre-Release Trailer Discussion Threads & Comments
    - Source: Arctic Shift public Reddit archive REST API
      (`https://arctic-shift.photon-reddit.com/api/posts/search` and
      `/api/comments/search`), since direct `www.reddit.com/*.json` returns
      HTTP 403 network-security blocks from this environment.
    - HARD PIT INVARIANT: EVERY post and EVERY comment MUST satisfy
      `created_utc < (release_date - 7 days) 00:00:00 UTC` (asserted in code).
    - Output: `data/phase2b/reddit_trailers_pit.parquet`

  PART B: Official YouTube Trailer Captions / Transcripts
    - Source: Zero-key YouTube Innertube ANDROID player API
      (`https://www.youtube.com/youtubei/v1/player`) with watch-page fallback.
    - HARD PIT INVARIANT: EVERY video MUST satisfy
      `publish_date <= release_date - 7 days` (asserted in code).
    - Output: `data/phase2b/youtube_transcripts_pit.parquet`

Uses DuckDB for Parquet I/O (pyarrow is not installed).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import threading
from typing import Any

# Ensure local libraries are importable
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / ".pylibs", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import duckdb
import requests

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PIT_STORE = ROOT / "data" / "pit_store"
OUT_DIR = ROOT / "data" / "phase2b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YT_TRAILERS_PATH = PIT_STORE / "youtube_trailers.parquet"
OOS_MOVIES_PATH = PIT_STORE / "oos_movies.parquet"

REDDIT_OUT_PATH = OUT_DIR / "reddit_trailers_pit.parquet"
YT_TRANSCRIPTS_OUT_PATH = OUT_DIR / "youtube_transcripts_pit.parquet"

SCRATCH_DIR = Path(
    r"C:\Users\tripayuv\.gemini\antigravity\brain\2d7cb487-0c48-4d21-8797-405c0dbc9239\scratch"
)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
REDDIT_CACHE_PATH = SCRATCH_DIR / "reddit_sprint2_cache.jsonl"
YT_CACHE_PATH = SCRATCH_DIR / "yt_transcripts_sprint2_cache.jsonl"

# ---------------------------------------------------------------------------
# NLP Lexicons (compiled with word boundaries to avoid substring false hits)
# ---------------------------------------------------------------------------
def _compile_patterns(phrases: list[str]) -> list[re.Pattern[str]]:
    pats = []
    for p in phrases:
        if p.endswith("!"):
            pats.append(re.compile(r"\b" + re.escape(p), re.IGNORECASE))
        else:
            pats.append(re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE))
    return pats


REDDIT_POS_PATTERNS = _compile_patterns([
    "masterpiece", "excited", "hype", "hyped", "looks great", "looks amazing",
    "looks good", "loved", "brilliant", "stunning", "incredible", "day one",
    "can't wait", "cannot wait", "seated", "looks awesome", "so good",
])
REDDIT_NEG_PATTERNS = _compile_patterns([
    "looks terrible", "awful", "garbage", "trash", "pass", "skip", "cringe",
    "boring", "generic", "horrible", "looks bad", "yikes", "looks awful",
    "dumpster fire", "looks cheap", "flop", "no thanks",
])
REDDIT_CGI_PATTERNS = _compile_patterns([
    "cgi", "green screen", "greenscreen", "looks fake", "bad vfx", "vfx",
    "ps2", "ps3", "ai", "uncanny", "ugly", "plastic",
])
REDDIT_WRITING_PATTERNS = _compile_patterns([
    "bad dialogue", "cliche", "cliché", "predictable", "generic", "trope",
    "tropes", "writing", "script", "plot hole", "plot holes", "forced",
    "cringe", "spoilers in trailer", "whole movie in trailer", "whole movie",
    "gave away", "dialogue",
])
REDDIT_DIRECTOR_PATTERNS = _compile_patterns([
    "director", "cinematography", "score", "soundtrack", "a24", "cast",
    "acting", "oscar", "oscars",
])

YT_CLICHE_PATTERNS = _compile_patterns([
    "in a world", "this summer", "this fall", "coming soon", "one man",
    "everything changes", "nothing will ever be the same", "the truth",
    "they took everything", "are you ready", "let's go", "we have to",
    "run!", "save the world", "no choice",
])

# ---------------------------------------------------------------------------
# Helpers: Date / PIT bounds & Title Normalization
# ---------------------------------------------------------------------------
def release_to_pit_bounds(release_date_str: str) -> tuple[date, date, int, int, int]:
    """Return (release_date, cutoff_t7_date, release_utc, cutoff_t7_utc, cutoff_450_utc)."""
    rel_d = date.fromisoformat(release_date_str[:10])
    t7_d = rel_d - timedelta(days=7)
    d450 = rel_d - timedelta(days=450)
    rel_utc = int(datetime(rel_d.year, rel_d.month, rel_d.day, tzinfo=timezone.utc).timestamp())
    t7_utc = int(datetime(t7_d.year, t7_d.month, t7_d.day, tzinfo=timezone.utc).timestamp())
    d450_utc = int(datetime(d450.year, d450.month, d450.day, tzinfo=timezone.utc).timestamp())
    return rel_d, t7_d, rel_utc, t7_utc, d450_utc


_STOPWORDS = {"the", "a", "an", "of", "and", "in", "on", "to", "for", "at", "by", "part"}


def normalize_title(s: str) -> str:
    s = html.unescape(s or "").lower()
    s = s.replace("&", " and ")
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def title_matches(movie_title: str, post_title: str) -> bool:
    """Normalized title match between movie_title and Reddit post_title."""
    mt = normalize_title(movie_title)
    pt = normalize_title(post_title)
    if not mt or not pt:
        return False
    if mt in pt:
        return True
    # Also check core title before colon (e.g., "Furiosa: A Mad Max Saga" -> "furiosa")
    if ":" in movie_title:
        head = normalize_title(movie_title.split(":", 1)[0])
        if len(head) >= 5 and head in pt:
            return True
    # Token overlap check for multi-word titles
    m_tokens = [t for t in mt.split() if t not in _STOPWORDS]
    if not m_tokens:
        m_tokens = mt.split()
    p_tokens = set(pt.split())
    hits = sum(1 for t in m_tokens if t in p_tokens)
    if len(m_tokens) == 1:
        return hits == 1
    if len(m_tokens) == 2:
        return hits == 2
    return (hits / len(m_tokens)) >= 0.75


def has_trailer_keyword(post_title: str) -> bool:
    pt = (post_title or "").lower()
    return ("trailer" in pt) or ("teaser" in pt)


def load_universe() -> list[dict[str, Any]]:
    """Load the 336-movie Sprint 2 universe (OOS first, then non-OOS)."""
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT
            yt.movie_id,
            yt.title,
            yt.release_date,
            yt.video_id,
            yt.publish_date,
            yt.trailer_lead_days,
            yt.duration_sec,
            yt.is_pre_release_pit,
            CASE WHEN o.movie_id IS NOT NULL THEN 1 ELSE 0 END AS is_oos
        FROM '{YT_TRAILERS_PATH.as_posix()}' yt
        LEFT JOIN '{OOS_MOVIES_PATH.as_posix()}' o
            ON yt.movie_id = o.movie_id
        ORDER BY is_oos DESC, yt.release_date DESC, yt.movie_id ASC
        """
    ).fetchall()
    cols = [
        "movie_id", "title", "release_date", "video_id", "publish_date",
        "trailer_lead_days", "duration_sec", "is_pre_release_pit", "is_oos",
    ]
    return [dict(zip(cols, r)) for r in rows]


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                mid = rec.get("movie_id")
                if not mid:
                    continue
                # Never overwrite a matched record with an unmatched one
                prev = cache.get(mid)
                if prev is None or rec.get("reddit_post_id") or not prev.get("reddit_post_id"):
                    cache[mid] = rec
            except Exception:
                continue
    return cache


def append_cache(path: Path, rec: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# PART B: YouTube Trailer Captions / Transcripts (PIT <= T-7)
# ---------------------------------------------------------------------------
INNERTUBE_URL = "https://www.youtube.com/youtubei/v1/player?prettyPrint=false"
INNERTUBE_HEADERS = {
    "User-Agent": "com.google.android.youtube/20.10.38 (Linux; U; Android 14) gzip",
    "Content-Type": "application/json",
}
WEB_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _select_english_track(tracks: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    """Prefer manual English captions, then auto-generated English (ASR)."""
    manual = [
        t for t in tracks
        if str(t.get("languageCode", "")).lower().startswith("en")
        and t.get("kind") != "asr"
    ]
    if manual:
        return manual[0], "manual"
    asr = [
        t for t in tracks
        if str(t.get("languageCode", "")).lower().startswith("en")
    ]
    if asr:
        return asr[0], "asr"
    return None, "none"


def _parse_timedtext_xml(xml_text: str) -> str:
    """Parse YouTube timedtext XML (format=3 <p>/<s> or legacy <text>)."""
    if not xml_text or "<" not in xml_text:
        return ""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        # Fallback regex extraction
        parts = re.findall(r"<(?:p|text)[^>]*>(.*?)</(?:p|text)>", xml_text, flags=re.DOTALL)
        raw = " ".join(re.sub(r"<[^>]+>", " ", p) for p in parts)
        return html.unescape(raw)

    segments: list[str] = []
    for elem in root.iter():
        if elem.tag in ("p", "text"):
            txt = "".join(elem.itertext())
            if txt and txt.strip():
                segments.append(txt.strip())
    return html.unescape(" ".join(segments))


def _clean_transcript(raw_text: str) -> str:
    # Remove bracketed sound effects like [Music], [Applause], [Laughter]
    txt = re.sub(r"\[[^\]]*\]", " ", raw_text)
    txt = txt.replace("♪", " ").replace("\n", " ").replace("\r", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def fetch_youtube_captions(session: requests.Session, video_id: str) -> tuple[str | None, str, str]:
    """Return (cleaned_text_or_None, track_kind, status_msg)."""
    tracks: list[dict[str, Any]] = []
    # Method 1: Innertube ANDROID client
    payload = {
        "context": {
            "client": {
                "clientName": "ANDROID",
                "clientVersion": "20.10.38",
                "hl": "en",
                "gl": "US",
            }
        },
        "videoId": video_id,
    }
    try:
        r = session.post(INNERTUBE_URL, json=payload, headers=INNERTUBE_HEADERS, timeout=15)
        if r.status_code == 200:
            pr = r.json()
            tracks = (
                pr.get("captions", {})
                .get("playerCaptionsTracklistRenderer", {})
                .get("captionTracks", [])
            ) or []
    except Exception:
        tracks = []

    # Method 2: Watch page fallback
    if not tracks:
        try:
            r = session.get(
                f"https://www.youtube.com/watch?v={video_id}",
                headers=WEB_HEADERS,
                timeout=15,
            )
            if r.status_code == 200:
                m = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.+?\});", r.text)
                if m:
                    pr = json.loads(m.group(1))
                    tracks = (
                        pr.get("captions", {})
                        .get("playerCaptionsTracklistRenderer", {})
                        .get("captionTracks", [])
                    ) or []
        except Exception:
            pass

    if not tracks:
        return None, "none", "no_caption_tracks"

    track, kind = _select_english_track(tracks)
    if not track or not track.get("baseUrl"):
        return None, "none", "no_english_track"

    cap_url = track["baseUrl"]
    for attempt in range(3):
        try:
            rc = session.get(cap_url, timeout=15)
            if rc.status_code == 429:
                time.sleep(3.0 * (attempt + 1))
                continue
            if rc.status_code != 200 or not rc.text.strip():
                return None, kind, f"empty_caption_http_{rc.status_code}"
            raw = _parse_timedtext_xml(rc.text)
            cleaned = _clean_transcript(raw)
            if not cleaned:
                return None, kind, "empty_after_clean"
            return cleaned, kind, "ok"
        except Exception as e:
            if attempt == 2:
                return None, kind, f"caption_fetch_err:{type(e).__name__}"
            time.sleep(2.0 * (attempt + 1))
    return None, kind, "empty_caption_http_429"


def compute_yt_nlp_features(text: str | None, duration_sec: float | None) -> dict[str, Any]:
    if not text:
        return {
            "yt_transcript_text": None,
            "yt_word_count": 0,
            "yt_words_per_sec": None,
            "yt_cliche_count": 0,
            "yt_cliche_rate": None,
            "yt_exclaim_rate": None,
            "yt_question_rate": None,
            "yt_unique_word_ratio": None,
        }
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    wc = len(words)
    wps = (wc / float(duration_sec)) if (duration_sec and duration_sec > 0 and wc > 0) else None
    cliche_count = sum(len(p.findall(text)) for p in YT_CLICHE_PATTERNS)
    denom = max(wc / 100.0, 1.0)
    cliche_rate = cliche_count / denom if wc > 0 else None
    exclaim_rate = text.count("!") / denom if wc > 0 else None
    question_rate = text.count("?") / denom if wc > 0 else None
    uniq_ratio = (len(set(words)) / wc) if wc > 0 else None
    return {
        "yt_transcript_text": text[:4000],
        "yt_word_count": wc,
        "yt_words_per_sec": wps,
        "yt_cliche_count": cliche_count,
        "yt_cliche_rate": cliche_rate,
        "yt_exclaim_rate": exclaim_rate,
        "yt_question_rate": question_rate,
        "yt_unique_word_ratio": uniq_ratio,
    }


def run_part_b(universe: list[dict[str, Any]], resume: bool = True) -> None:
    print("\n=== PART B: Official YouTube Trailer Captions (strictly publish_date <= release_date - 7d) ===")
    cache = load_cache(YT_CACHE_PATH) if resume else {}
    if not resume and YT_CACHE_PATH.exists():
        YT_CACHE_PATH.unlink()

    # Filter strictly to PIT-valid videos
    pit_rows: list[dict[str, Any]] = []
    skipped_no_vid = 0
    skipped_non_pit = 0
    for row in universe:
        vid = row.get("video_id")
        pub = row.get("publish_date")
        rel = row.get("release_date")
        if not vid or not pub or not rel:
            skipped_no_vid += 1
            continue
        rel_d, t7_d, _, _, _ = release_to_pit_bounds(rel)
        pub_d = date.fromisoformat(pub[:10])
        if pub_d > t7_d:
            skipped_non_pit += 1
            continue
        # HARD PIT ASSERTION
        assert pub_d <= t7_d, f"PIT violation on {row['movie_id']}: pub={pub_d} > t7={t7_d}"
        pit_rows.append(row)

    print(
        f"Universe={len(universe)} | PIT-valid videos={len(pit_rows)} "
        f"(skipped no_vid={skipped_no_vid}, skipped post_t7={skipped_non_pit})"
    )

    session = requests.Session()
    results: list[dict[str, Any]] = []
    n_ok = 0
    for i, row in enumerate(pit_rows, 1):
        mid = row["movie_id"]
        if mid in cache and cache[mid].get("fetch_status") != "empty_caption_http_429":
            rec = cache[mid]
            results.append(rec)
            if rec.get("yt_word_count", 0) > 0:
                n_ok += 1
            continue

        text, kind, status = fetch_youtube_captions(session, row["video_id"])
        feats = compute_yt_nlp_features(text, row.get("duration_sec"))
        rec = {
            "movie_id": mid,
            "title": row["title"],
            "release_date": row["release_date"],
            "is_oos": int(row["is_oos"]),
            "video_id": row["video_id"],
            "publish_date": row["publish_date"],
            "trailer_lead_days": row["trailer_lead_days"],
            "duration_sec": row["duration_sec"],
            "is_pre_release_pit": True,
            "caption_track_kind": kind,
            "fetch_status": status,
            **feats,
        }
        # Double-check HARD PIT INVARIANT before persisting
        assert date.fromisoformat(rec["publish_date"][:10]) <= (
            date.fromisoformat(rec["release_date"][:10]) - timedelta(days=7)
        )
        append_cache(YT_CACHE_PATH, rec)
        results.append(rec)
        if feats["yt_word_count"] > 0:
            n_ok += 1

        if i % 15 == 0 or i == len(pit_rows):
            print(f"  [YT {i}/{len(pit_rows)}] captions_ok={n_ok} last={row['title'][:30]} ({status}, wc={feats['yt_word_count']})", flush=True)
        time.sleep(1.5)

    # Write Parquet via DuckDB
    _write_records_to_parquet(results, YT_TRANSCRIPTS_OUT_PATH)
    print(f"Saved {len(results)} rows ({n_ok} with transcripts) -> {YT_TRANSCRIPTS_OUT_PATH}")


# ---------------------------------------------------------------------------
# PART A: Official r/movies Pre-Release Trailer Discussion Threads (PIT < T-7)
# ---------------------------------------------------------------------------
ARCTIC_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
ARCTIC_COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
ARCTIC_HEADERS = {"User-Agent": "windows:rt-quant-research:v1.0 (by /u/rt_quant_research)"}


def _arctic_get(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    max_retries: int = 4,
) -> tuple[list[dict[str, Any]] | None, str]:
    """Polite GET with rate-limit-aware backoff on 429 and timeout backoff on 422/5xx."""
    last_status = "err"
    for attempt in range(max_retries):
        try:
            r = session.get(url, params=params, headers=ARCTIC_HEADERS, timeout=18)
            last_status = f"http_{r.status_code}"
            if r.status_code == 200:
                data = r.json().get("data")
                return (data if isinstance(data, list) else []), "ok"
            if r.status_code == 429:
                reset = r.headers.get("x-ratelimit-reset")
                sleep_s = 12.0 * (attempt + 1)
                if reset and reset.isdigit():
                    sleep_s = min(max(int(reset) + 2, 5), 65)
                time.sleep(sleep_s)
                continue
            if r.status_code in (422, 500, 502, 503, 504):
                sleep_s = 2.0 * (attempt + 1)
                time.sleep(sleep_s)
                continue
            return None, last_status
        except Exception as e:
            last_status = f"exc_{type(e).__name__}"
            time.sleep(2.0 * (attempt + 1))
    return None, last_status


def _filter_pit_posts(
    posts: list[dict[str, Any]],
    movie_title: str,
    cutoff_t7_utc: int,
    cutoff_450_utc: int,
    require_title_match: bool = True,
) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for p in posts:
        c_utc = p.get("created_utc")
        if c_utc is None:
            continue
        c_utc = int(c_utc)
        # HARD PIT BOUND
        if not (cutoff_450_utc <= c_utc < cutoff_t7_utc):
            continue
        ptitle = p.get("title") or ""
        if not has_trailer_keyword(ptitle):
            continue
        if require_title_match and not title_matches(movie_title, ptitle):
            continue
        assert c_utc < cutoff_t7_utc, f"PIT post violation: {c_utc} >= {cutoff_t7_utc}"
        valid.append(p)
    return valid


def _clean_query_title(movie_title: str) -> str:
    # Remove punctuation that can confuse search; keep core words
    q = re.sub(r"[:\-–—!?\"']", " ", movie_title)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def _compute_reddit_nlp(comments: list[dict[str, Any]], cutoff_t7_utc: int) -> dict[str, Any]:
    """Filter comments strictly to created_utc < cutoff_t7_utc and compute NLP metrics."""
    pit_comments: list[dict[str, Any]] = []
    for c in comments:
        c_utc = c.get("created_utc")
        if c_utc is None:
            continue
        c_utc = int(c_utc)
        if c_utc >= cutoff_t7_utc:
            continue
        # HARD PIT ASSERTION on EVERY comment
        assert c_utc < cutoff_t7_utc, f"PIT comment violation: {c_utc} >= {cutoff_t7_utc}"
        author = (c.get("author") or "").lower()
        body = (c.get("body") or "").strip()
        if not body or body in ("[deleted]", "[removed]") or author == "automoderator":
            continue
        pit_comments.append(c)

    # Sort by score descending, take top 35
    pit_comments.sort(key=lambda x: int(x.get("score") or 0), reverse=True)
    top_comments = pit_comments[:35]
    n_com = len(top_comments)

    if n_com == 0:
        return {
            "reddit_n_pit_comments": 0,
            "reddit_comments_text": None,
            "reddit_sent_pos_rate": None,
            "reddit_sent_neg_rate": None,
            "reddit_net_sentiment": None,
            "reddit_cgi_skepticism": None,
            "reddit_writing_skepticism": None,
            "reddit_director_hype": None,
        }

    def _hit_rate(patterns: list[re.Pattern[str]]) -> float:
        hits = 0
        for c in top_comments:
            b = c.get("body") or ""
            if any(p.search(b) for p in patterns):
                hits += 1
        return hits / n_com

    pos_rate = _hit_rate(REDDIT_POS_PATTERNS)
    neg_rate = _hit_rate(REDDIT_NEG_PATTERNS)
    cgi_rate = _hit_rate(REDDIT_CGI_PATTERNS)
    writing_rate = _hit_rate(REDDIT_WRITING_PATTERNS)
    director_rate = _hit_rate(REDDIT_DIRECTOR_PATTERNS)

    joined = "\n---\n".join(
        re.sub(r"\s+", " ", (c.get("body") or "").strip())
        for c in top_comments
    )[:8000]

    return {
        "reddit_n_pit_comments": n_com,
        "reddit_comments_text": joined,
        "reddit_sent_pos_rate": pos_rate,
        "reddit_sent_neg_rate": neg_rate,
        "reddit_net_sentiment": pos_rate - neg_rate,
        "reddit_cgi_skepticism": cgi_rate,
        "reddit_writing_skepticism": writing_rate,
        "reddit_director_hype": director_rate,
    }


def fetch_reddit_for_movie(session: requests.Session, row: dict[str, Any]) -> dict[str, Any]:
    rel_d, t7_d, rel_utc, cutoff_t7_utc, cutoff_450_utc = release_to_pit_bounds(row["release_date"])
    after_iso = (rel_d - timedelta(days=450)).isoformat()
    before_iso = t7_d.isoformat()
    movie_title = row["title"]
    vid = row.get("video_id")

    candidates: list[dict[str, Any]] = []
    status_notes: list[str] = []

    # Stage 1: Fast exact YouTube URL lookup if PIT video_id is present
    if vid:
        posts_u, st_u = _arctic_get(
            session,
            ARCTIC_POSTS_URL,
            {
                "subreddit": "movies",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "limit": 20,
            },
            max_retries=3,
        )
        status_notes.append(f"url:{st_u}")
        if posts_u:
            # Exact YouTube video URL match already proves movie identity; still enforce trailer kw + PIT
            candidates.extend(
                _filter_pit_posts(
                    posts_u, movie_title, cutoff_t7_utc, cutoff_450_utc, require_title_match=False
                )
            )
        time.sleep(0.35)

    # Check if Stage 1 already found a major official thread
    best_s1 = max(
        candidates,
        key=lambda p: (int(p.get("score") or 0), int(p.get("num_comments") or 0)),
        default=None,
    )
    need_title_search = (
        best_s1 is None
        or (int(best_s1.get("score") or 0) < 25 and int(best_s1.get("num_comments") or 0) < 15)
    )

    # Stage 2: Title search within strict PIT window
    # Use tight window around known PIT publish_date first (30x faster on Arctic Shift),
    # then fall back to [release - 270d, release - 7d] (strictly within release - 450d .. T-7).
    if need_title_search:
        q_title = _clean_query_title(movie_title)
        pub_str = row.get("publish_date")
        if pub_str:
            try:
                pub_d = date.fromisoformat(pub_str[:10])
                if pub_d <= t7_d:
                    tight_after = max(pub_d - timedelta(days=3), rel_d - timedelta(days=450)).isoformat()
                    tight_before = min(pub_d + timedelta(days=10), t7_d).isoformat()
                    posts_tight, st_tight = _arctic_get(
                        session,
                        ARCTIC_POSTS_URL,
                        {
                            "subreddit": "movies",
                            "title": q_title,
                            "after": tight_after,
                            "before": tight_before,
                            "limit": 50,
                        },
                        max_retries=3,
                    )
                    status_notes.append(f"tight:{st_tight}")
                    if posts_tight:
                        candidates.extend(
                            _filter_pit_posts(
                                posts_tight, movie_title, cutoff_t7_utc, cutoff_450_utc, require_title_match=True
                            )
                        )
                    time.sleep(0.8)
            except Exception:
                pass

    best_s2 = max(
        candidates,
        key=lambda p: (int(p.get("score") or 0), int(p.get("num_comments") or 0)),
        default=None,
    )
    need_wide_search = (
        best_s2 is None
        or (int(best_s2.get("score") or 0) < 15 and int(best_s2.get("num_comments") or 0) < 10)
    )
    if need_title_search and need_wide_search:
        q_title = _clean_query_title(movie_title)
        wide_after_iso = (rel_d - timedelta(days=270)).isoformat()
        posts_t, st_t = _arctic_get(
            session,
            ARCTIC_POSTS_URL,
            {
                "subreddit": "movies",
                "title": q_title,
                "after": wide_after_iso,
                "before": before_iso,
                "limit": 50,
            },
            max_retries=2,
        )
        status_notes.append(f"title:{st_t}")
        if posts_t:
            candidates.extend(
                _filter_pit_posts(
                    posts_t, movie_title, cutoff_t7_utc, cutoff_450_utc, require_title_match=True
                )
            )
        # If colon title failed/empty, try prefix before colon
        if not candidates and ":" in movie_title:
            head = _clean_query_title(movie_title.split(":", 1)[0])
            if len(head) >= 5:
                time.sleep(0.8)
                posts_h, st_h = _arctic_get(
                    session,
                    ARCTIC_POSTS_URL,
                    {
                        "subreddit": "movies",
                        "title": head,
                        "after": wide_after_iso,
                        "before": before_iso,
                        "limit": 50,
                    },
                    max_retries=3,
                )
                status_notes.append(f"head:{st_h}")
                if posts_h:
                    candidates.extend(
                        _filter_pit_posts(
                            posts_h, movie_title, cutoff_t7_utc, cutoff_450_utc, require_title_match=True
                        )
                    )

    # Deduplicate candidates by post id
    by_id: dict[str, dict[str, Any]] = {}
    for p in candidates:
        pid = p.get("id")
        if pid:
            by_id[pid] = p

    base_rec: dict[str, Any] = {
        "movie_id": row["movie_id"],
        "title": movie_title,
        "release_date": row["release_date"],
        "is_oos": int(row["is_oos"]),
        "cutoff_t7_utc": cutoff_t7_utc,
        "reddit_post_id": None,
        "reddit_post_title": None,
        "reddit_created_utc": None,
        "reddit_lead_days": None,
        "reddit_score": None,
        "reddit_upvote_ratio": None,
        "reddit_num_comments": None,
        "reddit_n_pit_comments": 0,
        "reddit_comments_text": None,
        "reddit_sent_pos_rate": None,
        "reddit_sent_neg_rate": None,
        "reddit_net_sentiment": None,
        "reddit_cgi_skepticism": None,
        "reddit_writing_skepticism": None,
        "reddit_director_hype": None,
        "fetch_status": ";".join(status_notes),
    }

    if not by_id:
        return base_rec

    best = max(
        by_id.values(),
        key=lambda p: (int(p.get("score") or 0), int(p.get("num_comments") or 0)),
    )
    post_utc = int(best["created_utc"])
    # HARD PIT ASSERTION
    assert post_utc < cutoff_t7_utc, f"PIT post violation on {row['movie_id']}: {post_utc} >= {cutoff_t7_utc}"

    pid = best["id"]
    time.sleep(0.35)
    coms, st_c = _arctic_get(
        session,
        ARCTIC_COMMENTS_URL,
        {
            "link_id": f"t3_{pid}",
            "before": before_iso,
            "limit": 100,
            "sort": "asc",
        },
        max_retries=4,
    )
    status_notes.append(f"coms:{st_c}")

    nlp = _compute_reddit_nlp(coms or [], cutoff_t7_utc)

    base_rec.update({
        "reddit_post_id": pid,
        "reddit_post_title": (best.get("title") or "")[:300],
        "reddit_created_utc": post_utc,
        "reddit_lead_days": (rel_utc - post_utc) / 86400.0,
        "reddit_score": int(best.get("score") or 0),
        "reddit_upvote_ratio": float(best["upvote_ratio"]) if best.get("upvote_ratio") is not None else None,
        "reddit_num_comments": int(best.get("num_comments") or 0),
        "fetch_status": ";".join(status_notes),
        **nlp,
    })
    return base_rec


def run_part_a(
    universe: list[dict[str, Any]],
    resume: bool = True,
    max_movies: int | None = None,
    workers: int = 3,
) -> None:
    print(
        f"\n=== PART A: r/movies Pre-Release Trailer Threads (strictly created_utc < release_date - 7d, workers={workers}) ===",
        flush=True,
    )
    cache = load_cache(REDDIT_CACHE_PATH) if resume else {}
    if not resume and REDDIT_CACHE_PATH.exists():
        REDDIT_CACHE_PATH.unlink()

    target = universe[:max_movies] if max_movies else universe
    results_by_mid: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for row in target:
        mid = row["movie_id"]
        if mid in cache:
            rec = cache[mid]
            st = rec.get("fetch_status", "")
            # Only auto-retry OOS rate-limited misses; keep non-OOS attempted records so full 336 sweep finishes cleanly
            is_retryable_miss = (
                rec.get("is_oos") == 1
                and rec.get("reddit_post_id") is None
                and ("http_422" in st or "http_429" in st or "exc_" in st)
                and "title:ok" not in st
            )
            if not is_retryable_miss:
                results_by_mid[mid] = rec
                continue
        todo.append(row)

    print(f"  Cached={len(results_by_mid)} | Remaining to fetch={len(todo)}", flush=True)
    lock = threading.Lock()
    t_start = time.time()
    done_count = 0

    def _worker(row: dict[str, Any]) -> dict[str, Any]:
        sess = requests.Session()
        rec = fetch_reddit_for_movie(sess, row)
        time.sleep(0.9)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_worker, row): row for row in todo}
        for fut in as_completed(futs):
            row = futs[fut]
            rec = fut.result()
            with lock:
                append_cache(REDDIT_CACHE_PATH, rec)
                results_by_mid[row["movie_id"]] = rec
                done_count += 1
                if done_count % 15 == 0 or done_count == len(todo):
                    ordered = [results_by_mid[r["movie_id"]] for r in target if r["movie_id"] in results_by_mid]
                    n_found = sum(1 for x in ordered if x.get("reddit_post_id"))
                    n_oos_found = sum(1 for x in ordered if x.get("is_oos") == 1 and x.get("reddit_post_id"))
                    n_with_coms = sum(1 for x in ordered if (x.get("reddit_n_pit_comments") or 0) > 0)
                    elapsed = time.time() - t_start
                    print(
                        f"  [Reddit {len(ordered)}/{len(target)} | +{done_count}/{len(todo)} in {elapsed:.0f}s] "
                        f"found={n_found} (OOS={n_oos_found}, with_coms={n_with_coms}) "
                        f"last={row['title'][:26]} -> id={rec['reddit_post_id']} "
                        f"score={rec['reddit_score']} ncom={rec['reddit_n_pit_comments']}",
                        flush=True,
                    )
                    _write_records_to_parquet(ordered, REDDIT_OUT_PATH)

    ordered = [results_by_mid[r["movie_id"]] for r in target if r["movie_id"] in results_by_mid]
    _write_records_to_parquet(ordered, REDDIT_OUT_PATH)
    n_found = sum(1 for x in ordered if x.get("reddit_post_id"))
    n_with_coms = sum(1 for x in ordered if (x.get("reddit_n_pit_comments") or 0) > 0)
    print(f"Saved {len(ordered)} rows (found={n_found}, with_coms={n_with_coms}) -> {REDDIT_OUT_PATH}", flush=True)


# ---------------------------------------------------------------------------
# DuckDB Parquet Writer & Strict PIT Verification
# ---------------------------------------------------------------------------
def _write_records_to_parquet(records: list[dict[str, Any]], out_path: Path) -> None:
    if not records:
        return
    tmp_ndjson = SCRATCH_DIR / f"{out_path.stem}_tmp.ndjson"
    with tmp_ndjson.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_json_auto('{tmp_ndjson.as_posix()}', maximum_object_size=10485760)
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.close()


def verify_pit_and_report() -> None:
    print("\n================ STRICT PIT VERIFICATION & COVERAGE REPORT ================")
    con = duckdb.connect()

    if REDDIT_OUT_PATH.exists():
        # Verify 0 PIT violations
        v_red = con.execute(
            f"""
            SELECT COUNT(*) FROM '{REDDIT_OUT_PATH.as_posix()}'
            WHERE reddit_created_utc IS NOT NULL
              AND reddit_created_utc >= CAST(
                  EPOCH(CAST(TRY_CAST(release_date AS DATE) - INTERVAL 7 DAY AS TIMESTAMP))
                  AS BIGINT
              )
            """
        ).fetchone()[0]
        assert v_red == 0, f"FATAL: {v_red} PIT violations in {REDDIT_OUT_PATH}!"
        stats_red = con.execute(
            f"""
            SELECT
                CASE WHEN is_oos = 1 THEN 'OOS (83)' ELSE 'NON_OOS (253)' END AS cohort,
                COUNT(*) AS n_total,
                SUM(CASE WHEN reddit_post_id IS NOT NULL THEN 1 ELSE 0 END) AS n_matched,
                SUM(CASE WHEN reddit_n_pit_comments > 0 THEN 1 ELSE 0 END) AS n_with_comments,
                ROUND(AVG(reddit_lead_days), 1) AS avg_lead_days,
                ROUND(AVG(reddit_net_sentiment), 3) AS avg_net_sent,
                MIN(reddit_lead_days) AS min_lead_days
            FROM '{REDDIT_OUT_PATH.as_posix()}'
            GROUP BY 1
            ORDER BY 1 DESC
            """
        ).fetchall()
        print(f"PART A ({REDDIT_OUT_PATH.name}): PIT violations = {v_red} (ASSERTED 0)")
        for row in stats_red:
            print(f"  {row[0]}: total={row[1]}, matched={row[2]} ({100*row[2]/max(row[1],1):.1f}%), with_comments={row[3]}, avg_lead={row[4]}d, min_lead={row[6]:.2f}d, avg_net_sent={row[5]}" if row[6] is not None else f"  {row[0]}: {row}")

    if YT_TRANSCRIPTS_OUT_PATH.exists():
        v_yt = con.execute(
            f"""
            SELECT COUNT(*) FROM '{YT_TRANSCRIPTS_OUT_PATH.as_posix()}'
            WHERE TRY_CAST(publish_date AS DATE) > TRY_CAST(release_date AS DATE) - INTERVAL 7 DAY
            """
        ).fetchone()[0]
        assert v_yt == 0, f"FATAL: {v_yt} PIT violations in {YT_TRANSCRIPTS_OUT_PATH}!"
        stats_yt = con.execute(
            f"""
            SELECT
                CASE WHEN is_oos = 1 THEN 'OOS (83)' ELSE 'NON_OOS (253)' END AS cohort,
                COUNT(*) AS n_pit_videos,
                SUM(CASE WHEN yt_word_count > 0 THEN 1 ELSE 0 END) AS n_transcripts,
                ROUND(AVG(CASE WHEN yt_word_count > 0 THEN yt_word_count END), 1) AS avg_wc,
                ROUND(AVG(yt_words_per_sec), 2) AS avg_wps,
                ROUND(AVG(yt_cliche_rate), 2) AS avg_cliche_rate,
                ROUND(AVG(yt_unique_word_ratio), 3) AS avg_lex_div,
                MIN(TRY_CAST(release_date AS DATE) - TRY_CAST(publish_date AS DATE)) AS min_lead_days
            FROM '{YT_TRANSCRIPTS_OUT_PATH.as_posix()}'
            GROUP BY 1
            ORDER BY 1 DESC
            """
        ).fetchall()
        print(f"PART B ({YT_TRANSCRIPTS_OUT_PATH.name}): PIT violations = {v_yt} (ASSERTED 0)")
        for row in stats_yt:
            print(f"  {row[0]}: pit_videos={row[1]}, transcripts={row[2]} ({100*row[2]/max(row[1],1):.1f}%), avg_wc={row[3]}, avg_wps={row[4]}, cliche_rate={row[5]}, lex_div={row[6]}, min_lead={row[7]}d")

    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint 2 PIT Crowd & Trailer NLP Collector")
    parser.add_argument("--part", choices=["a", "b", "both"], default="both")
    parser.add_argument("--no-resume", action="store_true", help="Ignore scratch cache and re-fetch")
    parser.add_argument("--max-movies", type=int, default=None, help="Optional cap for Part A testing")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for Part A")
    args = parser.parse_args()

    universe = load_universe()
    print(f"Loaded unified Sprint 2 universe: {len(universe)} movies ({sum(r['is_oos'] for r in universe)} OOS)", flush=True)

    if args.part in ("b", "both"):
        run_part_b(universe, resume=not args.no_resume)
    if args.part in ("a", "both"):
        run_part_a(universe, resume=not args.no_resume, max_movies=args.max_movies, workers=args.workers)

    verify_pit_and_report()


if __name__ == "__main__":
    main()
