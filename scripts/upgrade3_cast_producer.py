"""Upgrade 3: Fast-Backfill Lead Cast & Producer via Batched MediaWiki API.

Backfills `lead_actor` (first billed actor in `| starring =`) and `producer`
(first producer in `| producer =`) for all remaining `"Unknown"` movies in
`data/pit_store/movies.parquet` using MediaWiki's batched `titles=A|B|C...` API
(up to 50 titles per HTTP request, ~20 requests total).

Persists the updated `movies.parquet` via `PITStore` and verifies
`PITStore.assert_no_lookahead()`.
"""

from __future__ import annotations

import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import requests

from rt_quant.store import PITStore

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "RTPredMarketResearch/1.0 (https://github.com/rt-pred-market-trading; research@rtquant.org)"


def _extract_infobox_first_person(wikitext: str, field_name: str) -> str:
    """Extract the first clean person name from an Infobox `| <field_name> =` block."""
    if not wikitext:
        return "Unknown"
    m = re.search(
        rf"^\s*\|\s*{re.escape(field_name)}\s*=\s*(.*?)(?=\n\s*\|\s*[a-zA-Z0-9_ ]+\s*=|\n\s*\}}\}}|\Z)",
        wikitext,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if not m:
        return "Unknown"

    block = m.group(1)
    # Strip comments and refs
    block = re.sub(r"<!--.*?-->", " ", block, flags=re.DOTALL)
    block = re.sub(r"<ref[^>]*>.*?</ref>", " ", block, flags=re.IGNORECASE | re.DOTALL)
    block = re.sub(r"<ref[^/]*/>", " ", block, flags=re.IGNORECASE)

    # Convert wiki links: [[Target|Display]] -> Display, [[Target]] -> Target
    block = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", block)
    block = re.sub(r"\[\[([^\]]+)\]\]", r"\1", block)

    # Remove common list wrapper template openings
    block = re.sub(
        r"\{\{\s*(?:plainlist|plain\s+list|ubl|unbulleted\s+list|flatlist|hlist|collapsible\s+list|ublist)\s*\|?",
        "\n",
        block,
        flags=re.IGNORECASE,
    )
    # Remove any remaining small templates like {{small|...}} or {{nowrap|...}}
    block = re.sub(r"\{\{[^{}|]+\|([^{}]+)\}\}", r"\1", block)
    block = re.sub(r"\{\{[^{}]*\}\}", " ", block)
    block = block.replace("}}", "\n").replace("{{", "\n")

    # Normalize line breaks and separators
    block = re.sub(r"<br\s*/?>", "\n", block, flags=re.IGNORECASE)
    block = re.sub(r"</?small>|</?span[^>]*>|</?div[^>]*>|'''|''", "", block, flags=re.IGNORECASE)

    candidates = re.split(r"[\n*•|]", block)
    skip_tokens = {
        "plainlist", "plain list", "ubl", "unbulleted list", "flatlist", "hlist",
        "collapsible list", "see below", "various", "none", "tba", "tbd", "title",
        "class", "style", "list_style", "bullets", "unknown", "uncredited",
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


def _fetch_batch_wikitext(
    session: requests.Session,
    titles: list[str],
    max_retries: int = 5,
) -> dict[str, str]:
    """Fetch latest revision wikitext for up to 50 titles in a single MediaWiki API request.

    Resolves MediaWiki `normalized` and `redirects` chains so results are keyed by
    the exact input strings in `titles`.
    """
    if not titles:
        return {}

    params = {
        "action": "query",
        "titles": "|".join(titles),
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }

    data: Optional[dict[str, Any]] = None
    for attempt in range(max_retries):
        try:
            resp = session.get(WIKI_API, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                break
            if resp.status_code == 429:
                ra = resp.headers.get("Retry-After")
                wait_s = float(ra) if (ra and ra.isdigit()) else (2.5 * (attempt + 1))
                time.sleep(wait_s + random.uniform(0.1, 0.5))
                continue
            if resp.status_code in (500, 502, 503, 504):
                time.sleep(0.8 * (2 ** attempt) + random.uniform(0.1, 0.4))
                continue
            break
        except (requests.RequestException, ValueError):
            time.sleep(0.6 * (2 ** attempt) + random.uniform(0.1, 0.3))

    if not data or "query" not in data:
        return {}

    q = data["query"]
    norm_map = {item["from"]: item["to"] for item in q.get("normalized", [])}
    redir_map = {item["from"]: item["to"] for item in q.get("redirects", [])}

    page_content: dict[str, str] = {}
    for page in q.get("pages", []):
        if page.get("missing"):
            continue
        revs = page.get("revisions", [])
        if not revs:
            continue
        content = revs[0].get("slots", {}).get("main", {}).get("content", "") or ""
        if content:
            page_content[page["title"]] = content

    out: dict[str, str] = {}
    for raw_t in titles:
        cur = norm_map.get(raw_t, raw_t)
        seen = set()
        while cur in redir_map and cur not in seen:
            seen.add(cur)
            cur = redir_map[cur]
        if cur in page_content:
            out[raw_t] = page_content[cur]
    return out


def _batched_query_and_extract(
    session: requests.Session,
    title_list: list[str],
    batch_size: int = 50,
    pause_s: float = 0.15,
) -> dict[str, tuple[str, str]]:
    """Query MediaWiki in batches of `batch_size` and return {title: (lead_actor, producer)}."""
    unique_titles = list(dict.fromkeys([t for t in title_list if t]))
    extracted: dict[str, tuple[str, str]] = {}
    n_batches = (len(unique_titles) + batch_size - 1) // batch_size

    for b_idx in range(n_batches):
        batch = unique_titles[b_idx * batch_size : (b_idx + 1) * batch_size]
        wt_map = _fetch_batch_wikitext(session, batch)
        for t, wt in wt_map.items():
            # Verify it actually looks like a film infobox or has starring/producer fields
            actor = _extract_infobox_first_person(wt, "starring")
            prod = _extract_infobox_first_person(wt, "producer")
            if actor != "Unknown" or prod != "Unknown":
                extracted[t] = (actor, prod)
        if b_idx < n_batches - 1:
            time.sleep(pause_s)

    return extracted


def main() -> None:
    t0 = time.time()
    store_dir = ROOT / "data" / "pit_store"
    with PITStore(store_dir) as store:
        store.register_existing()
        movies_df = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()

    n_total = len(movies_df)
    movies_df["lead_actor"] = movies_df["lead_actor"].fillna("Unknown").replace("", "Unknown")
    movies_df["producer"] = movies_df["producer"].fillna("Unknown").replace("", "Unknown")

    before_actor = int((movies_df["lead_actor"] != "Unknown").sum())
    before_prod = int((movies_df["producer"] != "Unknown").sum())
    print(f"Loaded {n_total:,} movies from movies.parquet")
    print(f"Before backfill: lead_actor={before_actor}/{n_total} ({100*before_actor/n_total:.1f}%), "
          f"producer={before_prod}/{n_total} ({100*before_prod/n_total:.1f}%)")

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    # Pass 1: Query all movies where lead_actor == "Unknown" OR producer == "Unknown" using wiki_article
    need_mask = (movies_df["lead_actor"] == "Unknown") | (movies_df["producer"] == "Unknown")
    need_df = movies_df[need_mask].copy()
    p1_titles = [
        str(x).strip()
        for x in need_df["wiki_article"].dropna().tolist()
        if str(x).strip() and str(x).strip().lower() not in ("nan", "none")
    ]
    print(f"Pass 1: Querying {len(p1_titles):,} unique wiki_article titles in {(len(set(p1_titles))+49)//50} batched requests...")
    p1_res = _batched_query_and_extract(sess, p1_titles, batch_size=50, pause_s=0.15)

    filled_a_p1 = 0
    filled_p_p1 = 0
    for idx, row in movies_df[need_mask].iterrows():
        art = str(row.get("wiki_article", "")).strip()
        if art in p1_res:
            actor, prod = p1_res[art]
            if movies_df.at[idx, "lead_actor"] == "Unknown" and actor != "Unknown":
                movies_df.at[idx, "lead_actor"] = actor
                filled_a_p1 += 1
            if movies_df.at[idx, "producer"] == "Unknown" and prod != "Unknown":
                movies_df.at[idx, "producer"] = prod
                filled_p_p1 += 1

    print(f"Pass 1 filled: +{filled_a_p1} lead_actor, +{filled_p_p1} producer ({time.time() - t0:.1f}s)")

    # Pass 2: Fallback disambiguated titles for remaining Unknowns (e.g. `Title_(YYYY_film)` and `Title_(film)`)
    still_mask = (movies_df["lead_actor"] == "Unknown") | (movies_df["producer"] == "Unknown")
    still_df = movies_df[still_mask].copy()
    if len(still_df) > 0:
        fallback_candidates: dict[int, list[str]] = {}
        all_fb_titles: list[str] = []
        for idx, row in still_df.iterrows():
            title = str(row.get("title", "")).strip()
            rel_yr = str(row.get("release_date", ""))[:4]
            if not title:
                continue
            slug = title.replace(" ", "_")
            cands = []
            if rel_yr.isdigit():
                cands.append(f"{slug}_({rel_yr}_film)")
            cands.append(f"{slug}_(film)")
            fallback_candidates[idx] = cands
            all_fb_titles.extend(cands)

        print(f"Pass 2: Fallback disambiguation for {len(still_df)} remaining films ({len(set(all_fb_titles))} candidate titles)...")
        p2_res = _batched_query_and_extract(sess, all_fb_titles, batch_size=50, pause_s=0.15)

        filled_a_p2 = 0
        filled_p_p2 = 0
        for idx, cands in fallback_candidates.items():
            for cand in cands:
                if cand in p2_res:
                    actor, prod = p2_res[cand]
                    if movies_df.at[idx, "lead_actor"] == "Unknown" and actor != "Unknown":
                        movies_df.at[idx, "lead_actor"] = actor
                        filled_a_p2 += 1
                    if movies_df.at[idx, "producer"] == "Unknown" and prod != "Unknown":
                        movies_df.at[idx, "producer"] = prod
                        filled_p_p2 += 1
                    if movies_df.at[idx, "lead_actor"] != "Unknown" and movies_df.at[idx, "producer"] != "Unknown":
                        break
        print(f"Pass 2 filled: +{filled_a_p2} lead_actor, +{filled_p_p2} producer ({time.time() - t0:.1f}s)")

    after_actor = int((movies_df["lead_actor"] != "Unknown").sum())
    after_prod = int((movies_df["producer"] != "Unknown").sum())
    print(f"After backfill : lead_actor={after_actor}/{n_total} ({100*after_actor/n_total:.1f}%), "
          f"producer={after_prod}/{n_total} ({100*after_prod/n_total:.1f}%)")

    # Persist via PITStore and verify structural PIT invariants
    with PITStore(store_dir) as store:
        store.write_table("movies", movies_df)
        store.register_existing()
        checks = store.assert_no_lookahead()

    print(f"PITStore.assert_no_lookahead(): {checks}")
    assert all(checks.values()), f"PITStore lookahead check failed: {checks}"

    # Quick top-frequency sanity check
    print("\nTop 10 Lead Actors in corpus:")
    print(movies_df[movies_df["lead_actor"] != "Unknown"]["lead_actor"].value_counts().head(10).to_string())
    print("\nTop 10 Producers in corpus:")
    print(movies_df[movies_df["producer"] != "Unknown"]["producer"].value_counts().head(10).to_string())
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
