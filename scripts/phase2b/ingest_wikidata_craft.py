"""
Phase 2b: Wikidata Craft & Source Collector.

Ingests strictly pre-release production craft credits and source-material flags
from Wikipedia + Wikidata for all 2,323 movies in data/pit_store/movies.parquet:
  - P344  -> cinematographer (first non-deprecated DP)
  - P1040 -> editor (first non-deprecated film editor)
  - P86   -> composer (first non-deprecated composer)
  - P144  -> based_on QIDs & wd_has_based_on (0/1)
  - P272  -> prod_company_wd (first non-deprecated production company)
  - P57   -> director_wd (first non-deprecated director)
  - P58   -> screenwriter_wd (first non-deprecated screenwriter)

ZERO LOOKAHEAD GUARANTEE:
  Post-release properties (e.g. P166 awards, P1411 nominations, P2142 box office,
  P444 review score) are NEVER extracted or stored.

Output: data/phase2b/wikidata_craft.parquet (written via DuckDB).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, ".pylibs")
sys.path.insert(0, "src")

import duckdb
import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "RTPredMarketResearch/1.0 (research@rtquant.org)"

MOVIES_PATH = "data/pit_store/movies.parquet"
OOS_MOVIES_PATH = "data/pit_store/oos_movies.parquet"
OUT_PATH = "data/phase2b/wikidata_craft.parquet"

BATCH_SIZE = 50
SLEEP_BETWEEN_BATCHES = 0.12
MAX_RETRIES = 6

# Strictly pre-release production credit properties ONLY.
# P166 (awards) and any post-release properties are explicitly excluded.
ALLOWED_PROPERTIES = {
    "P344",   # director of photography (cinematographer)
    "P1040",  # film editor
    "P86",    # composer
    "P144",   # based on
    "P272",   # production company
    "P57",    # director
    "P58",    # screenwriter
}


def chunked(seq: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
    )
    return sess


def post_json_with_retry(
    sess: requests.Session,
    url: str,
    data: Dict[str, Any],
    timeout: int = 45,
) -> Dict[str, Any]:
    backoff = 1.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = sess.post(url, data=data, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                if "error" in payload:
                    code = payload["error"].get("code", "")
                    if code in ("maxlag", "ratelimited") and attempt < MAX_RETRIES:
                        wait_s = max(backoff, float(resp.headers.get("Retry-After", 2)))
                        time.sleep(wait_s)
                        backoff *= 2.0
                        continue
                    raise RuntimeError(f"MediaWiki API error: {payload['error']}")
                return payload
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                time.sleep(wait_s)
                backoff = min(backoff * 2.0, 30.0)
                continue
            resp.raise_for_status()
        except (requests.RequestException, ValueError) as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Request failed after {MAX_RETRIES} attempts: {exc}") from exc
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)
    raise RuntimeError("Unreachable retry loop exit")


def fetch_wiki_qids(
    sess: requests.Session, wiki_articles: List[str]
) -> Dict[str, Optional[str]]:
    """Step A: Map English Wikipedia article titles to Wikidata QIDs in batches of 50."""
    unique_articles = list(dict.fromkeys(wiki_articles))
    article_to_qid: Dict[str, Optional[str]] = {}
    total_batches = (len(unique_articles) + BATCH_SIZE - 1) // BATCH_SIZE

    for idx, batch in enumerate(chunked(unique_articles, BATCH_SIZE), start=1):
        payload = post_json_with_retry(
            sess,
            WIKI_API,
            data={
                "action": "query",
                "prop": "pageprops",
                "ppprop": "wikibase_item",
                "redirects": "1",
                "format": "json",
                "titles": "|".join(batch),
            },
        )
        query = payload.get("query", {})
        norm_map = {
            item["from"]: item["to"] for item in query.get("normalized", [])
        }
        redir_map = {
            item["from"]: item["to"] for item in query.get("redirects", [])
        }
        title_to_qid: Dict[str, Optional[str]] = {}
        for page in query.get("pages", {}).values():
            title = page.get("title")
            if not title:
                continue
            qid = page.get("pageprops", {}).get("wikibase_item")
            title_to_qid[title] = qid

        for raw_title in batch:
            t = norm_map.get(raw_title, raw_title)
            seen = set()
            while t in redir_map and t not in seen:
                seen.add(t)
                t = redir_map[t]
            qid = title_to_qid.get(t)
            if qid is None:
                alt = raw_title.replace("_", " ")
                alt = norm_map.get(alt, alt)
                seen2 = set()
                while alt in redir_map and alt not in seen2:
                    seen2.add(alt)
                    alt = redir_map[alt]
                qid = title_to_qid.get(alt)
            article_to_qid[raw_title] = qid

        if idx % 10 == 0 or idx == total_batches:
            found = sum(1 for v in article_to_qid.values() if v)
            print(
                f"[Step A] Wikipedia QID batch {idx}/{total_batches} "
                f"(resolved {found}/{len(article_to_qid)})",
                flush=True,
            )
        time.sleep(SLEEP_BETWEEN_BATCHES)

    return article_to_qid


def extract_claim_qids(claims: Dict[str, Any], prop: str) -> List[str]:
    """Extract non-deprecated item QIDs for a property, preferred rank first."""
    assert prop in ALLOWED_PROPERTIES, f"Disallowed property: {prop}"
    raw_claims = claims.get(prop, [])
    preferred: List[str] = []
    normal: List[str] = []

    for claim in raw_claims:
        rank = claim.get("rank", "normal")
        if rank == "deprecated":
            continue
        mainsnak = claim.get("mainsnak", {})
        if mainsnak.get("snaktype") != "value":
            continue
        datavalue = mainsnak.get("datavalue", {})
        val = datavalue.get("value")
        if isinstance(val, dict) and isinstance(val.get("id"), str):
            qid = val["id"]
            if rank == "preferred":
                if qid not in preferred:
                    preferred.append(qid)
            else:
                if qid not in normal:
                    normal.append(qid)

    # Deduplicate preserving preferred-first order
    result = list(preferred)
    for q in normal:
        if q not in result:
            result.append(q)
    return result


def fetch_wikidata_claims(
    sess: requests.Session, qids: List[str]
) -> Dict[str, Dict[str, Any]]:
    """Step B: Fetch pre-release production claims for all movie QIDs in batches of 50."""
    unique_qids = list(dict.fromkeys(q for q in qids if q))
    qid_to_craft: Dict[str, Dict[str, Any]] = {}
    total_batches = (len(unique_qids) + BATCH_SIZE - 1) // BATCH_SIZE

    for idx, batch in enumerate(chunked(unique_qids, BATCH_SIZE), start=1):
        payload = post_json_with_retry(
            sess,
            WIKIDATA_API,
            data={
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": "claims",
                "format": "json",
            },
        )
        entities = payload.get("entities", {})
        for qid in batch:
            ent = entities.get(qid, {})
            if "missing" in ent:
                continue
            claims = ent.get("claims", {})
            p344 = extract_claim_qids(claims, "P344")
            p1040 = extract_claim_qids(claims, "P1040")
            p86 = extract_claim_qids(claims, "P86")
            p144 = extract_claim_qids(claims, "P144")
            p272 = extract_claim_qids(claims, "P272")
            p57 = extract_claim_qids(claims, "P57")
            p58 = extract_claim_qids(claims, "P58")

            qid_to_craft[qid] = {
                "cinematographer_qid": p344[0] if p344 else None,
                "editor_qid": p1040[0] if p1040 else None,
                "composer_qid": p86[0] if p86 else None,
                "based_on_qids": p144,
                "wd_has_based_on": 1 if len(p144) > 0 else 0,
                "prod_company_wd_qid": p272[0] if p272 else None,
                "director_wd_qid": p57[0] if p57 else None,
                "screenwriter_wd_qid": p58[0] if p58 else None,
            }

        if idx % 10 == 0 or idx == total_batches:
            print(
                f"[Step B] Wikidata claims batch {idx}/{total_batches} "
                f"(fetched {len(qid_to_craft)}/{len(unique_qids)})",
                flush=True,
            )
        time.sleep(SLEEP_BETWEEN_BATCHES)

    return qid_to_craft


def fetch_entity_labels(
    sess: requests.Session, entity_qids: List[str]
) -> Dict[str, Optional[str]]:
    """Step C: Resolve English (fallback mul) labels for unique entity QIDs in batches of 50."""
    unique_qids = list(dict.fromkeys(q for q in entity_qids if q))
    qid_to_label: Dict[str, Optional[str]] = {}
    total_batches = (len(unique_qids) + BATCH_SIZE - 1) // BATCH_SIZE

    for idx, batch in enumerate(chunked(unique_qids, BATCH_SIZE), start=1):
        payload = post_json_with_retry(
            sess,
            WIKIDATA_API,
            data={
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": "labels",
                "languages": "en|mul",
                "languagefallback": "1",
                "format": "json",
            },
        )
        entities = payload.get("entities", {})
        for qid in batch:
            ent = entities.get(qid, {})
            labels = ent.get("labels", {})
            label = None
            if "en" in labels and labels["en"].get("value"):
                label = labels["en"]["value"]
            elif "mul" in labels and labels["mul"].get("value"):
                label = labels["mul"]["value"]
            qid_to_label[qid] = label

        if idx % 20 == 0 or idx == total_batches:
            resolved = sum(1 for v in qid_to_label.values() if v)
            print(
                f"[Step C] Wikidata labels batch {idx}/{total_batches} "
                f"(resolved {resolved}/{len(qid_to_label)})",
                flush=True,
            )
        time.sleep(SLEEP_BETWEEN_BATCHES)

    return qid_to_label


def main() -> None:
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    con = duckdb.connect()
    movies = con.execute(
        f"""
        SELECT movie_id, title, wiki_article, release_date
        FROM read_parquet('{MOVIES_PATH}')
        """
    ).fetchall()
    print(f"Loaded {len(movies)} movies from {MOVIES_PATH}", flush=True)

    sess = make_session()

    # Step A: Wikipedia -> Wikidata QID
    wiki_articles = [row[2] for row in movies]
    article_to_qid = fetch_wiki_qids(sess, wiki_articles)

    # Step B: Wikidata claims
    movie_qids = [article_to_qid.get(a) for a in wiki_articles if article_to_qid.get(a)]
    qid_to_craft = fetch_wikidata_claims(sess, movie_qids)

    # Step C: Resolve labels for P344, P1040, P86, P272, P57, P58
    person_org_qids: List[str] = []
    for craft in qid_to_craft.values():
        for key in (
            "cinematographer_qid",
            "editor_qid",
            "composer_qid",
            "prod_company_wd_qid",
            "director_wd_qid",
            "screenwriter_wd_qid",
        ):
            val = craft.get(key)
            if val:
                person_org_qids.append(val)

    print(
        f"Resolving labels for {len(set(person_org_qids))} unique person/entity QIDs...",
        flush=True,
    )
    qid_to_label = fetch_entity_labels(sess, person_org_qids)

    # Assemble output rows
    rows: List[Tuple[Any, ...]] = []
    for movie_id, title, wiki_article, release_date in movies:
        wd_qid = article_to_qid.get(wiki_article)
        craft = qid_to_craft.get(wd_qid, {}) if wd_qid else {}

        cin_qid = craft.get("cinematographer_qid")
        ed_qid = craft.get("editor_qid")
        comp_qid = craft.get("composer_qid")
        pc_qid = craft.get("prod_company_wd_qid")
        dir_qid = craft.get("director_wd_qid")
        wr_qid = craft.get("screenwriter_wd_qid")
        based_on_list = craft.get("based_on_qids", [])
        wd_has_based_on = int(craft.get("wd_has_based_on", 0))

        rows.append(
            (
                movie_id,
                title,
                wiki_article,
                release_date,
                wd_qid,
                qid_to_label.get(cin_qid) if cin_qid else None,
                qid_to_label.get(ed_qid) if ed_qid else None,
                qid_to_label.get(comp_qid) if comp_qid else None,
                qid_to_label.get(pc_qid) if pc_qid else None,
                qid_to_label.get(dir_qid) if dir_qid else None,
                qid_to_label.get(wr_qid) if wr_qid else None,
                wd_has_based_on,
                "|".join(based_on_list) if based_on_list else None,
                cin_qid,
                ed_qid,
                comp_qid,
                pc_qid,
                dir_qid,
                wr_qid,
            )
        )

    # Write Parquet via DuckDB
    con.execute(
        """
        CREATE TABLE wikidata_craft (
            movie_id VARCHAR,
            title VARCHAR,
            wiki_article VARCHAR,
            release_date VARCHAR,
            wd_qid VARCHAR,
            cinematographer VARCHAR,
            editor VARCHAR,
            composer VARCHAR,
            prod_company_wd VARCHAR,
            director_wd VARCHAR,
            screenwriter_wd VARCHAR,
            wd_has_based_on INTEGER,
            based_on_qids VARCHAR,
            cinematographer_qid VARCHAR,
            editor_qid VARCHAR,
            composer_qid VARCHAR,
            prod_company_wd_qid VARCHAR,
            director_wd_qid VARCHAR,
            screenwriter_wd_qid VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO wikidata_craft VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute(
        f"COPY wikidata_craft TO '{OUT_PATH}' (FORMAT PARQUET)"
    )
    elapsed = time.time() - t0
    print(f"\nSaved {len(rows)} rows to {OUT_PATH} in {elapsed:.1f}s", flush=True)

    # Coverage stats overall and on 83 Kalshi OOS movies
    def print_stats(label: str, query_sql: str) -> None:
        r = con.execute(query_sql).fetchone()
        n, n_qid, n_cin, n_ed, n_comp, n_pc, n_dir, n_wr, n_based = r
        print(f"\n=== Coverage: {label} (N={n}) ===")
        print(f"  wd_qid          : {n_qid:4d} / {n} ({100.0 * n_qid / n:.1f}%)")
        print(f"  cinematographer : {n_cin:4d} / {n} ({100.0 * n_cin / n:.1f}%)")
        print(f"  editor          : {n_ed:4d} / {n} ({100.0 * n_ed / n:.1f}%)")
        print(f"  composer        : {n_comp:4d} / {n} ({100.0 * n_comp / n:.1f}%)")
        print(f"  prod_company_wd : {n_pc:4d} / {n} ({100.0 * n_pc / n:.1f}%)")
        print(f"  director_wd     : {n_dir:4d} / {n} ({100.0 * n_dir / n:.1f}%)")
        print(f"  screenwriter_wd : {n_wr:4d} / {n} ({100.0 * n_wr / n:.1f}%)")
        print(f"  wd_has_based_on : {n_based:4d} / {n} ({100.0 * n_based / n:.1f}%)")

    print_stats(
        "ALL MOVIES",
        f"""
        SELECT
            COUNT(*),
            COUNT(wd_qid),
            COUNT(cinematographer),
            COUNT(editor),
            COUNT(composer),
            COUNT(prod_company_wd),
            COUNT(director_wd),
            COUNT(screenwriter_wd),
            SUM(wd_has_based_on)
        FROM read_parquet('{OUT_PATH}')
        """,
    )
    print_stats(
        "KALSHI OOS MOVIES",
        f"""
        SELECT
            COUNT(*),
            COUNT(w.wd_qid),
            COUNT(w.cinematographer),
            COUNT(w.editor),
            COUNT(w.composer),
            COUNT(w.prod_company_wd),
            COUNT(w.director_wd),
            COUNT(w.screenwriter_wd),
            SUM(w.wd_has_based_on)
        FROM read_parquet('{OOS_MOVIES_PATH}') o
        LEFT JOIN read_parquet('{OUT_PATH}') w ON o.movie_id = w.movie_id
        """,
    )

    # Verify schema has zero lookahead fields
    cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{OUT_PATH}')").fetchall()]
    print(f"\nOutput schema ({len(cols)} columns): {cols}")


if __name__ == "__main__":
    main()
