"""Kalshi & Polymarket (including Jon-Becker/prediction-market-analysis) PIT market ingestors.

Supports:
1. Live Kalshi historical candle dumps (`data/kalshi_rt_candles.jsonl`) across horizons T-14d..T-1d.
2. Live Polymarket RT contract dumps (`data/polymarket_rt_markets.jsonl`, 169 resolved movies).
3. Direct DuckDB Parquet ingestion of `Jon-Becker/prediction-market-analysis`
   (`data/polymarket/markets/*.parquet` + `data/polymarket/trades/*.parquet`) when present locally.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import duckdb
import numpy as np
import pandas as pd

from .tmdb import normalize_movie_title


def _parse_iso_ts(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    try:
        cleaned = str(s).replace("Z", "+00:00")
        if cleaned.endswith("+00"):
            cleaned = cleaned + ":00"
        return int(datetime.fromisoformat(cleaned).timestamp())
    except Exception:
        return None


def _snap_candle_at(candles: list[dict], close_ts: int, days_before: int) -> Optional[dict]:
    """Return latest PIT candle strictly on or before `close_ts - days_before * 86400`."""
    target = close_ts - int(days_before * 86400)
    best = None
    for c in candles:
        ts = c.get("ts")
        if ts is None or ts > target:
            continue
        p = float(c["c"]) if c.get("c") not in (None, "") else None
        bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
        ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
        if p is None and bid is not None and ask is not None and ask > 0:
            p = 0.5 * (bid + ask)
        if p is not None and 0.0 < p < 1.0 and (best is None or ts > best["ts"]):
            b = bid if bid is not None else max(0.01, p - 0.02)
            a = ask if ask is not None else min(0.99, p + 0.02)
            best = {
                "ts": int(ts),
                "mid": float(p),
                "bid": float(min(b, p)),
                "ask": float(max(a, p)),
            }
    return best


def load_kalshi_snapshots(
    jsonl_path: str | Path,
    horizons: Iterable[int] = (14, 10, 7, 5, 3, 2, 1),
) -> pd.DataFrame:
    """Parse Kalshi RT candle JSONL into the unified PIT `market_snapshots` schema."""
    rows: list[dict] = []
    with open(jsonl_path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("result") not in ("yes", "no"):
                continue
            close_ts = _parse_iso_ts(r.get("close_time"))
            if not close_ts:
                continue
            strike = float(r["floor_strike"]) if r.get("floor_strike") is not None else np.nan
            if np.isnan(strike):
                continue
            actual = (
                float(r["expiration_value"])
                if r.get("expiration_value") not in (None, "")
                else np.nan
            )
            y = 1 if r["result"] == "yes" else 0
            vol = float(r.get("volume") or 0.0)
            cs = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)
            event_id = r["event_ticker"]
            clean_title = normalize_movie_title(r.get("title", event_id))
            for h in horizons:
                snap = _snap_candle_at(cs, close_ts, int(h))
                if snap is None:
                    continue
                rows.append(
                    {
                        "venue": "kalshi",
                        "event_id": event_id,
                        "movie_id": f"kalshi:{event_id}",
                        "title": clean_title,
                        "ticker": r["ticker"],
                        "strike": strike,
                        "horizon_days": int(h),
                        "snapshot_ts": snap["ts"],
                        "close_ts": int(close_ts),
                        "mid_price": snap["mid"],
                        "yes_bid": snap["bid"],
                        "yes_ask": snap["ask"],
                        "spread": max(0.0, snap["ask"] - snap["bid"]),
                        "volume": vol,
                        "outcome_yes": y,
                        "actual_score": actual,
                    }
                )
    return pd.DataFrame(rows)


def _parse_poly_strike(group_title: str, question: str) -> Optional[float]:
    for text in (group_title or "", question or ""):
        m = re.search(r"(\d{1,3})\s*\+", text)
        if m:
            return float(m.group(1))
        m2 = re.search(r"at\s+least\s+(\d{1,3})", text, re.IGNORECASE)
        if m2:
            return float(m2.group(1))
    return None


def load_polymarket_resolved_events(jsonl_path: str | Path) -> pd.DataFrame:
    """Load resolved Polymarket RT contracts from `data/polymarket_rt_markets.jsonl`."""
    rows: list[dict] = []
    with open(jsonl_path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            strike = _parse_poly_strike(r.get("group_title", ""), r.get("question", ""))
            if strike is None:
                continue
            close_ts = _parse_iso_ts(r.get("closed_time") or r.get("end_date"))
            if not close_ts:
                continue
            rows.append(
                {
                    "venue": "polymarket",
                    "event_id": str(r["event_id"]),
                    "movie_id": f"poly:{r['event_id']}",
                    "title": normalize_movie_title(r.get("event_title", "")),
                    "ticker": str(r["market_id"]),
                    "strike": strike,
                    "close_ts": int(close_ts),
                    "volume": float(r.get("volume") or 0.0),
                    "outcome_yes": int(r["y"]),
                }
            )
    return pd.DataFrame(rows)


class JonBeckerPolymarketIngestor:
    """DuckDB Parquet ingestor for `Jon-Becker/prediction-market-analysis`.

    Expected directory layout (extracted from `https://s3.jbecker.dev/data.tar.zst`):
      <jb_data_dir>/polymarket/markets/*.parquet
      <jb_data_dir>/polymarket/trades/*.parquet
    """

    def __init__(self, jb_data_dir: str | Path) -> None:
        self.jb_data_dir = Path(jb_data_dir)

    def is_available(self) -> bool:
        return (self.jb_data_dir / "polymarket" / "markets").exists() and (
            self.jb_data_dir / "polymarket" / "trades"
        ).exists()

    def extract_rt_pre_embargo_snapshots(
        self,
        horizons: Iterable[int] = (14, 7, 3, 1),
    ) -> pd.DataFrame:
        """Query Jon-Becker Polymarket Parquet files via DuckDB for RT pre-embargo prices."""
        if not self.is_available():
            raise FileNotFoundError(
                f"Jon-Becker Polymarket Parquet directory not found at {self.jb_data_dir}. "
                "Download and extract data.tar.zst from https://s3.jbecker.dev/data.tar.zst."
            )
        markets_glob = str(self.jb_data_dir / "polymarket" / "markets" / "*.parquet").replace(
            "'", "''"
        )
        trades_glob = str(self.jb_data_dir / "polymarket" / "trades" / "*.parquet").replace(
            "'", "''"
        )
        con = duckdb.connect(":memory:")
        try:
            mkts = con.execute(
                f"""
                SELECT
                    id AS market_id,
                    question,
                    slug,
                    end_date,
                    volume,
                    outcome_prices,
                    clob_token_ids
                FROM read_parquet('{markets_glob}')
                WHERE LOWER(question) LIKE '%rotten tomatoes%'
                """
            ).df()
            if mkts.empty:
                return pd.DataFrame()

            # Join trades strictly before each horizon cutoff
            con.register("rt_mkts", mkts)
            horizon_list = ", ".join(str(int(h)) for h in horizons)
            df = con.execute(
                f"""
                WITH horizons AS (
                    SELECT UNNEST([{horizon_list}]) AS horizon_days
                ),
                rt_trades AS (
                    SELECT
                        t.market_id,
                        CAST(EPOCH(t.timestamp) AS BIGINT) AS trade_ts,
                        CAST(t.price AS DOUBLE) AS price,
                        CAST(t.size AS DOUBLE) AS size
                    FROM read_parquet('{trades_glob}') t
                    SEMI JOIN rt_mkts m ON t.market_id = m.market_id
                )
                SELECT
                    'polymarket' AS venue,
                    m.market_id AS ticker,
                    m.question AS title,
                    h.horizon_days,
                    CAST(EPOCH(CAST(m.end_date AS TIMESTAMP)) AS BIGINT) AS close_ts,
                    MAX(t.trade_ts) AS snapshot_ts,
                    SUM(t.price * t.size) / NULLIF(SUM(t.size), 0) AS mid_price,
                    SUM(t.size) AS volume
                FROM rt_mkts m
                CROSS JOIN horizons h
                JOIN rt_trades t
                  ON t.market_id = m.market_id
                 AND t.trade_ts <= CAST(EPOCH(CAST(m.end_date AS TIMESTAMP)) AS BIGINT) - h.horizon_days * 86400
                 AND t.trade_ts >= CAST(EPOCH(CAST(m.end_date AS TIMESTAMP)) AS BIGINT) - (h.horizon_days + 2) * 86400
                GROUP BY 1, 2, 3, 4, 5
                """
            ).df()
            return df
        finally:
            con.close()
