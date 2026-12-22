"""Live public Kalshi API v2 client for upcoming Rotten Tomatoes markets and orderbooks.

Uses only unauthenticated public endpoints on https://api.elections.kalshi.com/trade-api/v2:
  - GET /series?category=Entertainment
  - GET /events?status=open&series_ticker=...&with_nested_markets=true
  - GET /markets/{ticker}
  - GET /markets/{ticker}/orderbook
  - GET /series/{series_ticker}/markets/{ticker}/candlesticks
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Optional

from rt_quant.ingestion.tmdb import normalize_movie_title

KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) RTQuantPaperScanner/1.0",
    "Accept": "application/json",
}

# TV-series tickers on Kalshi RT typically start with KXRTTV or include "Season"
_TV_RE = re.compile(r"(\bseason\s+\d+|\bs\d+\s+rt\b|^kxrttv)", re.IGNORECASE)


def _get_json(path: str, params: Optional[dict[str, Any]] = None, timeout: int = 12) -> dict[str, Any]:
    url = f"{KALSHI_BASE_URL}/{path.lstrip('/')}"
    if params:
        qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None and v != ""})
        if qs:
            url = f"{url}?{qs}"
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_prob(market: dict[str, Any], dollar_key: str, cent_key: str) -> Optional[float]:
    """Parse Kalshi v2 probability from either *_dollars string or integer cents."""
    val = market.get(dollar_key)
    if val is not None and str(val) != "":
        try:
            f = float(val)
            return max(0.0, min(1.0, f))
        except (TypeError, ValueError):
            pass
    cval = market.get(cent_key)
    if cval is not None and str(cval) != "":
        try:
            f = float(cval)
            return max(0.0, min(1.0, f / 100.0 if f > 1.0 else f))
        except (TypeError, ValueError):
            pass
    return None


def _parse_iso_ts(val: Optional[str]) -> Optional[int]:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        return None


def parse_strike_from_market(market: dict[str, Any]) -> Optional[float]:
    """Extract numeric Rotten Tomatoes threshold K (0..100) from Kalshi market fields."""
    floor = market.get("floor_strike")
    if floor is not None:
        try:
            return float(floor)
        except (TypeError, ValueError):
            pass

    ticker = str(market.get("ticker") or "")
    m = re.search(r"-(\d{2,3})$", ticker)
    if m:
        val = float(m.group(1))
        if 5.0 <= val <= 100.0:
            return val

    for field in ("yes_sub_title", "subtitle", "title"):
        txt = str(market.get(field) or "")
        m2 = re.search(r"(?:above|over|at\s+least|>=?)\s*(\d{2,3})", txt, re.IGNORECASE)
        if m2:
            val = float(m2.group(1))
            if 5.0 <= val <= 100.0:
                return val
    return None


def is_rt_movie_series(series: dict[str, Any], include_tv: bool = False) -> bool:
    """Return True if a Kalshi Entertainment series is a Rotten Tomatoes film score market."""
    ticker = str(series.get("ticker") or "")
    title = str(series.get("title") or "")
    combined = f"{ticker} {title}"
    t_up = ticker.upper()

    is_rt = (
        t_up.startswith("KXRT")
        or (t_up.startswith("RT") and "rotten" in title.lower())
        or "rotten tomatoes" in title.lower()
    )
    if not is_rt:
        return False
    if not include_tv and _TV_RE.search(combined):
        return False
    return True


def fetch_rt_series(include_tv: bool = False) -> list[dict[str, Any]]:
    """Fetch all Rotten Tomatoes series tickers from Kalshi's Entertainment category."""
    data = _get_json("series", params={"category": "Entertainment"}, timeout=15)
    series_list = data.get("series") or []
    return [s for s in series_list if is_rt_movie_series(s, include_tv=include_tv)]


def fetch_market_orderbook(ticker: str, depth: int = 5) -> dict[str, Any]:
    """Fetch live orderbook for a single Kalshi market ticker."""
    try:
        data = _get_json(f"markets/{ticker}/orderbook", params={"depth": depth}, timeout=10)
    except Exception:
        return {
            "yes_bid": None,
            "yes_ask": None,
            "yes_bid_depth": 0,
            "yes_ask_depth": 0,
            "yes_levels": [],
            "no_levels": [],
        }

    ob = data.get("orderbook_fp") or data.get("orderbook") or {}
    yes_raw = ob.get("yes_dollars") or ob.get("yes") or []
    no_raw = ob.get("no_dollars") or ob.get("no") or []

    def _norm_levels(raw: list[Any]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for lvl in raw:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            try:
                p = float(lvl[0])
                qty = float(lvl[1])
                if p > 1.0:
                    p = p / 100.0
                if 0.0 < p < 1.0 and qty > 0:
                    out.append((round(p, 4), qty))
            except (TypeError, ValueError):
                continue
        out.sort(key=lambda x: x[0], reverse=True)
        return out

    yes_levels = _norm_levels(yes_raw)
    no_levels = _norm_levels(no_raw)

    best_yes_bid = yes_levels[0][0] if yes_levels else None
    best_no_bid = no_levels[0][0] if no_levels else None
    best_yes_ask = round(1.0 - best_no_bid, 4) if best_no_bid is not None else None

    yes_bid_depth = int(yes_levels[0][1]) if yes_levels else 0
    yes_ask_depth = int(no_levels[0][1]) if no_levels else 0

    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "yes_bid": best_yes_bid,
        "yes_ask": best_yes_ask,
        "yes_bid_depth": yes_bid_depth,
        "yes_ask_depth": yes_ask_depth,
        "yes_levels": yes_levels[:5],
        "no_levels": no_levels[:5],
    }


def fetch_market_status(ticker: str) -> dict[str, Any]:
    """Fetch current market settlement status and result for a ticker."""
    data = _get_json(f"markets/{ticker}", timeout=10)
    m = data.get("market") or data
    result_raw = str(m.get("result") or "").strip().lower()
    outcome_yes: Optional[int] = None
    if result_raw == "yes":
        outcome_yes = 1
    elif result_raw == "no":
        outcome_yes = 0

    exp_val = m.get("expiration_value")
    actual_score: Optional[float] = None
    if exp_val is not None and str(exp_val) != "":
        try:
            actual_score = float(exp_val)
        except (TypeError, ValueError):
            pass

    return {
        "ticker": ticker,
        "status": str(m.get("status") or "").lower(),
        "settled_at": m.get("settlement_ts") or m.get("settlement_time"),
        "result": result_raw,
        "outcome_yes": outcome_yes,
        "actual_score": actual_score,
        "yes_bid": _parse_prob(m, "yes_bid_dollars", "yes_bid"),
        "yes_ask": _parse_prob(m, "yes_ask_dollars", "yes_ask"),
        "last_price": _parse_prob(m, "last_price_dollars", "last_price"),
    }


def fetch_market_candles(
    series_ticker: str,
    ticker: str,
    start_ts: int,
    end_ts: int,
    period_interval: int = 1440,
) -> list[dict[str, Any]]:
    """Fetch daily candlesticks for a live Kalshi market to compute price drift."""
    try:
        data = _get_json(
            f"series/{series_ticker}/markets/{ticker}/candlesticks",
            params={
                "start_ts": int(start_ts),
                "end_ts": int(end_ts),
                "period_interval": int(period_interval),
            },
            timeout=10,
        )
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for c in data.get("candlesticks") or []:
        ts = c.get("end_period_ts")
        price = c.get("price") or {}
        yb = c.get("yes_bid") or {}
        ya = c.get("yes_ask") or {}

        def _f(d: dict, k1: str, k2: str) -> Optional[float]:
            v = d.get(k1)
            if v is not None and str(v) != "":
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
            v2 = d.get(k2)
            if v2 is not None and str(v2) != "":
                try:
                    fv = float(v2)
                    return fv / 100.0 if fv > 1.0 else fv
                except (TypeError, ValueError):
                    pass
            return None

        close_p = _f(price, "close_dollars", "close")
        bid_p = _f(yb, "close_dollars", "close")
        ask_p = _f(ya, "close_dollars", "close")
        mid = close_p
        if mid is None and bid_p is not None and ask_p is not None:
            mid = 0.5 * (bid_p + ask_p)
        if ts is not None and mid is not None:
            out.append(
                {
                    "ts": int(ts),
                    "mid": round(mid, 4),
                    "bid": bid_p,
                    "ask": ask_p,
                    "volume": float(c.get("volume_fp") or c.get("volume") or 0.0),
                }
            )
    out.sort(key=lambda x: x["ts"])
    return out


def _clean_live_title(raw_title: str) -> str:
    t = re.sub(r"\s*[\u00b7:|–—-]\s*Rotten Tomatoes score.*$", "", raw_title, flags=re.IGNORECASE)
    return normalize_movie_title(t)


def fetch_open_rt_events(
    include_tv: bool = False,
    with_orderbooks: bool = True,
    max_workers: int = 10,
    scan_legacy_series: bool = False,
) -> list[dict[str, Any]]:
    """Discover all currently open Kalshi Rotten Tomatoes movie events and their strike markets.

    All current Kalshi Rotten Tomatoes movie markets live under the umbrella `KXRT` series.
    Set `scan_legacy_series=True` to also scan historical per-movie series tickers.
    """
    series_tickers: list[str] = ["KXRT"]
    if scan_legacy_series:
        series_list = fetch_rt_series(include_tv=include_tv)
        seen_st: set[str] = {"KXRT"}
        for s in series_list:
            st = str(s.get("ticker") or "")
            if st and st not in seen_st:
                seen_st.add(st)
                series_tickers.append(st)

    def _fetch_series_events(st: str) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(5):
            try:
                resp = _get_json(
                    "events",
                    params={
                        "status": "open",
                        "series_ticker": st,
                        "with_nested_markets": "true",
                        "limit": 50,
                        "cursor": cursor or None,
                    },
                    timeout=12,
                )
                collected.extend(resp.get("events") or [])
                cursor = str(resp.get("cursor") or "")
                if not cursor:
                    break
            except Exception:
                break
        return collected

    raw_events: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_series_events, st) for st in series_tickers]
        for f in as_completed(futs):
            try:
                raw_events.extend(f.result())
            except Exception:
                pass

    # Deduplicate by event_ticker and parse markets
    now_ts = int(datetime.now(timezone.utc).timestamp())
    events_by_id: dict[str, dict[str, Any]] = {}
    all_market_tickers: list[str] = []

    for ev in raw_events:
        ev_ticker = str(ev.get("event_ticker") or "")
        if not ev_ticker or ev_ticker in events_by_id:
            continue
        series_ticker = str(ev.get("series_ticker") or "")
        raw_title = str(ev.get("title") or ev_ticker)
        if not include_tv and _TV_RE.search(f"{series_ticker} {raw_title}"):
            continue
        movie_title = _clean_live_title(raw_title)

        parsed_markets: list[dict[str, Any]] = []
        for m in ev.get("markets") or []:
            status = str(m.get("status") or "").lower()
            if status not in ("active", "open", "initialized"):
                continue
            strike_type = str(m.get("strike_type") or "greater").lower()
            if strike_type and strike_type != "greater":
                continue
            strike = parse_strike_from_market(m)
            if strike is None:
                continue
            ticker = str(m.get("ticker") or "")
            yb = _parse_prob(m, "yes_bid_dollars", "yes_bid")
            ya = _parse_prob(m, "yes_ask_dollars", "yes_ask")
            lp = _parse_prob(m, "last_price_dollars", "last_price")
            if yb is not None and ya is not None:
                mid = round(0.5 * (yb + ya), 4)
            elif lp is not None:
                mid = lp
            elif yb is not None:
                mid = yb
            elif ya is not None:
                mid = ya
            else:
                continue

            close_ts = _parse_iso_ts(m.get("close_time") or m.get("expected_expiration_time"))
            vol = float(m.get("volume_fp") or m.get("volume") or 0.0)
            oi = float(m.get("open_interest_fp") or m.get("open_interest") or 0.0)
            parsed_markets.append(
                {
                    "ticker": ticker,
                    "strike": float(strike),
                    "yes_bid": yb if yb is not None else max(0.01, round(mid - 0.02, 4)),
                    "yes_ask": ya if ya is not None else min(0.99, round(mid + 0.02, 4)),
                    "mid_price": float(mid),
                    "spread": round(
                        (ya if ya is not None else min(0.99, mid + 0.02))
                        - (yb if yb is not None else max(0.01, mid - 0.02)),
                        4,
                    ),
                    "volume": vol,
                    "open_interest": oi,
                    "close_ts": close_ts,
                    "status": status,
                    "yes_bid_depth": 0,
                    "yes_ask_depth": 0,
                }
            )
            all_market_tickers.append(ticker)

        if not parsed_markets:
            continue
        parsed_markets.sort(key=lambda x: x["strike"])

        close_candidates = [m["close_ts"] for m in parsed_markets if m["close_ts"]]
        close_ts = min(close_candidates) if close_candidates else None
        days_to_close = round((close_ts - now_ts) / 86400.0, 2) if close_ts else None
        release_date = (
            datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            if close_ts
            else None
        )

        events_by_id[ev_ticker] = {
            "event_ticker": ev_ticker,
            "series_ticker": series_ticker,
            "raw_title": raw_title,
            "movie_title": movie_title,
            "close_ts": close_ts,
            "release_date": release_date,
            "days_to_close": days_to_close,
            "markets": parsed_markets,
        }

    # Optionally hydrate live orderbook depths concurrently (active 5-95c strikes only)
    active_ob_tickers = [
        m["ticker"]
        for ev in events_by_id.values()
        for m in ev["markets"]
        if 0.05 <= float(m["mid_price"]) <= 0.95
    ]
    if with_orderbooks and active_ob_tickers:
        ob_map: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(fetch_market_orderbook, t): t for t in active_ob_tickers}
            for f in as_completed(futs):
                t = futs[f]
                try:
                    ob_map[t] = f.result()
                except Exception:
                    pass

        for ev in events_by_id.values():
            for m in ev["markets"]:
                ob = ob_map.get(m["ticker"])
                if not ob:
                    continue
                if ob["yes_bid"] is None or ob["yes_ask"] is None or ob["yes_bid"] >= ob["yes_ask"]:
                    m.update(yes_bid_depth=0, yes_ask_depth=0)
                    continue
                m.update(yes_bid=ob["yes_bid"], yes_ask=ob["yes_ask"])
                m["mid_price"] = round(0.5 * (m["yes_bid"] + m["yes_ask"]), 4)
                m["spread"] = round(max(0.0, m["yes_ask"] - m["yes_bid"]), 4)
                m["yes_bid_depth"] = ob["yes_bid_depth"]
                m["yes_ask_depth"] = ob["yes_ask_depth"]

    result = list(events_by_id.values())
    result.sort(key=lambda e: (e["close_ts"] is None, e["close_ts"] or 0, e["movie_title"]))
    return result
