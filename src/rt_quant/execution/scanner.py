"""Phase 4 Live Paper-Trading Scanner & Logger orchestrator.

Combines:
  1. Automatic settlement check on OPEN orders in `data/paper_ledger.duckdb`
  2. Live Kalshi public API market & orderbook discovery (`kalshi_live.py`)
  3. Concurrent daily candle fetch for `pre_drift_14_7`
  4. Strictly Point-in-Time T-14d YouTube trailer logging (`youtube_trailers.py`)
  5. Embargo-lift timing and implied-score shift tracking
  6. Trained S3 Regime A scoring (`live_s3.py`)
  7. Paper order logging (Taker & Maker quotes, 0.15x Kelly / 3% capped on $1,000 bankroll)
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rt_quant.execution.paper_ledger import (
    DEFAULT_LEDGER_PATH,
    S3_MAX_MOVIE_RISK_PCT,
    SLEEVE_PORT_A,
    SLEEVE_PORT_B,
    SLEEVE_PRIMARY,
    SLEEVE_SHADOW_1STRIKE,
    PaperLedger,
)
from rt_quant.ingestion.kalshi_live import (
    fetch_market_candles,
    fetch_market_status,
    fetch_open_rt_events,
)
from rt_quant.ingestion.rt_live import fetch_rt_review_status
from rt_quant.ingestion.tmdb import TMDBCollector
from rt_quant.ingestion.youtube_trailers import fetch_movie_trailer
from rt_quant.models.live_s3 import DEFAULT_MODEL_CACHE, DEFAULT_STORE_DIR, S3LiveScorer
from rt_quant.models.prior import market_ladder_to_beta


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def run_live_scan(
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    store_dir: str | Path = DEFAULT_STORE_DIR,
    model_cache: str | Path = DEFAULT_MODEL_CACHE,
    dry_run: bool = False,
    settle_only: bool = False,
    skip_youtube: bool = False,
    with_orderbooks: bool = True,
    force_retrain: bool = False,
    enrich_meta: bool = True,
) -> dict[str, Any]:
    """Execute one full live scan cycle and persist results to `paper_ledger.duckdb`."""
    scan_id = f"scan_{uuid.uuid4().hex[:10]}"
    scanned_at = _utc_now_iso()
    today_str = scanned_at[:10]
    now_ts = int(datetime.now(timezone.utc).timestamp())

    with PaperLedger(ledger_path) as ledger:
        # 1. Always check open orders for settlement first
        settled = ledger.settle_open_orders(fetch_market_status)
        if settle_only:
            return {
                "scan_id": scan_id,
                "scanned_at": scanned_at,
                "settled_orders": settled,
                "portfolio": ledger.get_portfolio_summary(),
            }

        # 2. Load/train S3 Regime A pipeline
        scorer = S3LiveScorer(store_dir=store_dir, cache_path=model_cache)
        bundle = scorer.load_or_train(force_retrain=force_retrain)
        bankroll = ledger.current_bankroll("taker")

        # 3. Discover live open Kalshi RT movie events & orderbooks
        events = fetch_open_rt_events(include_tv=False, with_orderbooks=with_orderbooks)

        # 4. Concurrent candle fetch (only active 5-95c strikes) for pre_drift_14_7
        drift_map: dict[str, float] = {}
        start_ts = now_ts - 10 * 86400
        candle_jobs = [
            (ev["series_ticker"], m["ticker"])
            for ev in events
            for m in ev["markets"]
            if 0.05 <= float(m["mid_price"]) <= 0.95
        ]
        if candle_jobs:
            def _fetch_drift(pair: tuple[str, str]) -> tuple[str, float]:
                st, tk = pair
                c = fetch_market_candles(st, tk, start_ts=start_ts, end_ts=now_ts)
                if len(c) >= 2:
                    return tk, round(c[-1]["mid"] - c[0]["mid"], 4)
                return tk, 0.0

            with ThreadPoolExecutor(max_workers=12) as pool:
                for tk, dval in pool.map(_fetch_drift, candle_jobs):
                    drift_map[tk] = dval

        # 5. Concurrent metadata enrichment + YouTube PIT trailer snapshots
        meta_by_event: dict[str, dict[str, Any]] = {}
        if enrich_meta and events:
            collector = TMDBCollector(timeout=5)
            def _fetch_meta(ev: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                try:
                    return ev["event_ticker"], collector.collect_movie(
                        ev["movie_title"], ev.get("release_date") or today_str
                    ) or {}
                except Exception:
                    return ev["event_ticker"], {}

            with ThreadPoolExecutor(max_workers=8) as pool:
                for et, meta in pool.map(_fetch_meta, events):
                    meta_by_event[et] = meta

        # 5b. Concurrent live Rotten Tomatoes review-count gate (fail-closed if checked=False; blocks Regime A if reviews > 0)
        rt_by_event: dict[str, dict[str, Any]] = {}
        if events:
            def _fetch_rt(ev: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                rel = ev.get("release_date") or today_str
                yr = int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else None
                try:
                    info = fetch_rt_review_status(ev["movie_title"], year=yr) or {}
                except Exception:
                    info = {
                        "critic_review_count": 0,
                        "rt_score_live": None,
                        "rt_url": None,
                        "checked": False,
                    }
                return ev["event_ticker"], info

            with ThreadPoolExecutor(max_workers=8) as pool:
                for et, rt_info in pool.map(_fetch_rt, events):
                    rt_by_event[et] = rt_info

        # Check which events already have a YouTube PIT snapshot today
        existing_yt_today = {
            r[0]
            for r in ledger.con.execute(
                "SELECT DISTINCT event_ticker FROM youtube_pit_snapshots WHERE LEFT(scanned_at, 10) = ?",
                [today_str],
            ).fetchall()
        }
        youtube_logged: list[dict[str, Any]] = []
        if not skip_youtube and events:
            yt_targets = [ev for ev in events if ev["event_ticker"] not in existing_yt_today]
            def _fetch_yt(ev: dict[str, Any]) -> dict[str, Any] | None:
                try:
                    yt = fetch_movie_trailer(
                        movie_id=f"live:{ev['event_ticker']}",
                        title=ev["movie_title"],
                        release_date=ev.get("release_date"),
                        fetch_ryd=False,
                    )
                    return {
                        **yt,
                        "scanned_at": scanned_at,
                        "event_ticker": ev["event_ticker"],
                        "movie_title": ev["movie_title"],
                        "days_to_release": ev.get("days_to_close"),
                    }
                except Exception:
                    return None

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_fetch_yt, ev) for ev in yt_targets]
                for f in as_completed(futs):
                    rec = f.result()
                    if rec:
                        if not dry_run:
                            ledger.log_youtube_snapshot(rec)
                        youtube_logged.append(rec)

        # 6. Single batch EB feature computation + S3 scoring
        frow_by_event = scorer.build_live_features_batch(events, meta_by_event=meta_by_event)

        all_snapshot_rows: list[dict[str, Any]] = []
        orders_logged: list[dict[str, Any]] = []
        scored_events: list[dict[str, Any]] = []

        for ev in events:
            ev_ticker = ev["event_ticker"]
            markets = ev["markets"]
            ladder = [(float(m["strike"]), float(m["mid_price"])) for m in markets]
            mkt_mean = round(market_ladder_to_beta(ladder).mean_score, 2) if ladder else None
            rt_info = rt_by_event.get(ev_ticker) or {}
            rt_checked = bool(rt_info.get("checked", False))
            meta_ev = meta_by_event.get(ev_ticker) or {}
            is_fest = int(meta_ev.get("is_festival_premiere", 0) or 0)
            rt_cnt = int(rt_info.get("critic_review_count", 0) or 0)
            rt_score = rt_info.get("rt_score_live")

            emb_info = ledger.upsert_embargo_event(
                event_ticker=ev_ticker,
                movie_title=ev["movie_title"],
                release_date=ev.get("release_date"),
                close_ts=ev.get("close_ts"),
                days_to_close=ev.get("days_to_close"),
                implied_mean=mkt_mean,
                scanned_at=scanned_at,
                critic_review_count=rt_cnt,
                rt_score_live=rt_score,
                is_festival_premiere=is_fest,
                rt_url=rt_info.get("rt_url"),
                rt_checked=rt_checked,
            )

            # Fail-closed guard: never authorize Regime A if RT lookup failed (`checked=False`)
            if not rt_checked:
                emb_info["embargo_status"] = "RT_UNVERIFIED"

            scored = scorer.score_event(
                ev,
                bankroll=bankroll,
                drift_by_ticker=drift_map,
                embargo_status=emb_info["embargo_status"],
                enrich_meta=False,
                precomputed_frow=frow_by_event.get(ev_ticker),
            )
            scored_events.append(scored)

            for srow in scored["strikes"]:
                all_snapshot_rows.append({"scan_id": scan_id, "scanned_at": scanned_at, **srow})

            # Frozen prospective paper portfolios: ONLY trade when RT verified AND PRE_EMBARGO_WINDOW
            if rt_checked and emb_info["embargo_status"] == "PRE_EMBARGO_WINDOW" and not dry_run:
                # 1) Primary Sleeve: S3_PURE_2STRIKE (2-Strike Budget-Neutral Split, <= 3% cap, auto-fallback to 1)
                eligible_list = [s for s in scored["strikes"] if s.get("s3_eligible")]
                if eligible_list:
                    ids_2x = ledger.place_ladder_orders(
                        {
                            "created_at": scanned_at,
                            "scan_id": scan_id,
                            "event_ticker": ev_ticker,
                            "series_ticker": ev["series_ticker"],
                            "movie_title": ev["movie_title"],
                            "release_date": ev.get("release_date"),
                            "close_ts": ev.get("close_ts"),
                            "days_to_close": ev.get("days_to_close"),
                            "embargo_status": emb_info["embargo_status"],
                        },
                        eligible_list,
                        max_strikes=2,
                        sleeve_id=SLEEVE_PRIMARY,
                    )
                    for oid in ids_2x:
                        orders_logged.append({"order_id": oid, "sleeve_id": SLEEVE_PRIMARY, **eligible_list[0]})

                # 2) Shadow Sleeve: S3_PURE_1STRIKE (max 1 best-EV strike per movie, <= 3% cap)
                best = scored["best_order"]
                if best is not None:
                    oid_1x = ledger.place_paper_order(
                        {
                            "created_at": scanned_at,
                            "scan_id": scan_id,
                            "event_ticker": ev_ticker,
                            "series_ticker": ev["series_ticker"],
                            "movie_title": ev["movie_title"],
                            "release_date": ev.get("release_date"),
                            "close_ts": ev.get("close_ts"),
                            "days_to_close": ev.get("days_to_close"),
                            "ticker": best["ticker"],
                            "strike": best["strike"],
                            "side": best["best_side"],
                            "model_prob": best["model_prob_side"],
                            "market_mid_side": best["market_mid_side"],
                            "taker_price": best["taker_cost"],
                            "maker_price": best["maker_cost"],
                            "spread": best["spread"],
                            "yes_bid_depth": best.get("yes_bid_depth"),
                            "yes_ask_depth": best.get("yes_ask_depth"),
                            "available_depth": best.get("available_depth"),
                            "embargo_status": best["embargo_status"],
                            "sleeve_id": SLEEVE_SHADOW_1STRIKE,
                        }
                    )
                    if oid_1x:
                        orders_logged.append({"order_id": oid_1x, "sleeve_id": SLEEVE_SHADOW_1STRIKE, **best})

                # 3) Prospective Portfolio A: PORT_A_FILTERED_NO (Simple filtered BUY NO, 35-92c, spread<=6c, closest-to-50c, 3% flat cap)
                port_a = scored.get("port_a_order")
                if port_a is not None:
                    oid_pa = ledger.place_paper_order(
                        {
                            "created_at": scanned_at,
                            "scan_id": scan_id,
                            "event_ticker": ev_ticker,
                            "series_ticker": ev["series_ticker"],
                            "movie_title": ev["movie_title"],
                            "release_date": ev.get("release_date"),
                            "close_ts": ev.get("close_ts"),
                            "days_to_close": ev.get("days_to_close"),
                            "ticker": port_a["ticker"],
                            "strike": port_a["strike"],
                            "side": "NO",
                            "model_prob": port_a["model_prob_side"],
                            "market_mid_side": port_a["market_mid_side"],
                            "taker_price": port_a["taker_cost"],
                            "maker_price": port_a["maker_cost"],
                            "spread": port_a["spread"],
                            "yes_bid_depth": port_a.get("yes_bid_depth"),
                            "yes_ask_depth": port_a.get("yes_ask_depth"),
                            "available_depth": port_a.get("available_depth"),
                            "embargo_status": emb_info["embargo_status"],
                            "sleeve_id": SLEEVE_PORT_A,
                            "flat_stake_frac": S3_MAX_MOVIE_RISK_PCT,
                        }
                    )
                    if oid_pa:
                        orders_logged.append({"order_id": oid_pa, "sleeve_id": SLEEVE_PORT_A, **port_a})

                # 4) Prospective Portfolio B: PORT_B_MARKET_CAL (Market-Only M2 logistic calibration, 35-92c, spread<=6c, min_edge>=3c, 0.15x Kelly / 3% cap)
                port_b = scored.get("best_m2_order")
                if port_b is not None:
                    oid_pb = ledger.place_paper_order(
                        {
                            "created_at": scanned_at,
                            "scan_id": scan_id,
                            "event_ticker": ev_ticker,
                            "series_ticker": ev["series_ticker"],
                            "movie_title": ev["movie_title"],
                            "release_date": ev.get("release_date"),
                            "close_ts": ev.get("close_ts"),
                            "days_to_close": ev.get("days_to_close"),
                            "ticker": port_b["ticker"],
                            "strike": port_b["strike"],
                            "side": port_b["best_side"],
                            "model_prob": port_b["model_prob_side"],
                            "market_mid_side": port_b["market_mid_side"],
                            "taker_price": port_b["taker_cost"],
                            "maker_price": port_b["maker_cost"],
                            "spread": port_b["spread"],
                            "yes_bid_depth": port_b.get("yes_bid_depth"),
                            "yes_ask_depth": port_b.get("yes_ask_depth"),
                            "available_depth": port_b.get("available_depth"),
                            "embargo_status": emb_info["embargo_status"],
                            "sleeve_id": SLEEVE_PORT_B,
                        }
                    )
                    if oid_pb:
                        orders_logged.append({"order_id": oid_pb, "sleeve_id": SLEEVE_PORT_B, **port_b})

        n_signals = sum(1 for e in scored_events if e["best_order"] is not None)
        if not dry_run:
            ledger.log_market_snapshots(all_snapshot_rows)
            ledger.record_scan_run(
                scan_id=scan_id,
                scanned_at=scanned_at,
                n_events=len(events),
                n_markets=len(all_snapshot_rows),
                n_signals=n_signals,
                n_orders_logged=len(orders_logged),
                notes=f"S3 theta={[round(x, 3) for x in bundle.theta]}",
            )

        return {
            "scan_id": scan_id,
            "scanned_at": scanned_at,
            "dry_run": dry_run,
            "n_events": len(events),
            "n_markets": len(all_snapshot_rows),
            "n_signals": n_signals,
            "n_orders_logged": len(orders_logged),
            "settled_orders": settled,
            "orders_logged": orders_logged,
            "youtube_snapshots": len(youtube_logged),
            "model_info": {
                "trained_at": bundle.trained_at,
                "n_train_movies": bundle.n_train_movies,
                "n_cal_contracts": bundle.n_cal_contracts,
                "theta": [round(x, 4) for x in bundle.theta],
                "theta_m2": [round(x, 4) for x in getattr(bundle, "theta_m2", (-0.15, 1.0))],
                "cal_source": getattr(bundle, "cal_source", "oos_parquet"),
            },
            "portfolio": ledger.get_portfolio_summary(),
            "sleeves": {
                SLEEVE_PRIMARY: ledger.get_portfolio_summary(SLEEVE_PRIMARY),
                SLEEVE_SHADOW_1STRIKE: ledger.get_portfolio_summary(SLEEVE_SHADOW_1STRIKE),
                SLEEVE_PORT_A: ledger.get_portfolio_summary(SLEEVE_PORT_A),
                SLEEVE_PORT_B: ledger.get_portfolio_summary(SLEEVE_PORT_B),
            },
        }
