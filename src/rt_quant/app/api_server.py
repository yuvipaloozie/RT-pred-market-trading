"""Lightweight zero-dependency HTTP JSON API serving PaperLedger and PIT historical trades.

Endpoints:
  GET  /api/health
  GET  /api/overview
  GET  /api/paper-orders
  GET  /api/historical-trades
  GET  /api/candles?event_id=<EVENT>&ticker=<TICKER>
  POST /api/scan
  POST /api/settle
"""

from __future__ import annotations

import json
import math
import threading
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

from rt_quant.execution.paper_ledger import DEFAULT_LEDGER_PATH, PaperLedger
from rt_quant.execution.scanner import run_live_scan

ROOT = Path(__file__).resolve().parents[3]
PIT_DIR = ROOT / "data" / "pit_store"
CANDLES_PATH = ROOT / "data" / "kalshi_rt_candles.jsonl"
LEDGER_PATH = ROOT / DEFAULT_LEDGER_PATH

_SCAN_LOCK = threading.Lock()
_CANDLE_INDEX: Optional[dict[str, list[dict[str, Any]]]] = None
_CANDLE_LOCK = threading.Lock()


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if hasattr(v, "item"):
        try:
            return _clean_val(v.item())
        except Exception:
            pass
    return v


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    recs = df.to_dict(orient="records")
    return [{k: _clean_val(v) for k, v in r.items()} for r in recs]


def _load_candle_index() -> dict[str, list[dict[str, Any]]]:
    """Load and index kalshi_rt_candles.jsonl by event_ticker once in memory."""
    global _CANDLE_INDEX
    if _CANDLE_INDEX is not None:
        return _CANDLE_INDEX
    with _CANDLE_LOCK:
        if _CANDLE_INDEX is not None:
            return _CANDLE_INDEX
        idx: dict[str, list[dict[str, Any]]] = {}
        if CANDLES_PATH.exists():
            with open(CANDLES_PATH, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    ev = str(rec.get("event_ticker") or "")
                    if not ev:
                        continue
                    idx.setdefault(ev, []).append(rec)
        _CANDLE_INDEX = idx
        return idx


def _build_overview() -> dict[str, Any]:
    with PaperLedger(LEDGER_PATH) as ledger:
        portfolio = ledger.get_portfolio_summary("S3_PURE_2STRIKE")
        sleeves = {
            "S3_PURE_2STRIKE": portfolio,
            "S3_PURE_1STRIKE": ledger.get_portfolio_summary("S3_PURE_1STRIKE"),
        }
        last_scan = portfolio.get("last_scan")
        last_nonempty = ledger.con.execute(
            "SELECT scan_id FROM scan_runs WHERE n_events > 0 ORDER BY scanned_at DESC LIMIT 1"
        ).fetchone()
        scan_id = last_nonempty[0] if last_nonempty else (last_scan["scan_id"] if last_scan else None)

        snaps_df = (
            ledger.con.execute(
                "SELECT * FROM live_market_snapshots WHERE scan_id = ? ORDER BY days_to_close ASC, event_ticker ASC, strike ASC",
                [scan_id],
            ).df()
            if scan_id
            else pd.DataFrame()
        )
        embargo_df = ledger.con.execute("SELECT * FROM embargo_events").df()
        yt_df = ledger.con.execute(
            """
            SELECT * FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY event_ticker ORDER BY scanned_at DESC) AS rn
                FROM youtube_pit_snapshots
            ) WHERE rn = 1
            """
        ).df()
        orders_df = ledger.con.execute(
            """
            SELECT *, COALESCE(sleeve_id, 'S3_PURE_2STRIKE') AS sleeve_id
            FROM paper_orders
            WHERE status != 'VOID'
              AND COALESCE(sleeve_id, 'S3_PURE_2STRIKE') IN ('S3_PURE_2STRIKE', 'S3_PURE_1STRIKE')
            ORDER BY created_at DESC
            """
        ).df()
        scans_df = ledger.con.execute("SELECT * FROM scan_runs ORDER BY scanned_at DESC LIMIT 20").df()

    emb_map = {str(r["event_ticker"]): r for r in _df_to_records(embargo_df)}
    yt_map = {str(r["event_ticker"]): r for r in _df_to_records(yt_df)}
    order_by_event = {str(r["event_ticker"]): r for r in _df_to_records(orders_df)}

    upcoming_events: list[dict[str, Any]] = []
    if not snaps_df.empty:
        for ev_ticker, grp in snaps_df.groupby("event_ticker", sort=False):
            ev_key = str(ev_ticker)
            strikes = _df_to_records(grp)
            first = strikes[0]
            eligible_strikes = [s for s in strikes if s.get("s3_eligible")]
            best_sig = (
                max(
                    eligible_strikes,
                    key=lambda s: (s.get("taker_edge") or -9.0) / max((s.get("taker_cost") or 0.5) + (s.get("taker_fee") or 0.0), 0.01),
                )
                if eligible_strikes
                else None
            )
            emb = emb_map.get(ev_key) or {}
            yt = yt_map.get(ev_key)
            p_ens = first.get("p_ens_mean")
            mkt_m = first.get("mkt_implied_mean")
            upcoming_events.append(
                {
                    "event_ticker": ev_key,
                    "series_ticker": first.get("series_ticker"),
                    "movie_title": first.get("movie_title"),
                    "release_date": first.get("release_date"),
                    "close_ts": first.get("close_ts"),
                    "days_to_close": first.get("days_to_close"),
                    "embargo_status": emb.get("embargo_status") or first.get("embargo_status"),
                    "critic_review_count": int(emb.get("critic_review_count") or 0),
                    "rt_score_live": emb.get("rt_score_live"),
                    "is_festival_premiere": int(emb.get("is_festival_premiere") or 0),
                    "rt_url": emb.get("rt_url"),
                    "implied_shift_pts": emb.get("implied_shift_pts", 0.0),
                    "initial_implied_mean": emb.get("initial_implied_mean"),
                    "p_ens_mean": p_ens,
                    "p_ens_std": first.get("p_ens_std"),
                    "mkt_implied_mean": mkt_m,
                    "model_vs_mkt_pts": round(p_ens - mkt_m, 2) if (p_ens is not None and mkt_m is not None) else None,
                    "n_strikes": len(strikes),
                    "total_volume": round(sum(float(s.get("volume") or 0.0) for s in strikes), 1),
                    "best_signal": best_sig,
                    "paper_order": order_by_event.get(ev_key),
                    "youtube": yt,
                    "strikes": strikes,
                }
            )
        upcoming_events.sort(
            key=lambda e: (
                e["days_to_close"] is None,
                e["days_to_close"] if e["days_to_close"] is not None else 9999,
            )
        )

    # Historical S3 OOS summary from pit_store (primary: Phase 3 S3 T-14d 35-92c)
    hist_summary: dict[str, Any] = {}
    kt_path = PIT_DIR / "s3_t14_trades.parquet"
    if not kt_path.exists():
        kt_path = PIT_DIR / "kelly_trades_taker.parquet"
    if kt_path.exists():
        con = duckdb.connect()
        kt_df = con.execute(f"SELECT * FROM read_parquet('{str(kt_path).replace(chr(39), chr(39)*2)}') ORDER BY close_ts ASC").df()
        con.close()
        if not kt_df.empty:
            hist_summary = {
                "n_trades": int(len(kt_df)),
                "win_rate": round(float(kt_df["win"].mean()), 4),
                "avg_roi_pct": round(float(kt_df["realized_roi"].mean() * 100.0), 2),
                "total_pnl_usd": round(float(kt_df["pnl_usd"].sum()), 2),
                "max_drawdown_pct": round(float(kt_df["drawdown"].max() * 100.0), 2),
                "entry_horizon_days": int(kt_df["entry_horizon_days"].iloc[0]) if "entry_horizon_days" in kt_df.columns else 7,
                "equity_curve": [
                    {
                        "idx": i + 1,
                        "date": datetime.fromtimestamp(int(r["close_ts"]), tz=timezone.utc).strftime("%Y-%m-%d"),
                        "title": str(r["title"]),
                        "bankroll": round(float(r["bankroll_after"]), 2),
                        "pnl": round(float(r["pnl_usd"]), 2),
                        "win": int(r["win"]),
                    }
                    for i, (_, r) in enumerate(kt_df.iterrows())
                ],
            }

    return {
        "portfolio": portfolio,
        "sleeves": sleeves,
        "upcoming_events": upcoming_events,
        "paper_orders": _df_to_records(orders_df),
        "recent_scans": _df_to_records(scans_df),
        "historical_summary": hist_summary,
    }


def _build_historical_trades() -> dict[str, Any]:
    kt_path = PIT_DIR / "s3_t14_trades.parquet"
    default_horizon = 14
    if not kt_path.exists():
        kt_path = PIT_DIR / "kelly_trades_taker.parquet"
        default_horizon = 7
    oos_path = PIT_DIR / "oos_contracts.parquet"
    movies_path = PIT_DIR / "movies.parquet"
    snaps_path = PIT_DIR / "market_snapshots.parquet"
    if not kt_path.exists():
        return {"trades": [], "summary": {}}

    con = duckdb.connect()
    kt = con.execute(f"SELECT * FROM read_parquet('{str(kt_path).replace(chr(39), chr(39)*2)}') ORDER BY close_ts DESC").df()
    oos = (
        con.execute(f"SELECT * FROM read_parquet('{str(oos_path).replace(chr(39), chr(39)*2)}')").df()
        if oos_path.exists()
        else pd.DataFrame()
    )
    movies = (
        con.execute(f"SELECT movie_id, director, studio, primary_genre, release_date, final_rt_score FROM read_parquet('{str(movies_path).replace(chr(39), chr(39)*2)}')").df()
        if movies_path.exists()
        else pd.DataFrame()
    )
    snaps = (
        con.execute(f"SELECT event_id, strike, horizon_days, mid_price, ticker FROM read_parquet('{str(snaps_path).replace(chr(39), chr(39)*2)}') WHERE venue = 'kalshi'").df()
        if snaps_path.exists()
        else pd.DataFrame()
    )
    con.close()

    oos_lookup: dict[tuple[str, float], dict[str, Any]] = {}
    if not oos.empty:
        for _, r in oos.iterrows():
            oos_lookup[(str(r["event_id"]), float(r["strike"]))] = {
                "movie_id": str(r["movie_id"]),
                "ticker": str(r["ticker"]),
                "release_date": str(r["release_date"]),
                "actual_score": _clean_val(r["actual_score"]),
                "spread": _clean_val(r.get("spread")),
                "pre_drift_14_7": _clean_val(r.get("pre_drift_14_7")),
                "yes_bid": _clean_val(r.get("yes_bid")),
                "yes_ask": _clean_val(r.get("yes_ask")),
            }

    mov_lookup: dict[str, dict[str, Any]] = {}
    if not movies.empty:
        for _, r in movies.iterrows():
            mov_lookup[str(r["movie_id"])] = {
                "director": _clean_val(r["director"]),
                "studio": _clean_val(r["studio"]),
                "primary_genre": _clean_val(r["primary_genre"]),
                "release_date": _clean_val(r["release_date"]),
                "final_rt_score": _clean_val(r["final_rt_score"]),
            }

    # Horizon price snapshots per (event_id, strike)
    horizon_map: dict[tuple[str, float], dict[str, Any]] = {}
    if not snaps.empty:
        for (ev_id, st), grp in snaps.groupby(["event_id", "strike"]):
            hdict: dict[str, Any] = {}
            for _, r in grp.iterrows():
                hdict[f"t{int(r['horizon_days'])}"] = round(float(r["mid_price"]), 4)
                hdict["ticker"] = str(r["ticker"])
            horizon_map[(str(ev_id), float(st))] = hdict

    candle_idx = _load_candle_index()
    trades_out: list[dict[str, Any]] = []
    for _, r in kt.iterrows():
        ev_id = str(r["event_id"])
        strike = float(r["strike"])
        oos_info = oos_lookup.get((ev_id, strike), {})
        mid_id = oos_info.get("movie_id") or f"kalshi:{ev_id}"
        mov_info = mov_lookup.get(mid_id, {})
        h_info = horizon_map.get((ev_id, strike), {})
        close_ts = int(r["close_ts"])
        ticker = oos_info.get("ticker") or h_info.get("ticker") or ""

        trades_out.append(
            {
                "event_id": ev_id,
                "movie_id": mid_id,
                "ticker": ticker,
                "title": str(r["title"]),
                "release_date": oos_info.get("release_date")
                or mov_info.get("release_date")
                or datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%Y-%m-%d"),
                "close_ts": close_ts,
                "director": mov_info.get("director") or "Unknown",
                "studio": mov_info.get("studio") or "Unknown",
                "primary_genre": mov_info.get("primary_genre") or "Drama",
                "strike": strike,
                "side": str(r["side"]),
                "model_prob": round(float(r["model_prob"]), 4),
                "market_mid_side": round(float(r["market_mid_side"]), 4),
                "entry_price": round(float(r["exec_cost"]), 4),
                "fee": round(float(r["fee"]), 5),
                "eff_cost": round(float(r["eff_cost"]), 4),
                "edge": round(float(r["edge"]), 4),
                "ev_roi": round(float(r["ev_roi"]), 4),
                "kelly_full": round(float(r["kelly_full"]), 4),
                "stake_frac": round(float(r["stake_frac"]), 4),
                "stake_usd": round(float(r["stake_usd"]), 2),
                "n_contracts": round(float(r["stake_usd"]) / max(float(r["eff_cost"]), 0.01), 1),
                "entry_horizon_days": int(r["entry_horizon_days"]) if "entry_horizon_days" in r.index and pd.notna(r["entry_horizon_days"]) else default_horizon,
                "pnl_usd": round(float(r["pnl_usd"]), 2),
                "realized_roi": round(float(r["realized_roi"]), 4),
                "bankroll_after": round(float(r["bankroll_after"]), 2),
                "drawdown": round(float(r["drawdown"]), 4),
                "win": int(r["win"]),
                "actual_score": oos_info.get("actual_score") or mov_info.get("final_rt_score"),
                "horizons": {k: v for k, v in h_info.items() if k != "ticker"},
                "has_candles": ev_id in candle_idx,
            }
        )

    return {"trades": trades_out, "count": len(trades_out)}


def _build_candles_response(event_id: str, ticker: Optional[str] = None) -> dict[str, Any]:
    idx = _load_candle_index()
    markets = idx.get(event_id, [])
    if not markets:
        return {"event_id": event_id, "markets": []}

    out_markets: list[dict[str, Any]] = []
    for m in markets:
        mticker = str(m.get("ticker") or "")
        if ticker and mticker != ticker:
            continue
        series: list[dict[str, Any]] = []
        for c in m.get("candles") or []:
            ts = c.get("ts")
            if ts is None:
                continue
            bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
            ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
            close_p = float(c["c"]) if c.get("c") not in (None, "") else None
            mid = close_p
            if mid is None and bid is not None and ask is not None:
                mid = round(0.5 * (bid + ask), 4)
            if mid is None:
                continue
            series.append(
                {
                    "ts": int(ts),
                    "date": datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d"),
                    "close": round(mid, 4),
                    "bid": round(bid, 4) if bid is not None else None,
                    "ask": round(ask, 4) if ask is not None else None,
                    "vol": round(float(c.get("vol") or 0.0), 1),
                    "oi": round(float(c.get("oi") or 0.0), 1),
                }
            )
        if not series:
            continue
        series.sort(key=lambda x: x["ts"])
        out_markets.append(
            {
                "ticker": mticker,
                "title": m.get("title"),
                "subtitle": m.get("subtitle"),
                "strike": m.get("floor_strike"),
                "result": m.get("result"),
                "expiration_value": m.get("expiration_value"),
                "close_time": m.get("close_time"),
                "volume": m.get("volume"),
                "candles": series,
            }
        )

    out_markets.sort(key=lambda x: float(x["strike"]) if x.get("strike") is not None else 0.0)
    return {"event_id": event_id, "markets": out_markets}


def _build_research_summary() -> dict[str, Any]:
    """Load verified Phase 1/2 (Notebook 2) and Phase 3 (Notebook 3) metrics from data/."""
    p12_path = ROOT / "data" / "phase1_2_results.json"
    p12: dict[str, Any] = {}
    if p12_path.exists():
        with open(p12_path, "r", encoding="utf-8-sig") as fh:
            p12 = json.load(fh)

    # Dynamic Fresh >= 60% ROC-AUC from oos_movies.parquet if available
    auc_map: dict[str, float] = {}
    oos_m_path = PIT_DIR / "oos_movies.parquet"
    if oos_m_path.exists():
        try:
            from sklearn.metrics import roc_auc_score

            con = duckdb.connect()
            om = con.execute(
                f"SELECT * FROM read_parquet('{str(oos_m_path).replace(chr(39), chr(39)*2)}')"
            ).df()
            con.close()
            if not om.empty and "actual_score" in om.columns:
                y_fresh = (om["actual_score"].astype(float) >= 60.0).astype(int)
                if len(set(y_fresh)) == 2:
                    col_to_id = {
                        "p_fresh60_ens": "super_ensemble",
                        "p_fresh60_cat": "catboost",
                        "p_fresh60_ridge": "ridge",
                        "p_fresh60_et": "extra_trees",
                        "p_fresh60_lgb": "lightgbm",
                        "p_fresh60_qgbdt": "quantile_gbdt",
                        "p_fresh60_xgb": "xgboost",
                        "p_fresh60_gbdt": "hist_gbdt",
                        "p_fresh60_hier": "hierarchical_eb",
                        "p_fresh60_mlp": "mlp_neural",
                    }
                    for col, mid in col_to_id.items():
                        if col in om.columns:
                            auc_map[mid] = round(float(roc_auc_score(y_fresh, om[col].astype(float))), 3)
        except Exception:
            pass

    model_labels = {
        "super_ensemble": "v1 Super-Ensemble (Cat+Ridge)",
        "catboost": "v1 CatBoost",
        "ridge": "v1 Ridge Beta",
        "extra_trees": "v1 ExtraTrees",
        "lightgbm": "v1 LightGBM",
        "quantile_gbdt": "v1 Quantile GBDT",
        "xgboost": "v1 XGBoost",
        "hist_gbdt": "v1 HistGBDT",
        "hierarchical_eb": "v1 Hierarchical EB",
        "mlp_neural": "v1 MLP Neural",
    }
    base_models_raw = p12.get("base_rate_models") or {}
    base_models: list[dict[str, Any]] = [
        # Promoted Phase 2b Base-Rate v2 (`v2_super_stack`: 75 PIT + 7 cat features, 83 OOS films)
        {
            "id": "v2_super_stack",
            "name": "v2 Super-Stack (Live)",
            "crps": 11.05,
            "r": 0.532,
            "mae_pts": 16.37,
            "rmse_pts": 20.16,
            "bias_pts": -0.40,
            "roc_auc": 0.816,
        }
    ]
    for mid, label in model_labels.items():
        m = base_models_raw.get(mid)
        if not m:
            continue
        base_models.append(
            {
                "id": mid,
                "name": label,
                "crps": round(float(m.get("mean_crps", 0.0)), 3),
                "r": round(float(m.get("corr", 0.0)), 3),
                "mae_pts": round(float(m.get("mae_pts", 0.0)), 2),
                "rmse_pts": round(float(m.get("rmse_pts", 0.0)), 2),
                "bias_pts": round(float(m.get("bias_pts", 0.0)), 2),
                "roc_auc": auc_map.get(mid),
            }
        )
    base_models.sort(key=lambda x: x["crps"])

    # Regime A horizon sweep from phase1_2_results.json
    sweep_raw = p12.get("regime_a_horizon_sweep") or {}
    horizons: list[dict[str, Any]] = []
    for h_key in ("T-14d", "T-10d", "T-7d", "T-5d"):
        h = sweep_raw.get(h_key)
        if not h:
            continue
        horizons.append(
            {
                "horizon": h_key,
                "n_movies": int(h.get("n_movies", 0)),
                "n_contracts": int(h.get("n_contracts", 0)),
                "bss_pct": round(float(h.get("bss_pct", 0.0)), 2),
                "taker_return_pct": round(float(h.get("taker_ret_pct", h.get("taker_total_return_pct", 0.0))), 2),
                "taker_avg_roi_pct": round(float(h.get("taker_avg_roi_pct", 0.0)), 2),
                "taker_sharpe": round(float(h.get("taker_sharpe", 0.0)), 2),
                "taker_trades": int(h.get("taker_trades", 0)),
                "maker_return_pct": round(float(h.get("maker_ret_pct", h.get("maker_total_return_pct", 0.0))), 2),
                "maker_sharpe": round(float(h.get("maker_sharpe", 0.0)), 2),
            }
        )

    # Verified Phase 3 S3 validation & stress-test outcomes (Notebook 3)
    phase3 = {
        "primary_s3": {
            "name": "S3 Regime A (T-14d, 35-92c, Net Taker)",
            "n_trades": 40,
            "wins": 31,
            "losses": 9,
            "win_rate_pct": 77.5,
            "avg_roi_pct": 26.65,
            "total_return_pct": 49.41,
            "ending_bankroll_usd": 14941,
            "sharpe": 2.13,
            "max_dd_pct": 8.54,
            "calmar": 5.79,
            "p_val_raw": 0.037,
            "perm_null_p_val": 0.0001,
            "slippage_breakeven_cents": 16.0,
        },
        "s5_maker": {
            "name": "S5 Haircut Maker (50% Fill + 1.5c AdvSel)",
            "n_trades": 59,
            "win_rate_pct": 74.6,
            "avg_roi_pct": 18.63,
            "total_return_pct": 24.63,
            "sharpe": 1.95,
            "max_dd_pct": 7.42,
        },
        "leave_top_k_out": [
            {"k": 0, "mean_roi_pct": 26.65},
            {"k": 1, "mean_roi_pct": 22.89},
            {"k": 2, "mean_roi_pct": 19.49},
            {"k": 3, "mean_roi_pct": 16.07},
            {"k": 4, "mean_roi_pct": 13.09},
            {"k": 5, "mean_roi_pct": 10.33},
            {"k": 6, "mean_roi_pct": 7.89},
            {"k": 7, "mean_roi_pct": 5.31},
            {"k": 8, "mean_roi_pct": 2.78},
        ],
        "slippage_curve": [
            {"slip_c": 0, "mean_roi_pct": 26.65},
            {"slip_c": 2, "mean_roi_pct": 22.43},
            {"slip_c": 4, "mean_roi_pct": 18.45},
            {"slip_c": 6, "mean_roi_pct": 14.74},
            {"slip_c": 8, "mean_roi_pct": 11.29},
            {"slip_c": 12, "mean_roi_pct": 5.19},
            {"slip_c": 16, "mean_roi_pct": 0.02},
        ],
        "year_by_year": [
            {"year": 2024, "n_trades": 4, "win_rate_pct": 75.0, "avg_roi_pct": 39.43, "pnl_usd": 564},
            {"year": 2025, "n_trades": 19, "win_rate_pct": 84.2, "avg_roi_pct": 20.53, "pnl_usd": 1738},
            {"year": 2026, "n_trades": 17, "win_rate_pct": 70.6, "avg_roi_pct": 30.49, "pnl_usd": 2639},
        ],
        "monte_carlo_2000": [
            {
                "label": "Pilot (0.15x Kelly, 3% Cap)",
                "median_usd": 21469,
                "p05_usd": 10885,
                "p_profit_pct": 97.0,
                "median_dd_pct": 9.9,
                "p95_dd_pct": 22.4,
            },
            {
                "label": "Full (0.25x Kelly, 4% Cap)",
                "median_usd": 26956,
                "p05_usd": 10267,
                "p_profit_pct": 95.3,
                "median_dd_pct": 13.8,
                "p95_dd_pct": 30.1,
            },
        ],
        "multi_strike_sleeves": [
            {
                "id": "S3_PURE_2STRIKE",
                "name": "S3-Pure 2-Strike Split (T-14d · 31 movies)",
                "contracts": 47,
                "win_rate_pct": 77.4,
                "total_return_pct": 39.8,
                "sharpe": 2.55,
                "max_dd_pct": 5.39,
                "calmar": 7.40,
                "mc_dd20_pct": 7.5,
                "p_val": 0.009,
                "p_holm4": 0.036,
            },
            {
                "id": "S3_PURE_1STRIKE",
                "name": "S3-Pure 1-Strike Shadow (T-14d · 31 movies)",
                "contracts": 31,
                "win_rate_pct": 83.9,
                "total_return_pct": 50.2,
                "sharpe": 2.63,
                "max_dd_pct": 7.84,
                "calmar": 6.40,
                "mc_dd20_pct": 18.5,
                "p_val": 0.008,
                "p_holm4": 0.032,
            },
            {
                "id": "S3_PURE_2STRIKE_T7",
                "name": "S3-Pure 2-Strike Split (T-7d · 36 movies)",
                "contracts": 58,
                "win_rate_pct": 80.6,
                "total_return_pct": 54.3,
                "sharpe": 2.93,
                "max_dd_pct": 5.81,
                "calmar": 9.34,
                "mc_dd20_pct": 6.8,
                "p_val": 0.003,
                "p_holm4": 0.012,
            },
            {
                "id": "S3_PURE_1STRIKE_T7",
                "name": "S3-Pure 1-Strike (T-7d · 36 movies)",
                "contracts": 36,
                "win_rate_pct": 80.6,
                "total_return_pct": 55.2,
                "sharpe": 2.54,
                "max_dd_pct": 7.84,
                "calmar": 7.04,
                "mc_dd20_pct": 15.2,
                "p_val": 0.008,
                "p_holm4": 0.032,
            },
            {
                "id": "S3_ALL_LISTED",
                "name": "S3 All Listed Baseline (T-14d · 40 movies)",
                "contracts": 40,
                "win_rate_pct": 77.5,
                "total_return_pct": 49.4,
                "sharpe": 2.13,
                "max_dd_pct": 8.54,
                "calmar": 5.79,
                "mc_dd20_pct": 18.5,
                "p_val": 0.037,
                "p_holm4": 0.148,
            },
        ],
        "friction_waterfall_cents": {
            "gross_mid_ev": 19.01,
            "half_spread_cost": -1.79,
            "taker_fee_cost": -1.50,
            "net_taker_ev": 15.73,
        },
        "implied_75_split": {
            "under_75": {"n_movies": 30, "mean_error_pts": -6.83, "overestimated_pct": 73.3, "taker_roi_pct": 38.38, "p_val": 0.001},
            "over_75": {"n_movies": 21, "mean_error_pts": 1.87, "overestimated_pct": 33.3, "taker_roi_pct": -13.73, "p_val": 0.438},
        },
    }

    return {
        "corpus_size": int(p12.get("corpus_size", 2323)),
        "n_oos_movies": int(p12.get("n_oos_movies", 83)),
        "n_oos_contracts": int(p12.get("n_oos_contracts", 279)),
        "market_t7_crps": 7.048,
        "regime_a_t7_auc": 0.967,
        "base_rate_models": base_models,
        "horizons": horizons,
        "phase3": phase3,
    }


class RTQuantAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet clean stdout

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, default=_clean_val).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "ledger": str(LEDGER_PATH), "base_rate_model": "v2_super_stack"})
            elif parsed.path == "/api/overview":
                self._send_json(_build_overview())
            elif parsed.path == "/api/paper-orders":
                with PaperLedger(LEDGER_PATH) as ledger:
                    df = ledger.con.execute(
                        """
                        SELECT *, COALESCE(sleeve_id, 'S3_PURE_2STRIKE') AS sleeve_id
                        FROM paper_orders
                        WHERE status != 'VOID'
                        ORDER BY created_at DESC
                        """
                    ).df()
                self._send_json({"orders": _df_to_records(df)})
            elif parsed.path == "/api/historical-trades":
                self._send_json(_build_historical_trades())
            elif parsed.path == "/api/research":
                self._send_json(_build_research_summary())
            elif parsed.path == "/api/candles":
                event_id = (qs.get("event_id") or [""])[0]
                ticker = (qs.get("ticker") or [None])[0]
                if not event_id:
                    self._send_json({"error": "event_id query param is required"}, status=400)
                    return
                self._send_json(_build_candles_response(event_id, ticker))
            else:
                self._send_json({"error": "not_found", "path": parsed.path}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/scan":
                with _SCAN_LOCK:
                    res = run_live_scan(ledger_path=LEDGER_PATH, skip_youtube=False)
                self._send_json(res)
            elif parsed.path == "/api/settle":
                with _SCAN_LOCK:
                    res = run_live_scan(ledger_path=LEDGER_PATH, settle_only=True)
                self._send_json(res)
            else:
                self._send_json({"error": "not_found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def serve(host: str = "127.0.0.1", port: int = 8010) -> None:
    # Pre-warm candle index in background
    threading.Thread(target=_load_candle_index, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), RTQuantAPIHandler)
    print(f"RT-Quant API server listening on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
