"""Persistent DuckDB paper-trading ledger for Phase 4 live scanning and settlement.

Stores:
  - `scan_runs`: audit log of every live scan execution
  - `live_market_snapshots`: strike-level orderbook + S3 Regime A quotes over time
  - `youtube_pit_snapshots`: strictly Point-in-Time T-14d YouTube trailer metrics
  - `paper_orders`: 0.15x Kelly / 3%-capped paper orders (Taker & Maker quotes)
  - `embargo_events`: per-movie embargo-lift timing and implied-score shift tracking

Enforces primary sleeve S3 guardrails:
  - $1,000 paper bankroll (compounds with realized settled PnL)
  - 0.15x Kelly sizing with 3% per-movie cap
  - 35-92c price filter, min_edge >= 3c, max 1 active contract per movie
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import duckdb
import pandas as pd

from rt_quant.backtest.friction import kalshi_taker_fee
from rt_quant.backtest.kelly import binary_kelly_fraction

DEFAULT_LEDGER_PATH = Path("data/paper_ledger.duckdb")

# Validated Phase 3 primary sleeve S3 parameters
S3_INITIAL_BANKROLL = 1000.0
S3_KELLY_MULT = 0.15
S3_MAX_MOVIE_RISK_PCT = 0.03
S3_MIN_PRICE = 0.35
S3_MAX_PRICE = 0.92
S3_MIN_EDGE = 0.03
S3_MAX_SPREAD = 0.06
S3_MIN_DTE = 5.0
S3_MAX_DTE = 14.0

SLEEVE_PRIMARY = "S3_PURE_2STRIKE"
SLEEVE_SHADOW_1STRIKE = "S3_PURE_1STRIKE"
SLEEVE_PORT_A = "PORT_A_FILTERED_NO"
SLEEVE_PORT_B = "PORT_B_MARKET_CAL"
SLEEVE_LEGACY_1STRIKE = "S3_1STRIKE"
SLEEVE_LADDER_2X = "S3_PURE_2STRIKE"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def compute_depth_fill(
    stake_usd: float,
    taker_price: float,
    available_depth: Optional[int],
) -> dict[str, Any]:
    """Compute depth-aware fill metrics against top-of-book contract depth.

    - `requested_qty = stake_usd / taker_price`
    - When `available_depth` is provided and `> 0`, caps `executable_qty` to `available_depth`
      and flags `low_depth=True` with `fill_ratio < 1.0` if `available_depth < requested_qty`.
    - When `available_depth` is `0` (explicit empty top-of-book), flags `low_depth=True`
      with `fill_ratio=0.0` (while keeping simulated `executable_qty = requested_qty`).
    - When `available_depth` is `None` (not supplied), defaults to uncapped / `low_depth=False`.
    """
    req_qty = round(max(0.0, float(stake_usd)) / max(float(taker_price), 0.01), 4) if stake_usd > 0 else 0.0
    if available_depth is None:
        return {
            "available_depth": 0,
            "requested_qty": req_qty,
            "executable_qty": req_qty,
            "fill_ratio": 1.0,
            "low_depth": False,
        }
    avail = max(0, int(available_depth))
    if avail > 0:
        exec_qty = round(min(req_qty, float(avail)), 4)
        fill_ratio = round(exec_qty / max(req_qty, 1e-9), 4) if req_qty > 0 else 1.0
        low_depth = bool(float(avail) < req_qty - 1e-9)
    else:
        exec_qty = req_qty
        fill_ratio = 0.0 if req_qty > 0 else 1.0
        low_depth = bool(req_qty > 0)
    return {
        "available_depth": avail,
        "requested_qty": req_qty,
        "executable_qty": exec_qty,
        "fill_ratio": fill_ratio,
        "low_depth": low_depth,
    }


def classify_embargo_status(
    days_to_close: Optional[float],
    implied_shift_pts: float = 0.0,
    critic_review_count: int = 0,
    is_festival_premiere: int = 0,
    rt_checked: bool = True,
) -> str:
    """Classify Regime A purity & embargo-lift timing.

    Hard gates (Phase 3 S3-Pure):
      0. `rt_checked == False` -> RT_UNVERIFIED (fail-closed; never authorize Regime A)
      1. `critic_review_count > 0` -> POST_EMBARGO_RT_LIVE (Regime B; blocks Regime A BUY NO)
      2. `is_festival_premiere == 1` -> FESTIVAL_REGIME_B (festival reviews poison Regime A)
      3. `days_to_close < 5.0` or `|implied_shift_pts| >= 8.0` -> POST_EMBARGO
      4. `5.0 <= days_to_close <= 14.0` -> PRE_EMBARGO_WINDOW (eligible for S3-Pure)
      5. `days_to_close > 14.0` -> TOO_EARLY (watchlist only; never auto-traded)
    """
    if not rt_checked:
        return "RT_UNVERIFIED"
    if critic_review_count and int(critic_review_count) > 0:
        return "POST_EMBARGO_RT_LIVE"
    if is_festival_premiere and int(is_festival_premiere) == 1:
        return "FESTIVAL_REGIME_B"
    if days_to_close is None:
        return "UNKNOWN"
    if days_to_close < S3_MIN_DTE or abs(implied_shift_pts) >= 8.0:
        return "POST_EMBARGO"
    if days_to_close <= S3_MAX_DTE:
        return "PRE_EMBARGO_WINDOW"
    return "TOO_EARLY"


class PaperLedger:
    """DuckDB-backed paper-trading ledger with automatic settlement tracking."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_LEDGER_PATH,
        initial_bankroll: float = S3_INITIAL_BANKROLL,
        kelly_mult: float = S3_KELLY_MULT,
        max_movie_risk_pct: float = S3_MAX_MOVIE_RISK_PCT,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_bankroll = float(initial_bankroll)
        self.kelly_mult = float(kelly_mult)
        self.max_movie_risk_pct = float(max_movie_risk_pct)
        self.con = duckdb.connect(str(self.db_path))
        self._init_schema()

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "PaperLedger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_runs (
                scan_id VARCHAR PRIMARY KEY,
                scanned_at VARCHAR NOT NULL,
                n_events INTEGER NOT NULL,
                n_markets INTEGER NOT NULL,
                n_signals INTEGER NOT NULL,
                n_orders_logged INTEGER NOT NULL,
                notes VARCHAR
            );

            CREATE TABLE IF NOT EXISTS live_market_snapshots (
                scan_id VARCHAR NOT NULL,
                scanned_at VARCHAR NOT NULL,
                event_ticker VARCHAR NOT NULL,
                series_ticker VARCHAR NOT NULL,
                movie_title VARCHAR NOT NULL,
                release_date VARCHAR,
                close_ts BIGINT,
                days_to_close DOUBLE,
                embargo_status VARCHAR,
                ticker VARCHAR NOT NULL,
                strike DOUBLE NOT NULL,
                yes_bid DOUBLE,
                yes_ask DOUBLE,
                mid_price DOUBLE,
                spread DOUBLE,
                yes_bid_depth INTEGER,
                yes_ask_depth INTEGER,
                volume DOUBLE,
                open_interest DOUBLE,
                p_catboost DOUBLE,
                p_ridge DOUBLE,
                p_ens_mean DOUBLE,
                p_ens_std DOUBLE,
                mkt_implied_mean DOUBLE,
                p_regime_a DOUBLE,
                pre_drift_14_7 DOUBLE,
                best_side VARCHAR,
                taker_cost DOUBLE,
                taker_fee DOUBLE,
                taker_edge DOUBLE,
                maker_cost DOUBLE,
                maker_edge DOUBLE,
                kelly_full DOUBLE,
                kelly_stake_usd DOUBLE,
                s3_eligible BOOLEAN,
                reject_reason VARCHAR,
                available_depth INTEGER DEFAULT 0,
                requested_qty DOUBLE DEFAULT 0.0,
                executable_qty DOUBLE DEFAULT 0.0,
                fill_ratio DOUBLE DEFAULT 1.0,
                low_depth BOOLEAN DEFAULT FALSE
            );

            CREATE TABLE IF NOT EXISTS youtube_pit_snapshots (
                snapshot_id VARCHAR PRIMARY KEY,
                scanned_at VARCHAR NOT NULL,
                event_ticker VARCHAR NOT NULL,
                movie_title VARCHAR NOT NULL,
                release_date VARCHAR,
                days_to_release DOUBLE,
                video_id VARCHAR,
                video_title VARCHAR,
                channel VARCHAR,
                publish_date VARCHAR,
                trailer_lead_days INTEGER,
                views BIGINT,
                likes BIGINT,
                like_view_ratio DOUBLE,
                duration_sec INTEGER,
                is_pre_release_pit BOOLEAN,
                ryd_dislikes BIGINT,
                ryd_like_ratio DOUBLE,
                ryd_rating DOUBLE
            );

            CREATE TABLE IF NOT EXISTS paper_orders (
                order_id VARCHAR PRIMARY KEY,
                created_at VARCHAR NOT NULL,
                scan_id VARCHAR NOT NULL,
                event_ticker VARCHAR NOT NULL,
                series_ticker VARCHAR NOT NULL,
                movie_title VARCHAR NOT NULL,
                release_date VARCHAR,
                close_ts BIGINT,
                days_to_close DOUBLE,
                ticker VARCHAR NOT NULL,
                strike DOUBLE NOT NULL,
                side VARCHAR NOT NULL,
                model_prob DOUBLE NOT NULL,
                market_mid_side DOUBLE NOT NULL,
                taker_price DOUBLE NOT NULL,
                taker_fee DOUBLE NOT NULL,
                taker_eff_cost DOUBLE NOT NULL,
                taker_edge DOUBLE NOT NULL,
                maker_price DOUBLE NOT NULL,
                maker_edge DOUBLE NOT NULL,
                kelly_full DOUBLE NOT NULL,
                kelly_mult DOUBLE NOT NULL,
                stake_frac DOUBLE NOT NULL,
                stake_usd DOUBLE NOT NULL,
                n_contracts_taker DOUBLE NOT NULL,
                n_contracts_maker DOUBLE NOT NULL,
                bankroll_at_entry DOUBLE NOT NULL,
                embargo_status VARCHAR,
                status VARCHAR NOT NULL,
                settled_at VARCHAR,
                outcome_yes INTEGER,
                actual_rt_score DOUBLE,
                pnl_taker_usd DOUBLE,
                pnl_maker_usd DOUBLE,
                realized_roi_taker DOUBLE,
                realized_roi_maker DOUBLE,
                sleeve_id VARCHAR DEFAULT 'S3_1STRIKE',
                available_depth INTEGER DEFAULT 0,
                requested_qty DOUBLE DEFAULT 0.0,
                executable_qty DOUBLE DEFAULT 0.0,
                fill_ratio DOUBLE DEFAULT 1.0,
                low_depth BOOLEAN DEFAULT FALSE
            );

            CREATE TABLE IF NOT EXISTS embargo_events (
                event_ticker VARCHAR PRIMARY KEY,
                movie_title VARCHAR NOT NULL,
                release_date VARCHAR,
                close_ts BIGINT,
                first_seen_at VARCHAR NOT NULL,
                last_seen_at VARCHAR NOT NULL,
                embargo_lift_detected_at VARCHAR,
                embargo_status VARCHAR NOT NULL,
                initial_implied_mean DOUBLE,
                latest_implied_mean DOUBLE,
                implied_shift_pts DOUBLE
            );
            """
        )
        # Idempotent migration for existing paper_ledger.duckdb files created before sleeve_id / depth cols
        cols = {
            r[0]
            for r in self.con.execute("DESCRIBE paper_orders").fetchall()
        }
        if "sleeve_id" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN sleeve_id VARCHAR DEFAULT 'S3_1STRIKE'")
            self.con.execute("UPDATE paper_orders SET sleeve_id = 'S3_1STRIKE' WHERE sleeve_id IS NULL")
        if "available_depth" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN available_depth INTEGER DEFAULT 0")
        if "requested_qty" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN requested_qty DOUBLE DEFAULT 0.0")
        if "executable_qty" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN executable_qty DOUBLE DEFAULT 0.0")
        if "fill_ratio" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN fill_ratio DOUBLE DEFAULT 1.0")
        if "low_depth" not in cols:
            self.con.execute("ALTER TABLE paper_orders ADD COLUMN low_depth BOOLEAN DEFAULT FALSE")

        snap_cols = {r[0] for r in self.con.execute("DESCRIBE live_market_snapshots").fetchall()}
        if "available_depth" not in snap_cols:
            self.con.execute("ALTER TABLE live_market_snapshots ADD COLUMN available_depth INTEGER DEFAULT 0")
        if "requested_qty" not in snap_cols:
            self.con.execute("ALTER TABLE live_market_snapshots ADD COLUMN requested_qty DOUBLE DEFAULT 0.0")
        if "executable_qty" not in snap_cols:
            self.con.execute("ALTER TABLE live_market_snapshots ADD COLUMN executable_qty DOUBLE DEFAULT 0.0")
        if "fill_ratio" not in snap_cols:
            self.con.execute("ALTER TABLE live_market_snapshots ADD COLUMN fill_ratio DOUBLE DEFAULT 1.0")
        if "low_depth" not in snap_cols:
            self.con.execute("ALTER TABLE live_market_snapshots ADD COLUMN low_depth BOOLEAN DEFAULT FALSE")

        emb_cols = {r[0] for r in self.con.execute("DESCRIBE embargo_events").fetchall()}
        if "critic_review_count" not in emb_cols:
            self.con.execute("ALTER TABLE embargo_events ADD COLUMN critic_review_count INTEGER DEFAULT 0")
        if "rt_score_live" not in emb_cols:
            self.con.execute("ALTER TABLE embargo_events ADD COLUMN rt_score_live DOUBLE")
        if "is_festival_premiere" not in emb_cols:
            self.con.execute("ALTER TABLE embargo_events ADD COLUMN is_festival_premiere INTEGER DEFAULT 0")
        if "rt_url" not in emb_cols:
            self.con.execute("ALTER TABLE embargo_events ADD COLUMN rt_url VARCHAR")

    # ------------------------------------------------------------------
    # Bankroll & Risk Accounting
    # ------------------------------------------------------------------

    def current_bankroll(self, execution: str = "taker", sleeve_id: str = SLEEVE_PRIMARY) -> float:
        col = "pnl_taker_usd" if execution == "taker" else "pnl_maker_usd"
        row = self.con.execute(
            f"SELECT COALESCE(SUM({col}), 0.0) FROM paper_orders WHERE COALESCE(sleeve_id, 'S3_1STRIKE') = ? AND status IN ('SETTLED_WIN', 'SETTLED_LOSS')",
            [sleeve_id],
        ).fetchone()
        realized = float(row[0]) if row and row[0] is not None else 0.0
        return round(self.initial_bankroll + realized, 2)

    def has_order_for_event(self, event_ticker: str, sleeve_id: str = SLEEVE_PRIMARY) -> bool:
        cnt = self.con.execute(
            "SELECT COUNT(*) FROM paper_orders WHERE event_ticker = ? AND COALESCE(sleeve_id, 'S3_1STRIKE') = ? AND status != 'VOID'",
            [event_ticker, sleeve_id],
        ).fetchone()[0]
        return int(cnt) > 0

    def compute_s3_size(self, model_prob: float, taker_price: float, bankroll: Optional[float] = None) -> dict[str, float]:
        """Compute exact 0.15x Kelly stake capped at 3% of current bankroll."""
        bk = self.current_bankroll() if bankroll is None else float(bankroll)
        fee = kalshi_taker_fee(taker_price)
        eff_cost = taker_price + fee
        f_star = binary_kelly_fraction(model_prob, taker_price, fee)
        stake_frac = min(self.max_movie_risk_pct, self.kelly_mult * f_star)
        stake_usd = round(bk * stake_frac, 2)
        return {
            "fee": round(fee, 5),
            "eff_cost": round(eff_cost, 5),
            "kelly_full": round(f_star, 5),
            "stake_frac": round(stake_frac, 5),
            "stake_usd": stake_usd,
            "bankroll": round(bk, 2),
        }

    # ------------------------------------------------------------------
    # Write Helpers
    # ------------------------------------------------------------------

    def record_scan_run(
        self,
        scan_id: str,
        scanned_at: str,
        n_events: int,
        n_markets: int,
        n_signals: int,
        n_orders_logged: int,
        notes: str = "",
    ) -> None:
        self.con.execute(
            """
            INSERT INTO scan_runs (scan_id, scanned_at, n_events, n_markets, n_signals, n_orders_logged, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [scan_id, scanned_at, int(n_events), int(n_markets), int(n_signals), int(n_orders_logged), notes],
        )

    def log_market_snapshots(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        cols = [
            "scan_id", "scanned_at", "event_ticker", "series_ticker", "movie_title",
            "release_date", "close_ts", "days_to_close", "embargo_status", "ticker",
            "strike", "yes_bid", "yes_ask", "mid_price", "spread", "yes_bid_depth",
            "yes_ask_depth", "volume", "open_interest", "p_catboost", "p_ridge",
            "p_ens_mean", "p_ens_std", "mkt_implied_mean", "p_regime_a",
            "pre_drift_14_7", "best_side", "taker_cost", "taker_fee", "taker_edge",
            "maker_cost", "maker_edge", "kelly_full", "kelly_stake_usd",
            "s3_eligible", "reject_reason",
            "available_depth", "requested_qty", "executable_qty", "fill_ratio", "low_depth",
        ]
        df = pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])
        cur = self.con.cursor()
        try:
            cur.register("_tmp_snaps", df)
            cur.execute(
                f"INSERT INTO live_market_snapshots ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _tmp_snaps"
            )
            cur.unregister("_tmp_snaps")
        finally:
            cur.close()
        return len(rows)

    def log_youtube_snapshot(self, rec: dict[str, Any]) -> str:
        snap_id = rec.get("snapshot_id") or f"yt_{uuid.uuid4().hex[:12]}"
        self.con.execute(
            """
            INSERT INTO youtube_pit_snapshots (
                snapshot_id, scanned_at, event_ticker, movie_title, release_date,
                days_to_release, video_id, video_title, channel, publish_date,
                trailer_lead_days, views, likes, like_view_ratio, duration_sec,
                is_pre_release_pit, ryd_dislikes, ryd_like_ratio, ryd_rating
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                snap_id,
                rec.get("scanned_at") or _utc_now_iso(),
                rec["event_ticker"],
                rec["movie_title"],
                rec.get("release_date"),
                rec.get("days_to_release"),
                rec.get("video_id"),
                rec.get("video_title"),
                rec.get("channel"),
                rec.get("publish_date"),
                rec.get("trailer_lead_days"),
                rec.get("views"),
                rec.get("likes"),
                rec.get("like_view_ratio"),
                rec.get("duration_sec"),
                bool(rec.get("is_pre_release_pit", False)),
                rec.get("ryd_dislikes"),
                rec.get("ryd_like_ratio"),
                rec.get("ryd_rating"),
            ],
        )
        return snap_id

    def upsert_embargo_event(
        self,
        event_ticker: str,
        movie_title: str,
        release_date: Optional[str],
        close_ts: Optional[int],
        days_to_close: Optional[float],
        implied_mean: Optional[float],
        scanned_at: Optional[str] = None,
        critic_review_count: int = 0,
        rt_score_live: Optional[float] = None,
        is_festival_premiere: int = 0,
        rt_url: Optional[str] = None,
        rt_checked: bool = True,
    ) -> dict[str, Any]:
        ts = scanned_at or _utc_now_iso()
        existing = self.con.execute(
            "SELECT initial_implied_mean, embargo_lift_detected_at FROM embargo_events WHERE event_ticker = ?",
            [event_ticker],
        ).fetchone()

        if existing is None:
            init_mean = implied_mean
            shift = 0.0
            status = classify_embargo_status(
                days_to_close,
                shift,
                critic_review_count=critic_review_count,
                is_festival_premiere=is_festival_premiere,
                rt_checked=rt_checked,
            )
            lift_at = ts if status in ("POST_EMBARGO", "POST_EMBARGO_RT_LIVE") else None
            self.con.execute(
                """
                INSERT INTO embargo_events (
                    event_ticker, movie_title, release_date, close_ts, first_seen_at,
                    last_seen_at, embargo_lift_detected_at, embargo_status,
                    initial_implied_mean, latest_implied_mean, implied_shift_pts,
                    critic_review_count, rt_score_live, is_festival_premiere, rt_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    event_ticker, movie_title, release_date, close_ts, ts, ts,
                    lift_at, status, init_mean, implied_mean, shift,
                    int(critic_review_count), rt_score_live, int(is_festival_premiere), rt_url,
                ],
            )
        else:
            init_mean = existing[0] if existing[0] is not None else implied_mean
            shift = round((implied_mean - init_mean), 2) if (implied_mean is not None and init_mean is not None) else 0.0
            status = classify_embargo_status(
                days_to_close,
                shift,
                critic_review_count=critic_review_count,
                is_festival_premiere=is_festival_premiere,
                rt_checked=rt_checked,
            )
            lift_at = existing[1] or (ts if status in ("POST_EMBARGO", "POST_EMBARGO_RT_LIVE") else None)
            self.con.execute(
                """
                UPDATE embargo_events
                SET movie_title = ?, release_date = ?, close_ts = ?, last_seen_at = ?,
                    embargo_lift_detected_at = ?, embargo_status = ?,
                    initial_implied_mean = ?, latest_implied_mean = ?, implied_shift_pts = ?,
                    critic_review_count = ?, rt_score_live = ?, is_festival_premiere = ?, rt_url = ?
                WHERE event_ticker = ?
                """,
                [
                    movie_title, release_date, close_ts, ts, lift_at, status,
                    init_mean, implied_mean, shift,
                    int(critic_review_count), rt_score_live, int(is_festival_premiere), rt_url,
                    event_ticker,
                ],
            )
        return {
            "event_ticker": event_ticker,
            "embargo_status": status,
            "implied_shift_pts": shift,
            "critic_review_count": int(critic_review_count),
            "rt_score_live": rt_score_live,
            "is_festival_premiere": int(is_festival_premiere),
            "rt_checked": bool(rt_checked),
        }

    def place_paper_order(self, order: dict[str, Any]) -> Optional[str]:
        """Persist a single paper order if S3-Pure risk, window, and idempotency rules pass."""
        sleeve_id = str(order.get("sleeve_id") or SLEEVE_SHADOW_1STRIKE)
        event_ticker = str(order["event_ticker"])
        if self.has_order_for_event(event_ticker, sleeve_id=sleeve_id):
            return None

        emb_status = str(order.get("embargo_status") or "PRE_EMBARGO_WINDOW")
        if emb_status != "PRE_EMBARGO_WINDOW":
            return None

        spread = order.get("spread")
        if spread is not None and float(spread) > S3_MAX_SPREAD + 1e-9:
            return None

        taker_price = float(order["taker_price"])
        maker_price = float(order["maker_price"])
        model_prob = float(order["model_prob"])
        if not (S3_MIN_PRICE <= taker_price <= S3_MAX_PRICE):
            return None

        bk = self.current_bankroll("taker", sleeve_id=sleeve_id)
        flat_stake_frac = order.get("flat_stake_frac")
        if flat_stake_frac is not None:
            fee = round(kalshi_taker_fee(taker_price), 5)
            eff_cost = round(taker_price + fee, 5)
            f_star = round(binary_kelly_fraction(model_prob, taker_price, fee), 5)
            stake_frac = round(min(self.max_movie_risk_pct, max(0.0, float(flat_stake_frac))), 5)
            stake_usd = round(bk * stake_frac, 2)
            sizing = {
                "fee": fee,
                "eff_cost": eff_cost,
                "kelly_full": f_star,
                "stake_frac": stake_frac,
                "stake_usd": stake_usd,
                "bankroll": round(bk, 2),
            }
            taker_edge = round(model_prob - sizing["eff_cost"], 5)
            maker_edge = round(model_prob - maker_price, 5)
            if sizing["stake_usd"] <= 0.0:
                return None
            eff_kelly_mult = 0.0
        else:
            sizing = self.compute_s3_size(model_prob, taker_price, bankroll=bk)
            taker_edge = round(model_prob - sizing["eff_cost"], 5)
            maker_edge = round(model_prob - maker_price, 5)
            if taker_edge < S3_MIN_EDGE or sizing["stake_usd"] <= 0.0:
                return None
            eff_kelly_mult = self.kelly_mult

        order_id = order.get("order_id") or f"po_{uuid.uuid4().hex[:10]}"
        stake_usd = sizing["stake_usd"]
        stake_frac = sizing["stake_frac"]
        side_str = str(order["side"]).upper()
        avail_depth_raw = order.get("available_depth")
        if avail_depth_raw is None:
            depth_key = "yes_bid_depth" if side_str == "NO" else "yes_ask_depth"
            if depth_key in order:
                avail_depth_raw = order.get(depth_key)
        depth_info = compute_depth_fill(stake_usd, taker_price, avail_depth_raw)

        n_taker = round(stake_usd / sizing["eff_cost"], 4)
        if depth_info["available_depth"] > 0 and n_taker > float(depth_info["available_depth"]):
            n_taker = round(float(depth_info["available_depth"]), 4)
            stake_usd = round(n_taker * sizing["eff_cost"], 2)
            stake_frac = round(stake_usd / max(bk, 1e-9), 5)
        n_maker = round(stake_usd / max(maker_price, 0.01), 4)

        self.con.execute(
            """
            INSERT INTO paper_orders (
                order_id, created_at, scan_id, event_ticker, series_ticker, movie_title,
                release_date, close_ts, days_to_close, ticker, strike, side,
                model_prob, market_mid_side, taker_price, taker_fee, taker_eff_cost,
                taker_edge, maker_price, maker_edge, kelly_full, kelly_mult,
                stake_frac, stake_usd, n_contracts_taker, n_contracts_maker,
                bankroll_at_entry, embargo_status, status, sleeve_id,
                available_depth, requested_qty, executable_qty, fill_ratio, low_depth
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?,
                ?, ?, ?, ?, ?
            )
            """,
            [
                order_id,
                order.get("created_at") or _utc_now_iso(),
                order["scan_id"],
                event_ticker,
                order["series_ticker"],
                order["movie_title"],
                order.get("release_date"),
                order.get("close_ts"),
                order.get("days_to_close"),
                order["ticker"],
                float(order["strike"]),
                order["side"],
                model_prob,
                float(order["market_mid_side"]),
                taker_price,
                sizing["fee"],
                sizing["eff_cost"],
                taker_edge,
                maker_price,
                maker_edge,
                sizing["kelly_full"],
                eff_kelly_mult,
                stake_frac,
                stake_usd,
                n_taker,
                n_maker,
                sizing["bankroll"],
                order.get("embargo_status") or "PRE_EMBARGO_WINDOW",
                sleeve_id,
                depth_info["available_depth"],
                depth_info["requested_qty"],
                depth_info["executable_qty"],
                depth_info["fill_ratio"],
                depth_info["low_depth"],
            ],
        )
        return order_id

    def place_ladder_orders(
        self,
        event_meta: dict[str, Any],
        eligible_strikes: list[dict[str, Any]],
        max_strikes: int = 2,
        sleeve_id: str = SLEEVE_PRIMARY,
    ) -> list[str]:
        """Persist a budget-neutral multi-strike ladder split (strictly <= 3% total movie risk).

        Only enters strictly inside `PRE_EMBARGO_WINDOW` (5 <= DTE <= 14, 0 RT reviews,
        non-festival) and skips strikes with `spread > 6c`. Automatically falls back to
        1 strike if only 1 strike clears the edge + spread gates.
        """
        event_ticker = str(event_meta["event_ticker"])
        if self.has_order_for_event(event_ticker, sleeve_id=sleeve_id):
            return []

        ev_emb = str(event_meta.get("embargo_status") or "PRE_EMBARGO_WINDOW")
        if ev_emb != "PRE_EMBARGO_WINDOW":
            return []

        bk = self.current_bankroll("taker", sleeve_id=sleeve_id)
        ranked = sorted(
            eligible_strikes,
            key=lambda s: float(s.get("ev_roi", 0.0)),
            reverse=True,
        )

        cands: list[tuple[dict[str, Any], dict[str, float], float, float]] = []
        for s in ranked:
            if len(cands) >= max_strikes:
                break
            if str(s.get("embargo_status") or ev_emb) != "PRE_EMBARGO_WINDOW":
                continue
            sp = s.get("spread")
            if sp is not None and float(sp) > S3_MAX_SPREAD + 1e-9:
                continue
            tp = float(s["taker_cost"])
            mp = float(s["maker_cost"])
            p_side = float(s["model_prob_side"])
            if not (S3_MIN_PRICE <= tp <= S3_MAX_PRICE):
                continue
            sz = self.compute_s3_size(p_side, tp, bankroll=bk)
            t_edge = round(p_side - sz["eff_cost"], 5)
            m_edge = round(p_side - mp, 5)
            if t_edge < S3_MIN_EDGE or sz["stake_frac"] <= 0.0:
                continue
            cands.append((s, sz, t_edge, m_edge))

        if not cands:
            return []

        raw_sum = sum(sz["stake_frac"] for _, sz, _, _ in cands)
        scale = min(1.0, self.max_movie_risk_pct / max(raw_sum, 1e-9))

        created_ids: list[str] = []
        created_at = event_meta.get("created_at") or _utc_now_iso()
        for s, sz, t_edge, m_edge in cands:
            adj_frac = round(sz["stake_frac"] * scale, 5)
            stake_usd = round(bk * adj_frac, 2)
            if stake_usd <= 0.0:
                continue
            order_id = f"po_{uuid.uuid4().hex[:10]}"
            side_str = str(s["best_side"]).upper()
            avail_depth_raw = s.get("available_depth")
            if avail_depth_raw is None:
                depth_key = "yes_bid_depth" if side_str == "NO" else "yes_ask_depth"
                if depth_key in s:
                    avail_depth_raw = s.get(depth_key)
            depth_info = compute_depth_fill(stake_usd, float(s["taker_cost"]), avail_depth_raw)

            n_taker = round(stake_usd / sz["eff_cost"], 4)
            if depth_info["available_depth"] > 0 and n_taker > float(depth_info["available_depth"]):
                n_taker = round(float(depth_info["available_depth"]), 4)
                stake_usd = round(n_taker * sz["eff_cost"], 2)
                adj_frac = round(stake_usd / max(bk, 1e-9), 5)
            n_maker = round(stake_usd / max(float(s["maker_cost"]), 0.01), 4)
            self.con.execute(
                """
                INSERT INTO paper_orders (
                    order_id, created_at, scan_id, event_ticker, series_ticker, movie_title,
                    release_date, close_ts, days_to_close, ticker, strike, side,
                    model_prob, market_mid_side, taker_price, taker_fee, taker_eff_cost,
                    taker_edge, maker_price, maker_edge, kelly_full, kelly_mult,
                    stake_frac, stake_usd, n_contracts_taker, n_contracts_maker,
                    bankroll_at_entry, embargo_status, status, sleeve_id,
                    available_depth, requested_qty, executable_qty, fill_ratio, low_depth
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?,
                    ?, ?, ?, ?, ?
                )
                """,
                [
                    order_id,
                    created_at,
                    event_meta["scan_id"],
                    event_ticker,
                    event_meta["series_ticker"],
                    event_meta["movie_title"],
                    event_meta.get("release_date"),
                    event_meta.get("close_ts"),
                    event_meta.get("days_to_close"),
                    s["ticker"],
                    float(s["strike"]),
                    s["best_side"],
                    float(s["model_prob_side"]),
                    float(s["market_mid_side"]),
                    float(s["taker_cost"]),
                    sz["fee"],
                    sz["eff_cost"],
                    t_edge,
                    float(s["maker_cost"]),
                    m_edge,
                    sz["kelly_full"],
                    self.kelly_mult,
                    adj_frac,
                    stake_usd,
                    n_taker,
                    n_maker,
                    round(bk, 2),
                    s.get("embargo_status") or "PRE_EMBARGO_WINDOW",
                    sleeve_id,
                    depth_info["available_depth"],
                    depth_info["requested_qty"],
                    depth_info["executable_qty"],
                    depth_info["fill_ratio"],
                    depth_info["low_depth"],
                ],
            )
            created_ids.append(order_id)
        return created_ids

    # ------------------------------------------------------------------
    # Automatic Settlement Tracking
    # ------------------------------------------------------------------

    def settle_open_orders(self, status_fetcher: Callable[[str], dict[str, Any]]) -> list[dict[str, Any]]:
        """Check every OPEN paper order via `status_fetcher(ticker)` and settle finalized markets."""
        open_df = self.con.execute(
            """
            SELECT order_id, ticker, side, taker_eff_cost, maker_price,
                   n_contracts_taker, n_contracts_maker
            FROM paper_orders
            WHERE status = 'OPEN'
            """
        ).df()
        settled: list[dict[str, Any]] = []
        now_iso = _utc_now_iso()

        for _, row in open_df.iterrows():
            ticker = str(row["ticker"])
            try:
                st = status_fetcher(ticker)
            except Exception:
                continue
            mkt_status = str(st.get("status") or "").lower()
            outcome_yes = st.get("outcome_yes")
            if mkt_status not in ("finalized", "settled") or outcome_yes is None:
                continue

            side = str(row["side"])
            payoff = float(outcome_yes) if side == "YES" else float(1 - int(outcome_yes))
            eff_cost = float(row["taker_eff_cost"])
            maker_p = float(row["maker_price"])
            n_taker = float(row["n_contracts_taker"])
            n_maker = float(row["n_contracts_maker"])

            pnl_taker = round(n_taker * (payoff - eff_cost), 2)
            pnl_maker = round(n_maker * (payoff - maker_p), 2)
            roi_taker = round((payoff - eff_cost) / max(eff_cost, 1e-6), 4)
            roi_maker = round((payoff - maker_p) / max(maker_p, 1e-6), 4)
            new_status = "SETTLED_WIN" if payoff > 0.5 else "SETTLED_LOSS"

            self.con.execute(
                """
                UPDATE paper_orders
                SET status = ?, settled_at = ?, outcome_yes = ?, actual_rt_score = ?,
                    pnl_taker_usd = ?, pnl_maker_usd = ?,
                    realized_roi_taker = ?, realized_roi_maker = ?
                WHERE order_id = ?
                """,
                [
                    new_status,
                    now_iso,
                    int(outcome_yes),
                    st.get("actual_score"),
                    pnl_taker,
                    pnl_maker,
                    roi_taker,
                    roi_maker,
                    str(row["order_id"]),
                ],
            )
            settled.append(
                {
                    "order_id": str(row["order_id"]),
                    "ticker": ticker,
                    "status": new_status,
                    "pnl_taker_usd": pnl_taker,
                    "pnl_maker_usd": pnl_maker,
                }
            )
        return settled

    # ------------------------------------------------------------------
    # Read / Dashboard Queries
    # ------------------------------------------------------------------

    def get_portfolio_summary(self, sleeve_id: str = SLEEVE_PRIMARY) -> dict[str, Any]:
        orders = self.con.execute(
            "SELECT * FROM paper_orders WHERE COALESCE(sleeve_id, 'S3_1STRIKE') = ? ORDER BY created_at ASC",
            [sleeve_id],
        ).df()
        last_scan = self.con.execute(
            "SELECT scan_id, scanned_at, n_events, n_markets, n_signals FROM scan_runs ORDER BY scanned_at DESC LIMIT 1"
        ).fetchone()

        if orders.empty:
            return {
                "sleeve_id": sleeve_id,
                "initial_bankroll": self.initial_bankroll,
                "current_bankroll_taker": self.initial_bankroll,
                "current_bankroll_maker": self.initial_bankroll,
                "realized_pnl_taker": 0.0,
                "realized_pnl_maker": 0.0,
                "open_risk_usd": 0.0,
                "total_orders": 0,
                "open_orders": 0,
                "settled_orders": 0,
                "win_rate": None,
                "kelly_mult": self.kelly_mult,
                "max_movie_risk_pct": self.max_movie_risk_pct,
                "last_scan": (
                    {
                        "scan_id": last_scan[0],
                        "scanned_at": last_scan[1],
                        "n_events": last_scan[2],
                        "n_markets": last_scan[3],
                        "n_signals": last_scan[4],
                    }
                    if last_scan
                    else None
                ),
            }

        settled = orders[orders["status"].isin(["SETTLED_WIN", "SETTLED_LOSS"])]
        open_ord = orders[orders["status"] == "OPEN"]
        realized_taker = float(settled["pnl_taker_usd"].fillna(0.0).sum())
        realized_maker = float(settled["pnl_maker_usd"].fillna(0.0).sum())
        win_rate = float((settled["status"] == "SETTLED_WIN").mean()) if len(settled) > 0 else None

        return {
            "sleeve_id": sleeve_id,
            "initial_bankroll": self.initial_bankroll,
            "current_bankroll_taker": round(self.initial_bankroll + realized_taker, 2),
            "current_bankroll_maker": round(self.initial_bankroll + realized_maker, 2),
            "realized_pnl_taker": round(realized_taker, 2),
            "realized_pnl_maker": round(realized_maker, 2),
            "open_risk_usd": round(float(open_ord["stake_usd"].fillna(0.0).sum()), 2),
            "total_orders": int(len(orders)),
            "open_orders": int(len(open_ord)),
            "settled_orders": int(len(settled)),
            "win_rate": round(win_rate, 4) if win_rate is not None else None,
            "kelly_mult": self.kelly_mult,
            "max_movie_risk_pct": self.max_movie_risk_pct,
            "last_scan": (
                {
                    "scan_id": last_scan[0],
                    "scanned_at": last_scan[1],
                    "n_events": last_scan[2],
                    "n_markets": last_scan[3],
                    "n_signals": last_scan[4],
                }
                if last_scan
                else None
            ),
        }
