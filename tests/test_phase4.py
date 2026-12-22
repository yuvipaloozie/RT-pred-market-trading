"""Unit tests for Phase 4 Live Paper-Trading Scanner, PaperLedger, and Kalshi Live parser."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone, timedelta
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd

from rt_quant.execution.paper_ledger import (
    PaperLedger,
    S3_INITIAL_BANKROLL,
    S3_KELLY_MULT,
    S3_MAX_MOVIE_RISK_PCT,
    SLEEVE_PORT_A,
    SLEEVE_PORT_B,
    SLEEVE_PRIMARY,
    SLEEVE_SHADOW_1STRIKE,
    classify_embargo_status,
    compute_depth_fill,
)
from rt_quant.execution.scanner import run_live_scan
from rt_quant.ingestion.kalshi_live import is_rt_movie_series, parse_strike_from_market
from rt_quant.models.live_s3 import S3LiveScorer, S3TrainedBundle
from rt_quant.models.prior import beta_from_mean_std


class TestKalshiLiveParsing(unittest.TestCase):
    def test_parse_strike_from_floor_and_ticker(self) -> None:
        self.assertEqual(parse_strike_from_market({"floor_strike": 75, "ticker": "KXRT-ANG-75"}), 75.0)
        self.assertEqual(parse_strike_from_market({"ticker": "KXRT-WER-60"}), 60.0)
        self.assertEqual(parse_strike_from_market({"subtitle": "Above 85"}), 85.0)

    def test_is_rt_movie_series_excludes_tv_by_default(self) -> None:
        self.assertTrue(is_rt_movie_series({"ticker": "KXRT", "title": "Rotten Tomatoes Scores"}))
        self.assertTrue(is_rt_movie_series({"ticker": "KXRTSCREAM7", "title": "Scream 7"}))
        self.assertFalse(is_rt_movie_series({"ticker": "KXRTTVPOKERFACE", "title": "Poker Face S2 RT"}))
        self.assertFalse(is_rt_movie_series({"ticker": "KXWEATHER", "title": "NYC High Temp"}))


class TestEmbargoClassification(unittest.TestCase):
    def test_embargo_windows(self) -> None:
        self.assertEqual(classify_embargo_status(12.0, 0.0), "PRE_EMBARGO_WINDOW")
        self.assertEqual(classify_embargo_status(5.0, 0.0), "PRE_EMBARGO_WINDOW")
        self.assertEqual(classify_embargo_status(14.0, 0.0), "PRE_EMBARGO_WINDOW")
        self.assertEqual(classify_embargo_status(25.0, 0.0), "TOO_EARLY")
        self.assertEqual(classify_embargo_status(4.5, 0.0), "POST_EMBARGO")
        self.assertEqual(classify_embargo_status(10.0, -9.5), "POST_EMBARGO")
        # Critical S3-Pure gates: RT review count > 0, festival premiere, and fail-closed RT_UNVERIFIED
        self.assertEqual(classify_embargo_status(22.0, 0.0, critic_review_count=12), "POST_EMBARGO_RT_LIVE")
        self.assertEqual(classify_embargo_status(10.0, 0.0, is_festival_premiere=1), "FESTIVAL_REGIME_B")
        self.assertEqual(classify_embargo_status(10.0, 0.0, critic_review_count=0, rt_checked=False), "RT_UNVERIFIED")


class TestPaperLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "paper_ledger.duckdb"
        self.ledger = PaperLedger(self.db_path)

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_s3_kelly_sizing_and_cap(self) -> None:
        # High edge -> capped at 3% of $1,000 = $30.00
        sz = self.ledger.compute_s3_size(model_prob=0.85, taker_price=0.50, bankroll=S3_INITIAL_BANKROLL)
        self.assertAlmostEqual(sz["stake_frac"], S3_MAX_MOVIE_RISK_PCT, places=5)
        self.assertAlmostEqual(sz["stake_usd"], 30.0, places=2)

        # Moderate edge -> 0.15x Kelly below 3% cap
        sz2 = self.ledger.compute_s3_size(model_prob=0.58, taker_price=0.50, bankroll=S3_INITIAL_BANKROLL)
        self.assertLess(sz2["stake_frac"], S3_MAX_MOVIE_RISK_PCT)
        self.assertAlmostEqual(sz2["stake_frac"], S3_KELLY_MULT * sz2["kelly_full"], places=5)

    def test_order_filters_idempotency_and_settlement(self) -> None:
        # Rejected: price outside 35-92c
        oid_bad_price = self.ledger.place_paper_order(
            {
                "scan_id": "s1",
                "event_ticker": "KXRT-LOW",
                "series_ticker": "KXRT",
                "movie_title": "Low Price Film",
                "ticker": "KXRT-LOW-90",
                "strike": 90.0,
                "side": "YES",
                "model_prob": 0.40,
                "market_mid_side": 0.20,
                "taker_price": 0.22,
                "maker_price": 0.18,
            }
        )
        self.assertIsNone(oid_bad_price)

        # Rejected: edge < 3c
        oid_low_edge = self.ledger.place_paper_order(
            {
                "scan_id": "s1",
                "event_ticker": "KXRT-THIN",
                "series_ticker": "KXRT",
                "movie_title": "Thin Edge Film",
                "ticker": "KXRT-THIN-60",
                "strike": 60.0,
                "side": "NO",
                "model_prob": 0.54,
                "market_mid_side": 0.51,
                "taker_price": 0.52,
                "maker_price": 0.50,
            }
        )
        self.assertIsNone(oid_low_edge)

        # Accepted: valid S3 NO order
        order_payload = {
            "scan_id": "s1",
            "event_ticker": "KXRT-TEST",
            "yes_bid_depth": 100,
            "series_ticker": "KXRT",
            "movie_title": "Test Film",
            "release_date": "2027-01-15",
            "days_to_close": 11.0,
            "ticker": "KXRT-TEST-70",
            "strike": 70.0,
            "side": "NO",
            "model_prob": 0.72,
            "market_mid_side": 0.58,
            "taker_price": 0.60,
            "maker_price": 0.56,
            "embargo_status": "PRE_EMBARGO_WINDOW",
        }
        oid1 = self.ledger.place_paper_order(order_payload)
        self.assertIsNotNone(oid1)

        # Idempotent: second order on same movie rejected (max 1 contract/movie)
        oid2 = self.ledger.place_paper_order({**order_payload, "ticker": "KXRT-TEST-65", "strike": 65.0})
        self.assertIsNone(oid2)

        # Automatic settlement tracking: market resolves NO (outcome_yes=0 -> NO wins!)
        def fake_status(ticker: str) -> dict:
            return {"ticker": ticker, "status": "finalized", "outcome_yes": 0, "actual_score": 54.0}

        settled = self.ledger.settle_open_orders(fake_status)
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0]["status"], "SETTLED_WIN")
        self.assertGreater(settled[0]["pnl_taker_usd"], 0.0)
        self.assertIsNone(settled[0]["pnl_maker_usd"])

        summary = self.ledger.get_portfolio_summary("S3_PURE_1STRIKE")
        self.assertEqual(summary["settled_orders"], 1)
        self.assertEqual(summary["open_orders"], 0)
        self.assertAlmostEqual(summary["win_rate"], 1.0)
        self.assertGreater(summary["current_bankroll_taker"], S3_INITIAL_BANKROLL)

    def test_too_early_and_wide_spread_blocked(self) -> None:
        # TOO_EARLY (>14d) must be blocked from active paper_orders
        oid_early = self.ledger.place_paper_order(
            {
                "scan_id": "s1",
                "event_ticker": "KXRT-EARLY",
                "series_ticker": "KXRT",
                "movie_title": "Early Film",
                "ticker": "KXRT-EARLY-70",
                "strike": 70.0,
                "side": "NO",
                "model_prob": 0.78,
                "market_mid_side": 0.58,
                "taker_price": 0.60,
                "maker_price": 0.56,
                "spread": 0.04,
                "embargo_status": "TOO_EARLY",
            }
        )
        self.assertIsNone(oid_early)

        # Wide spread (>6c) must be blocked
        oid_wide = self.ledger.place_paper_order(
            {
                "scan_id": "s1",
                "event_ticker": "KXRT-WIDE",
                "series_ticker": "KXRT",
                "movie_title": "Wide Spread Film",
                "ticker": "KXRT-WIDE-70",
                "strike": 70.0,
                "side": "NO",
                "model_prob": 0.78,
                "market_mid_side": 0.58,
                "taker_price": 0.60,
                "maker_price": 0.52,
                "spread": 0.08,
                "embargo_status": "PRE_EMBARGO_WINDOW",
            }
        )
        self.assertIsNone(oid_wide)

    def test_youtube_and_embargo_persistence(self) -> None:
        yt_id = self.ledger.log_youtube_snapshot(
            {
                "event_ticker": "KXRT-TEST",
            "yes_bid_depth": 100,
                "movie_title": "Test Film",
                "release_date": "2027-01-15",
                "days_to_release": 14.0,
                "video_id": "abc12345678",
                "views": 1_250_000,
                "likes": 45_000,
                "like_view_ratio": 0.036,
                "is_pre_release_pit": True,
            }
        )
        self.assertTrue(yt_id.startswith("yt_"))

        emb1 = self.ledger.upsert_embargo_event("KXRT-TEST", "Test Film", "2027-01-15", 1800000000, 12.0, 68.5)
        self.assertEqual(emb1["embargo_status"], "PRE_EMBARGO_WINDOW")

        # Sudden -10pt implied score drop flags embargo lift
        emb2 = self.ledger.upsert_embargo_event("KXRT-TEST", "Test Film", "2027-01-15", 1800000000, 10.0, 58.0)
        self.assertEqual(emb2["embargo_status"], "POST_EMBARGO")
        self.assertAlmostEqual(emb2["implied_shift_pts"], -10.5, places=1)

    def test_budget_neutral_2strike_ladder_split(self) -> None:
        eligible = [
            {
                "available_depth": 100,
                "ticker": "KXRT-LAD-65",
                "strike": 65.0,
                "best_side": "NO",
                "model_prob_side": 0.85,
                "market_mid_side": 0.55,
                "taker_cost": 0.55,
                "maker_cost": 0.52,
                "ev_roi": 0.50,
                "embargo_status": "PRE_EMBARGO_WINDOW",
            },
            {
                "available_depth": 100,
                "ticker": "KXRT-LAD-70",
                "strike": 70.0,
                "best_side": "NO",
                "model_prob_side": 0.90,
                "market_mid_side": 0.65,
                "taker_cost": 0.65,
                "maker_cost": 0.62,
                "ev_roi": 0.35,
                "embargo_status": "PRE_EMBARGO_WINDOW",
            },
        ]
        ids = self.ledger.place_ladder_orders(
            {
                "scan_id": "s2",
                "event_ticker": "KXRT-LAD",
                "series_ticker": "KXRT",
                "movie_title": "Ladder Film",
                "days_to_close": 10,
                "embargo_status": "PRE_EMBARGO_WINDOW",
            },
            eligible,
            max_strikes=2,
            sleeve_id="S3_PURE_2STRIKE",
        )
        self.assertEqual(len(ids), 2)
        summary = self.ledger.get_portfolio_summary("S3_PURE_2STRIKE")
        # Strictly budget-neutral: total risk across both strikes <= 3% of $1,000 ($30.00)
        self.assertLessEqual(summary["open_risk_usd"], 30.01)
        self.assertGreater(summary["open_risk_usd"], 28.65)
        # Shadow 1-strike sleeve remains completely independent
        self.assertEqual(self.ledger.get_portfolio_summary("S3_PURE_1STRIKE")["open_orders"], 0)

    def test_depth_aware_fill_accounting_caps_low_depth_order(self) -> None:
        # Requesting $30 at 0.60 taker price -> 48 whole contracts requested, only 12 contracts available
        dfill = compute_depth_fill(stake_usd=30.0, taker_price=0.60, available_depth=12)
        self.assertEqual(dfill["available_depth"], 12)
        self.assertAlmostEqual(dfill["requested_qty"], 48.0, places=3)
        self.assertAlmostEqual(dfill["executable_qty"], 12.0, places=3)
        self.assertAlmostEqual(dfill["fill_ratio"], 0.25, places=3)
        self.assertTrue(dfill["low_depth"])

        oid = self.ledger.place_paper_order(
            {
                "scan_id": "s_depth",
                "days_to_close": 10,
                "event_ticker": "KXRT-THINBOOK",
                "series_ticker": "KXRT",
                "movie_title": "Thin Book Film",
                "ticker": "KXRT-THINBOOK-65",
                "strike": 65.0,
                "side": "NO",
                "model_prob": 0.85,
                "market_mid_side": 0.58,
                "taker_price": 0.60,
                "maker_price": 0.56,
                "spread": 0.04,
                "yes_bid_depth": 12,
                "yes_ask_depth": 200,
                "embargo_status": "PRE_EMBARGO_WINDOW",
                "sleeve_id": SLEEVE_SHADOW_1STRIKE,
            }
        )
        self.assertIsNotNone(oid)
        row = self.ledger.con.execute(
            "SELECT n_contracts_taker, available_depth, requested_qty, executable_qty, fill_ratio, low_depth FROM paper_orders WHERE order_id = ?",
            [oid],
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(float(row[0]), 12.0, places=3)
        self.assertEqual(int(row[1]), 12)
        self.assertAlmostEqual(float(row[2]), 48.0, places=2)
        self.assertAlmostEqual(float(row[3]), 12.0, places=3)
        self.assertLess(float(row[4]), 1.0)
        self.assertTrue(bool(row[5]))


    def test_cash_guard_and_missing_depth(self):
        payload = dict(scan_id="s", event_ticker="evt", series_ticker="s", movie_title="film",
                       days_to_close=9, ticker="ticker", strike=65, model_prob=.9,
                       market_mid_side=.48, taker_price=.50, maker_price=.46,
                       embargo_status="PRE_EMBARGO_WINDOW")
        for side in ("YES", "NO"):
            for depth in (None, 0):
                self.assertIsNone(self.ledger.place_paper_order(dict(payload, side=side, available_depth=depth)))
        self.assertEqual(self.ledger.settle_open_orders(lambda _: {"status":"settled", "outcome_yes":1}), [])
        for i in range(38):
            self.ledger.place_paper_order(dict(payload, event_ticker=f"e{i}", side="YES", yes_ask_depth=500))
        exposure = self.ledger.get_portfolio_summary(SLEEVE_SHADOW_1STRIKE)["open_risk_usd"]
        self.assertLessEqual(exposure, 1000.)
        self.assertGreater(exposure, 999.)
        self.assertEqual(compute_depth_fill(75., .5, 1000)["executable_qty"], 144)

    def test_ladder_atomic_and_legacy_quarantine(self):
        meta = dict(scan_id="s", event_ticker="e", series_ticker="s", movie_title="film",
                    days_to_close=9, embargo_status="PRE_EMBARGO_WINDOW")
        leg = dict(ticker="a", strike=65, best_side="YES", model_prob_side=.85,
                   taker_cost=.50, maker_cost=.46, market_mid_side=.48, available_depth=100)
        self.assertEqual(self.ledger.place_ladder_orders(meta, [dict(leg, available_depth=0)]), [])
        with self.assertRaises(KeyError):
            self.ledger.place_ladder_orders(meta, [leg, {k:v for k,v in dict(leg,ticker="b").items() if k!="strike"}])
        self.assertFalse(self.ledger.has_order_for_event("e"))
        self.assertEqual(len(self.ledger.place_ladder_orders(meta, [leg])), 1)
        self.ledger.con.execute("UPDATE paper_orders SET cohort='legacy'")
        self.assertEqual(self.ledger.get_portfolio_summary()["open_orders"], 0)
        self.assertEqual(self.ledger.get_portfolio_summary()["legacy_orders"], 1)
        self.assertEqual(self.ledger.settle_open_orders(lambda _: {"status":"settled","outcome_yes":1}), [])

    def test_best_level_only(self):
        from rt_quant.ingestion.kalshi_live import fetch_market_orderbook
        levels = {"orderbook_fp": {"yes_dollars": [[.49, 10],[.5,5.9]], "no_dollars":[[.48,3],[.47,50]]}}
        with patch("rt_quant.ingestion.kalshi_live._get_json", return_value=levels):
            book = fetch_market_orderbook("t")
        self.assertEqual((book["yes_bid_depth"], book["yes_ask_depth"]), (5, 3))


class _StubPrior:
    def __init__(self, mean_score: float = 55.0, std_score: float = 15.0) -> None:
        self._dist = beta_from_mean_std(mean_score, std_score)

    def predict_dist(self, row: object) -> object:
        return self._dist


def _make_stub_bundle() -> S3TrainedBundle:
    return S3TrainedBundle(
        trained_at="2026-12-21T00:00:00Z",
        movies_mtime=0.0,
        n_train_movies=100,
        n_cal_contracts=80,
        cat_model=_StubPrior(50.0, 15.0),  # type: ignore[arg-type]
        ridge_model=_StubPrior(52.0, 15.0),  # type: ignore[arg-type]
        theta=(-0.45, 1.15, 0.35, 0.0, 0.0),
        hist_movies_tail=pd.DataFrame(),
        model_version="v1_cat_ridge",
        theta_m2=(-0.45, 1.15),
        cal_source="oos_parquet",
        cal_as_of_ts=1790000000,
    )


def _sample_live_event() -> dict:
    return {
        "event_ticker": "KXRT-SAMPLE",
        "series_ticker": "KXRT",
        "movie_title": "Sample Pre-Embargo Film",
        "release_date": "2027-02-15",
        "close_ts": int(datetime.now(timezone.utc).timestamp()) + 864000,
        "days_to_close": 10.0,
        "markets": [
            {
                "ticker": "KXRT-SAMPLE-60",
                "strike": 60.0,
                "yes_bid": 0.48,
                "yes_ask": 0.52,
                "mid_price": 0.50,
                "yes_bid_depth": 15,  # Low depth for BUY NO (requests ~57 contracts)
                "yes_ask_depth": 200,
                "volume": 500.0,
                "open_interest": 100.0,
            },
            {
                "ticker": "KXRT-SAMPLE-70",
                "strike": 70.0,
                "yes_bid": 0.36,
                "yes_ask": 0.40,
                "mid_price": 0.38,
                "yes_bid_depth": 300,  # Deep book for BUY NO
                "yes_ask_depth": 300,
                "volume": 400.0,
                "open_interest": 80.0,
            },
        ],
    }


class TestPhase4LiveSafetyAndPortfolios(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "paper_ledger.duckdb"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_rt_unverified_fails_closed_no_orders(self) -> None:
        stub_bundle = _make_stub_bundle()
        event = _sample_live_event()
        frow = pd.Series({"hype_base_divergence": 0.0, "is_festival_premiere": 0})

        with (
            patch("rt_quant.execution.scanner.fetch_market_orderbook",
                  side_effect=lambda t: dict(next(m for m in event["markets"] if m["ticker"] == t),
                                             fetched_at=datetime.now(timezone.utc).isoformat())),
            patch("rt_quant.execution.scanner.fetch_open_rt_events", return_value=[event]),
            patch("rt_quant.execution.scanner.fetch_market_candles", return_value=[]),
            patch(
                "rt_quant.execution.scanner.fetch_rt_review_status",
                return_value={"critic_review_count": 0, "rt_score_live": None, "rt_url": None, "checked": False},
            ),
            patch.object(S3LiveScorer, "load_or_train", return_value=stub_bundle),
            patch.object(S3LiveScorer, "build_live_features_batch", return_value={"KXRT-SAMPLE": frow}),
        ):
            # Attach bundle so score_event uses it directly
            orig_score = S3LiveScorer.score_event

            def _score_with_bundle(self_scorer, *args, **kwargs):
                self_scorer.bundle = stub_bundle
                return orig_score(self_scorer, *args, **kwargs)

            with patch.object(S3LiveScorer, "score_event", _score_with_bundle):
                res = run_live_scan(
                    ledger_path=self.db_path,
                    skip_youtube=True,
                    enrich_meta=False,
                    with_orderbooks=True,
                )

        self.assertEqual(res["n_orders_logged"], 0)
        with PaperLedger(self.db_path) as ledger:
            n_orders = ledger.con.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0]
            self.assertEqual(n_orders, 0)
            snaps = ledger.con.execute(
                "SELECT embargo_status, s3_eligible, reject_reason FROM live_market_snapshots"
            ).fetchall()
            self.assertEqual(len(snaps), 2)
            for emb, elig, reason in snaps:
                self.assertEqual(emb, "RT_UNVERIFIED")
                self.assertFalse(bool(elig))
                self.assertEqual(reason, "rt_status_unverified")

    def test_three_frozen_portfolios_and_depth_logged(self) -> None:
        stub_bundle = _make_stub_bundle()
        event = _sample_live_event()
        frow = pd.Series({"hype_base_divergence": 0.0, "is_festival_premiere": 0})

        with (
            patch("rt_quant.execution.scanner.fetch_market_orderbook",
                  side_effect=lambda t: dict(next(m for m in event["markets"] if m["ticker"] == t),
                                             fetched_at=datetime.now(timezone.utc).isoformat())),
            patch("rt_quant.execution.scanner.fetch_open_rt_events", return_value=[event]),
            patch("rt_quant.execution.scanner.fetch_market_candles", return_value=[]),
            patch(
                "rt_quant.execution.scanner.fetch_rt_review_status",
                return_value={
                    "critic_review_count": 0,
                    "rt_score_live": None,
                    "rt_url": "https://www.rottentomatoes.com/m/sample",
                    "checked": True,
                },
            ),
            patch.object(S3LiveScorer, "load_or_train", return_value=stub_bundle),
            patch.object(S3LiveScorer, "build_live_features_batch", return_value={"KXRT-SAMPLE": frow}),
        ):
            orig_score = S3LiveScorer.score_event

            def _score_with_bundle(self_scorer, *args, **kwargs):
                self_scorer.bundle = stub_bundle
                return orig_score(self_scorer, *args, **kwargs)

            with patch.object(S3LiveScorer, "score_event", _score_with_bundle):
                res = run_live_scan(
                    ledger_path=self.db_path,
                    skip_youtube=True,
                    enrich_meta=False,
                    with_orderbooks=True,
                )

        self.assertGreaterEqual(res["n_orders_logged"], 4)
        with PaperLedger(self.db_path) as ledger:
            orders_df = ledger.con.execute(
                "SELECT sleeve_id, ticker, side, stake_usd, n_contracts_taker, available_depth, executable_qty, low_depth FROM paper_orders"
            ).df()
            sleeves_seen = set(orders_df["sleeve_id"].tolist())
            self.assertIn(SLEEVE_PORT_A, sleeves_seen)
            self.assertIn(SLEEVE_PORT_B, sleeves_seen)
            self.assertIn(SLEEVE_PRIMARY, sleeves_seen)
            self.assertIn(SLEEVE_SHADOW_1STRIKE, sleeves_seen)

            # PORT_A_FILTERED_NO picks strike 60 (no_taker=0.52, closest to 50c), capped to 15 available contracts
            pa = orders_df[orders_df["sleeve_id"] == SLEEVE_PORT_A].iloc[0]
            self.assertEqual(pa["ticker"], "KXRT-SAMPLE-60")
            self.assertEqual(pa["side"], "NO")
            self.assertEqual(int(pa["available_depth"]), 15)
            self.assertAlmostEqual(float(pa["executable_qty"]), 15.0, places=3)
            self.assertAlmostEqual(float(pa["n_contracts_taker"]), 15.0, places=3)
            self.assertTrue(bool(pa["low_depth"]))

            # S3_PURE_2STRIKE logs 2 strikes, total open risk <= 3% ($30.00)
            s3_2x = orders_df[orders_df["sleeve_id"] == SLEEVE_PRIMARY]
            self.assertEqual(len(s3_2x), 2)
            self.assertLessEqual(float(s3_2x["stake_usd"].sum()), 30.01)

    def synthetic_store(self) -> Path:
        """Twelve films with three strikes, six on either side of the cutoff."""
        root = Path(self.tmpdir.name)
        store = root / "pit_store"
        store.mkdir()
        movies, markets, bars = [], [], []
        for i in range(12):
            event = f"FILM{i}"
            close = datetime(2024, 1, 15, tzinfo=timezone.utc) + timedelta(days=30*i)
            score = 45 + (i * 7) % 35
            movies.append(dict(movie_id="kalshi:"+event, is_festival_premiere=0))
            for strike in (40, 60, 80):
                ticker = f"{event}-{strike}"
                markets.append(dict(ticker=ticker, event_ticker=event, expiration_value=score,
                                    result="yes" if score > strike else "no",
                                    settlement_ts=(close + timedelta(hours=1)).isoformat()))
                candles = [dict(ts=int(close.timestamp()) - h*86400, bid=1-strike/100,
                                ask=1.02-strike/100) for h in (14, 10, 7, 5)]
                bars.append(dict(ticker=ticker, event_ticker=event, close_time=close.isoformat(),
                                 title=f"Film {i}", floor_strike=strike, strike_type="greater", candles=candles))
        duckdb.from_df(pd.DataFrame(movies)).write_parquet(str(store / "movies.parquet"))
        (root / "kalshi_rt_markets.json").write_text(json.dumps(markets))
        (root / "kalshi_rt_candles.jsonl").write_text("\n".join(map(json.dumps, bars)))
        return store

    def test_live_s3_calibrator_uses_oof_not_insample_and_enforces_causality(self) -> None:
        store_dir = Path("data/pit_store")
        synthetic = not (store_dir / "movies.parquet").exists()
        if synthetic:
            store_dir = self.synthetic_store()

        cache_path = Path(self.tmpdir.name) / "test_model.pkl"
        scorer = S3LiveScorer(store_dir=store_dir, cache_path=cache_path)

        # Verify that full-history fundamental models' predict_dist is NEVER called during load_or_train
        with (
            patch(
                "rt_quant.models.live_s3.CatBoostDistributionalPrior.predict_dist",
                side_effect=AssertionError("In-sample CatBoost prediction used during calibration!"),
            ),
            patch(
                "rt_quant.models.live_s3.ExtraTreesDistributionalPrior.predict_dist",
                side_effect=AssertionError("In-sample ExtraTrees prediction used during calibration!"),
            ),
        ):
            bundle_full = scorer.load_or_train(force_retrain=True)

        self.assertEqual("phase6_oos_from_raw_settlements", bundle_full.cal_source)
        self.assertGreater(bundle_full.n_cal_contracts, 25)
        self.assertEqual(len(bundle_full.theta), 5)
        self.assertEqual(len(bundle_full.theta_m2), 2)

        # Enforce train_close_ts < entry_ts: an early cutoff must exclude later settled contracts
        early_ts = 1720000000  # ~2024-07-03
        bundle_early = scorer.load_or_train(force_retrain=True, as_of_ts=early_ts)
        self.assertLess(bundle_early.n_cal_contracts, bundle_full.n_cal_contracts)
        self.assertEqual(bundle_early.cal_as_of_ts, early_ts)
        if synthetic:
            self.assertEqual((bundle_early.n_cal_contracts, bundle_full.n_cal_contracts), (18, 36))


if __name__ == "__main__":
    unittest.main()

