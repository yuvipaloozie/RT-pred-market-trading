"""Unit tests for Phase 4 Live Paper-Trading Scanner, PaperLedger, and Kalshi Live parser."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rt_quant.execution.paper_ledger import (
    PaperLedger,
    S3_INITIAL_BANKROLL,
    S3_KELLY_MULT,
    S3_MAX_MOVIE_RISK_PCT,
    classify_embargo_status,
)
from rt_quant.ingestion.kalshi_live import is_rt_movie_series, parse_strike_from_market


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
        # Critical S3-Pure gates: RT review count > 0 and festival premiere
        self.assertEqual(classify_embargo_status(22.0, 0.0, critic_review_count=12), "POST_EMBARGO_RT_LIVE")
        self.assertEqual(classify_embargo_status(10.0, 0.0, is_festival_premiere=1), "FESTIVAL_REGIME_B")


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
        self.assertGreater(settled[0]["pnl_maker_usd"], settled[0]["pnl_taker_usd"])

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
        self.assertGreater(summary["open_risk_usd"], 29.5)
        # Shadow 1-strike sleeve remains completely independent
        self.assertEqual(self.ledger.get_portfolio_summary("S3_PURE_1STRIKE")["open_orders"], 0)


if __name__ == "__main__":
    unittest.main()
