import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from scripts import phase6_forward as forward


class TestForward(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/"forward.duckdb"
        self.enterContext(patch.object(forward, "DB", self.db))
        self.enterContext(patch.object(forward, "DATA", self.db.parent))
        self.clock = self.enterContext(patch.object(forward, "now"))
        self.clock.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.config = self.enterContext(patch.object(forward, "protocol"))
        self.config.return_value = dict(minimum_events=50, minimum_weeks=10)
        self.scan = self.enterContext(patch.object(forward, "run_live_scan"))

    def test_isolation_abstentions_and_dedupe(self):
        def fake(**kwargs):
            self.assertEqual(kwargs["ledger_path"], self.db)
            self.assertTrue(kwargs["skip_youtube"])
            with forward.PaperLedger(self.db) as ledger:
                for event in ("a","b","b"):
                    ledger.con.execute("""
                        INSERT INTO live_market_snapshots
                            (scan_id, scanned_at, event_ticker, series_ticker, movie_title,
                            ticker,close_ts,embargo_status,strike)
                        VALUES ('p6_a','date',?,'S','Title','T',1,'PRE_EMBARGO_WINDOW',50)
                    """, [event])
                oid = ledger.place_paper_order(dict(
                    scan_id="p6_a", event_ticker="a", series_ticker="S", movie_title="Title",
                    ticker="T", side="NO", model_prob=.8, taker_price=.5, maker_price=.47,
                    market_mid_side=.49, strike=50, days_to_close=10,
                    embargo_status="PRE_EMBARGO_WINDOW", available_depth=2))
                self.assertTrue(oid)
            return dict(scan_id="p6_a", n_markets=3, n_events=2)

        self.scan.side_effect = fake
        first = forward.run("scan")
        self.assertEqual(first["opportunities"], 2)
        self.assertEqual(first["completed"], 1)
        self.assertEqual(first, forward.run("scan"))
        self.scan.assert_called_once()
        with forward.PaperLedger(self.db) as ledger:
            ledger.settle_open_orders(lambda _: dict(status="settled", outcome_yes=0))
        report = forward.run("report")
        self.assertEqual(report["completed"], 2)
        self.assertAlmostEqual(report["paired"]["NO"]["mean"], .48)
        self.assertFalse(report["sample_ready"])
        self.assertIsNone(report["paired"]["M2"]["ci"])

    def test_failure_then_drift(self):
        self.scan.side_effect = TimeoutError("private")
        with self.assertRaises(TimeoutError):
            forward.run("scan")
        self.assertEqual(forward.run("report")["failure"], "TimeoutError")
        self.clock.return_value = datetime(2026, 1, 2, tzinfo=timezone.utc)
        self.config.return_value["minimum_events"] = 2
        with self.assertRaisesRegex(RuntimeError, "drift"):
            forward.run("scan")
        result = json.loads(self.db.with_suffix(".json").read_text())
        self.assertEqual(result["failure"], "protocol_drift")
        self.scan.assert_called_once()

    def test_empty_is_not_zero_profit_evidence(self):
        self.scan.return_value = dict(scan_id="p6_b", n_events=0, n_markets=0)
        result = forward.run("scan")
        self.assertEqual(result["status"], "empty")
        self.assertIsNone(result["paired"]["M2"])
