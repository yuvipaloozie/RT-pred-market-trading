"""Dashboard contract checks using temporary reports only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rt_quant.app import api_server


class DashboardReportTests(unittest.TestCase):
    def test_forward_report_distinguishes_missing_from_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forward.json"
            with patch.object(api_server, "FORWARD_PATH", path):
                self.assertEqual(api_server._forward_report()["status"], "missing")
                report = dict(status="empty", completed=0, opportunities=0, minimum_events=50)
                path.write_text(json.dumps(report))
                self.assertEqual(api_server._forward_report(), report)
                report["completed"] = 2
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    api_server._forward_report()

    def test_replay_rejects_inconsistent_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.json"
            with patch.object(api_server, "PHASE6_PATH", path):
                self.assertIn("error", api_server._phase6_report())
                primary = dict(strategy="M3", capital=2500, horizon=7, n_trades=1, wins=1, ending_equity=2510)
                trade = dict(entry_ts=1, close_ts=2, label_ts=3, pnl=10, win=1, equity=2510)
                run = dict(capital=2500, horizon=7, results=[primary], trades=[trade], run_id="test")
                path.write_text(json.dumps(run))
                self.assertEqual(api_server._phase6_report()["primary"], primary)
                trade["equity"] = 2520
                path.write_text(json.dumps(run))
                self.assertIn("error", api_server._phase6_report())
