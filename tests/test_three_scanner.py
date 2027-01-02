"""Offline public quote and decision tests for the prospective paper desk."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import three_scanner as scanner


NOW = 1_800_000_000
DAY = scanner.DAY
CLOSE = NOW+10*DAY
CHECKS = {("film","Title",CLOSE):dict(rt_checked=True,reviews=0,festival=False)}
STATE = dict(decisions=[],trades=[],last_scan=None)


def markets(ts=NOW,close=CLOSE,ask=.53):
    return {"film":("Title",close,[dict(ticker="KXRT-TEST",strike=65,yes_bid=.51,yes_ask=ask,
        mid_price=(.51+ask)/2,snapshot_ts=ts,close_ts=close,yes_bid_depth=10)])}


def forecast(rows, article):
    for row in rows:
        row.p_s3 = .35
    return dict(film_train_ts=NOW-1,s3_train_ts=NOW-1)


class ScannerTests(unittest.TestCase):
    def test_entry_copies_and_half_kelly(self):
        with patch.object(scanner,"_forecast",side_effect=forecast) as model:
            items = scanner.decisions(markets(),STATE,CHECKS,{}, {},NOW,[])
        model.assert_called_once()
        self.assertEqual([d["strategy"] for d in items],["A2","A2-Protected","S3-NO","S3-NO-6"])
        self.assertEqual(items[0]["legs"],items[1]["legs"])
        self.assertEqual(items[0]["legs"][0]["price"],.49)
        self.assertEqual(items[2]["legs"][0]["prob"],.65)
        self.assertEqual(items[2]["legs"][0]["fraction"],.03)
        self.assertEqual(items[3]["legs"],[dict(items[2]["legs"][0],fraction=.06,weight=6000)])
        weak = SimpleNamespace(strike=55,ticker="weak",yes_bid=.65,yes_ask=.67,
                               p_s3=.603,entry_ts=NOW,snapshot_ts=NOW,embargo_proxy_ok=True)
        leg, = scanner._rank([weak],"S3-NO")
        eff = .35+.07*.35*.65
        self.assertEqual(leg["weight"],round(50000*(.397-eff)/(1-eff)))
        self.assertLess(leg["fraction"],.03)
        self.assertEqual(scanner._rank([weak],"S3-NO-6"),[leg])
        weak.p_s3 = .61
        self.assertEqual(scanner._rank([weak],"S3-NO"),[])
        weak.p_s3 = .95
        self.assertEqual(scanner._rank([weak],"S3-NO-6"),[])

    def test_review_gate_and_failed_model(self):
        with patch.object(scanner,"_forecast",side_effect=FileNotFoundError) as model:
            gated = scanner.decisions(markets(),STATE,{}, {}, {},NOW,[])
            self.assertFalse(any(d["legs"] for d in gated))
            model.assert_not_called()
            warnings = []
            no_model = scanner.decisions(markets(),STATE,CHECKS,{}, {},NOW,warnings)
        self.assertEqual([len(d["legs"]) for d in no_model],[1,1,0,0])
        self.assertIn("unavailable",warnings[0])

    def test_outside_window_is_marked_without_entry(self):
        late = markets(close=NOW+DAY)
        items = scanner.decisions(late,STATE,{}, {}, {},NOW,[])
        self.assertFalse(any(d["legs"] for d in items))
        quotes,settlements = scanner._monitor(STATE,late,[])
        self.assertEqual(quotes[0]["no_bid"],.47)
        self.assertFalse(settlements)

    def test_missing_and_one_sided_positions(self):
        state = dict(STATE,trades=[dict(status="open",ticker="HELD",close_ts=CLOSE)])
        with patch.object(scanner.time,"time",return_value=NOW), patch.object(
                scanner.k,"fetch_market_status",return_value=dict(status="active",yes_ask=.812)) as status:
            quotes,settlements = scanner._monitor(state,{},[])
            self.assertEqual(quotes[0]["no_bid"],.18)
            self.assertFalse(settlements)
            status.return_value = dict(status="finalized",result="yes",settled_at="2027-01-01T00:00:00Z")
            self.assertEqual(scanner._monitor(state,{},[])[1][0]["result"],"yes")
            status.return_value = dict(status="finalized",result="yes",settled_at="2099-01-01T00:00:00Z")
            warnings = []
            self.assertEqual(scanner._monitor(state,{},warnings),([],[]))
            self.assertTrue(warnings)

    def test_daily_preview_and_outage_do_not_duplicate_entries(self):
        with TemporaryDirectory() as tmp, patch.object(scanner.time,"time",return_value=NOW) as clock, \
                patch.object(scanner.feed,"discover",return_value=markets()) as discover, \
                patch.object(scanner,"_research",return_value=(CHECKS,{},{})), \
                patch.object(scanner,"_forecast",side_effect=forecast):
            db = Path(tmp)/"book.sqlite3"
            self.assertEqual(len(scanner.scan(db=db,preview=True)),4)
            self.assertFalse(db.exists())
            state = scanner.scan(db=db,daily=True)
            self.assertEqual(len(state["trades"]),4)
            self.assertEqual(scanner.scan(db=db,daily=True)["scans"],1)
            discover.side_effect = RuntimeError("unavailable")
            clock.return_value = NOW+DAY
            with patch.object(scanner.k,"fetch_market_status",return_value=dict(status="active",yes_ask=.85)):
                state = scanner.scan(db=db,daily=True)
            self.assertEqual(state["scans"],2)
            self.assertTrue(state["last_scan"]["meta"]["warnings"])
            clock.return_value = NOW+2*DAY
            with patch.object(scanner.k,"fetch_market_status",return_value=dict(status="active",yes_ask=.9)):
                state = scanner.scan(db=db,daily=True)
            self.assertEqual(state["accounts"]["A2"]["open_trades"],1)
            self.assertEqual(state["accounts"]["A2-Protected"]["open_trades"],0)
            self.assertEqual(state["accounts"]["S3-NO"]["open_trades"],0)
            self.assertEqual(state["accounts"]["S3-NO-6"]["open_trades"],0)
