"""Exercise only disposable, local SQLite paper accounts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.four_ledger import DAY, STRATEGIES, open_positions, record_scan, snapshot

NOW = 1_800_000_000


def signal(event="movie", strategy="A2", **overrides):
    leg = dict(ticker=event+"-60",strike=60,side="NO",price=.50,depth=1,
               quote_ts=NOW,fraction=.03,prob=.75,edge=.2325)
    return dict(dict(strategy=strategy,event_id=event,title=event,close_ts=NOW+7*DAY,
                     reason="qualified",legs=[leg],meta={"rt_checked":True,"reviews":0}),**overrides)


def result(ticker="movie-60",side="no",ts=NOW+7*DAY):
    return dict(ticker=ticker,status="finalized",result=side,settlement_ts=ts)


class TestFourLedger(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name)/"four.sqlite3"

    def scan(self,scan_id,rows,ts=NOW,results=()):
        return record_scan(scan_id,ts,rows,results,db=self.db,metadata={"tag":scan_id})

    def test_accounts_rounded_fee_and_restart(self):
        self.assertIsNone(snapshot(self.db)["last_scan"])
        self.assertFalse(self.db.exists())
        data = self.scan("one",[signal(strategy=s) for s in STRATEGIES])
        self.assertEqual(data,snapshot(self.db))
        self.assertEqual(len(open_positions(self.db)),4)
        for t in data["trades"]:
            self.assertEqual((t["qty"],t["fee"],t["stake"]),(579,10.14,299.64))
            self.assertGreater(t["qty"], t["depth"])
            a = data["accounts"][t["strategy"]]
            self.assertEqual((a["cash"],a["equity"],a["locked"]),(9700.36,10000,299.64))
        self.assertEqual(data["last_scan"]["meta"],{"tag":"one"})
        self.assertEqual(self.scan("one",[]),data)
        later = self.scan("two",[signal()],NOW+1)
        d = later["last_scan"]["decisions"][0]
        self.assertEqual((d["status"],d["reason"],d["ledger_reason"]),
                         ("duplicate","qualified","already_entered"))
        self.assertEqual(len(later["trades"]),4)
        self.assertEqual(len(later["decisions"]),5)

    def test_ladder_partial_settlement_and_drawdown(self):
        row = signal()
        row["legs"][0]["fraction"] = .015
        row["legs"].append(dict(row["legs"][0],strike=70,ticker="movie-70"))
        first = self.scan("one",[row])
        self.assertLessEqual(first["accounts"]["A2"]["locked"],300)
        ts = NOW+7*DAY
        part = self.scan("two",[],ts,[result(side="yes")])
        self.assertEqual(part["accounts"]["A2"]["settled_films"],0)
        self.assertEqual(len(open_positions(self.db)),1)
        full = self.scan("three",[],ts,[result(side="yes"),result("movie-70")])
        a = full["accounts"]["A2"]
        self.assertEqual((a["settled_films"],a["wins"],a["losses"],a["locked"]),(1,1,1,0))
        self.assertAlmostEqual(a["net_pnl"],sum(t["pnl"] for t in full["trades"]))
        self.assertAlmostEqual(a["max_dd_pct"],-a["return_pct"])
        self.assertEqual(full["accounts"]["Price"]["cash"],10000)
        self.assertFalse(open_positions(self.db))

    def test_prior_settlements_only(self):
        self.scan("one",[signal()])
        ts = NOW+7*DAY
        data = self.scan("two",[signal("second",close_ts=ts+7*DAY)],ts,[result()])
        self.assertEqual(data["trades"][0]["qty"],579)
        self.assertEqual(data["trades"][1]["payout"],579)
        more = self.scan("three",[signal("third",close_ts=ts+7*DAY)],ts+1,[result()])
        self.assertGreater(more["trades"][0]["qty"],579)
        self.assertEqual(more["accounts"]["A2"]["net_pnl"],279.36)
        self.assertEqual(more["accounts"]["A2"]["wins"],1)

    def test_abstentions_and_actual_fee_check(self):
        edge = signal(strategy="S3-NO")
        edge["legs"][0].update(fraction=.0001,prob=.548)
        rows = [signal("no",legs=[],reason="no_price"),signal("late",close_ts=NOW+5*DAY-1),
                signal("reviews",meta=dict(rt_checked=False)),edge]
        out = self.scan("a",rows)
        self.assertEqual([d["ledger_reason"] for d in out["decisions"]],
                         ["no_price","outside_window","review_gate","fee_edge"])
        self.assertEqual(out["accounts"]["A2"]["abstentions"],3)
        self.assertEqual(out["accounts"]["S3-NO"]["abstentions"],1)
        self.assertFalse(out["trades"])
        nxt = self.scan("b",[signal("no")],NOW+60)
        self.assertEqual(nxt["accounts"]["A2"]["abstentions"],2)

    def test_atomic_failure_rolls_back_every_account_and_results(self):
        state = self.scan("one",[signal()])
        bad = signal("bad")
        bad["legs"][0]["fraction"] = .031
        ts = NOW+7*DAY
        bad["close_ts"] = ts+7*DAY
        with self.assertRaises(ValueError):
            self.scan("b",[signal("other",close_ts=ts+7*DAY),bad],ts,[result()])
        self.assertEqual(snapshot(self.db),state)
        with self.assertRaises(ValueError):
            self.scan("c",[],NOW+2,[result()])
        with self.assertRaises(ValueError):
            self.scan("d",[],NOW-1)
        future = signal("future")
        future["legs"][0]["quote_ts"] += 1
        with self.assertRaises(ValueError):
            self.scan("e",[future])
        self.assertEqual(snapshot(self.db),state)
        done = self.scan("f",[],ts,[result()])
        with self.assertRaises(ValueError):
            self.scan("g",[],ts+1,[result(side="yes")])
        self.assertEqual(snapshot(self.db),done)

    def test_concurrent_refreshes_one_entry(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i:self.scan(str(i),[signal()]),range(4)))
        ledger = snapshot(self.db)
        self.assertEqual(ledger["scans"],4)
        self.assertEqual(len(ledger["trades"]),1)
        self.assertEqual(len(ledger["decisions"]),4)
