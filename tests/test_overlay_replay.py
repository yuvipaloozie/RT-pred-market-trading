import unittest

from scripts.dynamic_replay import replay as original
from scripts.overlay_replay import replay, size_factor


def row(strike, day=14, event="a", **fields):
    entry = (15-day)*86400
    r = dict(strike=strike, ticker=f"{event}-{strike}", movie_id=event, title=event,
        event_id=event, entry_ts=entry, snapshot_ts=entry, label_ts=16*86400,
        close_ts=15*86400, horizon_days=day, yes_bid=.5, yes_ask=.53, outcome_yes=0,
        p_film_yes=.8, film_cold=False, p_s3=.25, embargo_proxy_ok=True)
    return dict(r, **fields)


class TestOverlay(unittest.TestCase):
    def test_strict_breakpoints(self):
        for policy, points in (("Light",[1,1,.75,.75]), ("Half",[1,1,.5,.5]),
                               ("Steps",[1,.75,.75,.5])):
            self.assertEqual([size_factor(policy,x) for x in (10,20,30,31)],points)
            self.assertEqual(size_factor(policy,None),1)

    def test_a2_identity_and_compounding(self):
        rows = [row(60),row(65),row(70,event="b",entry_ts=17*86400,snapshot_ts=17*86400,
                close_ts=31*86400,label_ts=32*86400,film_cold=True)]
        expected,book = original(rows,"A2")
        actual,trades = replay(rows,"A2")
        self.assertEqual(expected,{k:actual[k] for k in expected})
        self.assertEqual(book,[{k:t[k] for k in book[0]} for t in trades])
        stats,reduced = replay(rows,"Half")
        self.assertLess(reduced[-1]["qty"],trades[-1]["qty"])
        self.assertEqual(reduced[-1]["multiplier"],1)
        self.assertAlmostEqual(stats["net_pnl"],sum(t["pnl"] for t in reduced))

    def test_fee_gap_and_no_redistribution(self):
        rows = [row(55,p_film_yes=.69), row(65,film_cold=True), row(70)]
        _,base = replay(rows,"A2")
        _,half = replay(rows,"Half")
        self.assertAlmostEqual(half[0]["gap_cents"],20.75)
        self.assertIsNone(half[1]["gap_cents"])
        self.assertEqual(half[1]["qty"],base[1]["qty"])
        self.assertLessEqual(half[0]["stake"],75)
        self.assertEqual([t["strike"] for t in half],[55,65])
        self.assertEqual(replay(rows,"A2",multiplier=0)[1],[])
        self.assertEqual(replay(rows,"A2",multiplier=.5)[1][0]["qty"],half[0]["qty"])

    def test_no_before_ranking_and_scan(self):
        rows = [row(50,p_s3=.99),row(55,p_s3=.98),row(60,day=12),
                row(65,day=12),row(55,day=12,p_s3=.99),row(50,day=12,p_s3=.98)]
        stats,book = replay(rows,"S3-NO")
        self.assertEqual([(t["strike"],t["side"]) for t in book],[(60,"NO"),(65,"NO")])
        self.assertEqual(stats["films"],1)
        self.assertLessEqual(stats["peak_locked"],300)
        self.assertEqual(replay(rows[:2],"S3-NO")[0]["opportunities"],1)

    def test_unfilled_slot_remains_cash(self):
        rows = [row(60),row(65,yes_bid=.08,yes_ask=.1)]
        _,book = replay(rows,"A2",slip=8)
        self.assertEqual(len(book),1)
        self.assertLessEqual(book[0]["stake"],150)
