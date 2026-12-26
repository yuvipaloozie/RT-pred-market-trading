"""Small deterministic UTC daily valuation examples without the raw archive."""
import unittest

from scripts.daily_marks import DAY, ladder, mark, metrics, replay


def trade(**changes):
    return dict(dict(ticker="example", snapshot_ts=10, entry_ts=20, close_ts=2*DAY,
                     label_ts=2*DAY+200, side="YES", price=.40, qty=10, fee=.17,
                     stake=4.17, pnl=5.83, win=1), **changes)


class DailyMarksTests(unittest.TestCase):
    def test_no_lookahead_even_at_close(self):
        book = ladder([dict(ts=DAY, bid=.1, ask=.2),
                       dict(ts=2*DAY+1, bid=.8, ask=.9),
                       dict(ts=10, bid=.6, ask=.9),
                       dict(ts=200, bid=.7, ask=.1)])
        self.assertEqual(mark(book,DAY-1,trade())[:2], (.75,.6))
        self.assertAlmostEqual(mark(book,DAY,trade())[0], .15)
        self.assertEqual(mark(book,2*DAY+100,trade())[1], .1)
        self.assertEqual(mark(book,2*DAY+100,trade())[2], "stale")

    def test_no_bid_uses_complement_of_ask(self):
        book = ladder([dict(ts=10,bid=.3,ask=.6)])
        no = trade(side="NO")
        mid,bid,tag,_ = mark(book,20,no)
        self.assertAlmostEqual(mid,.55)
        self.assertAlmostEqual(bid,.40)
        self.assertEqual(tag,"fresh")
        self.assertEqual(mark(ladder([]),20,no),(.40,.40,"fallback",None))

    def test_open_position_fee_and_final_payout(self):
        quotes = {"example":ladder([dict(ts=10,bid=.4,ask=.5)])}
        a = replay([trade()],quotes,range(4))
        self.assertEqual(a["coverage"]["stale"],1)
        self.assertEqual(a["cash"],[9995.83,9995.83,10005.83,10005.83])
        self.assertEqual(a["nav"],[10000.33,10000.33,10005.83,10005.83])
        self.assertEqual(a["bid_nav"][0],9999.83)
        self.assertEqual(a["settled_nav"][0],10000.)
        b = replay([trade(win=0,pnl=-4.17)],quotes,range(4))
        self.assertEqual(b["nav"][:2],a["nav"][:2])
        self.assertEqual(b["nav"][-1],9995.83)

    def test_duplicate_and_cost_guards(self):
        for legs in ([trade(),trade()],[trade(stake=4)]):
            with self.assertRaises(ValueError):
                replay(legs,{"example":ladder([])},range(4))

    def test_risk_includes_initial_balance(self):
        m = metrics([9000,10000],[9000,10000],["2025-01-01","2025-01-02"])
        self.assertAlmostEqual(m["max_dd_pct"],10.)
        self.assertAlmostEqual(m["return_pct"],0.)
        self.assertIsNone(m["weekly_sharpe"])

