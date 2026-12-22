"""Network-free fixtures for supplementary historical comparisons."""
import unittest
import pandas as pd

from scripts.four_stress import paired_blocks, random_strikes, simulate


def quote(strike=50, event="a", outcome=0, day=14, **fields):
    ts = (20-day)*86400
    return dict(dict(strike=strike,event_id=event,movie_id=event,title=event,ticker=f"{event}-{strike}",
        yes_bid=.50,yes_ask=.55,horizon_days=day,entry_ts=ts,snapshot_ts=ts,close_ts=20*86400,
        label_ts=21*86400,outcome_yes=outcome,embargo_proxy_ok=True,p_s3=.2),**fields)


class TestStress(unittest.TestCase):
    def test_common_block_keeps_legs_and_abstentions(self):
        closes = dict(a=1,b=2,c=3)
        books = dict(A2=[dict(event_id="a",pnl=2),dict(event_id="a",pnl=-1)],
                     Price=[dict(event_id="b",pnl=7)])
        test = paired_blocks(closes,books,draws=200)[0]
        self.assertEqual(test["blocks"],1)
        self.assertEqual(test["mean"],2)
        self.assertEqual(test["ci"],[2.,2.])
        self.assertEqual(test["p_holm"],1.)

    def test_cold_starts_and_edge(self):
        panel = pd.DataFrame([quote(),quote(event="b")])
        forecasts = panel[["entry_ts","ticker"]].assign(no_ask=.50,n_train=[19,20],Price=.46)
        self.assertEqual(simulate(panel,forecasts,"Price")[0]["films"],1)
        self.assertEqual(simulate(panel,forecasts,"Price",edge=1)[0]["films"],2)

    def test_conditional_placebo_and_depth(self):
        panel = pd.DataFrame([quote(),quote(strike=60)])
        _,book = simulate(panel,None,"A2",depth=100)
        self.assertEqual([t["qty"] for t in book],[100,100])
        draws = random_strikes(panel,book,draws=100)
        self.assertEqual(draws["random_mean"],draws["actual"])
        with self.assertRaises(ValueError):
            random_strikes(panel.iloc[:1],book,draws=10)

    def test_slip_and_timing_after_spread_filter(self):
        panel = pd.DataFrame([quote(),quote(day=10,yes_ask=.52)])
        _,first = simulate(panel,None,"A2",slip=2)
        _,late = simulate(panel,None,"A2",spread=3)
        self.assertEqual((first[0]["horizon_days"],first[0]["price"]),(14,.52))
        self.assertEqual((late[0]["horizon_days"],late[0]["price"]),(10,.50))
