import unittest

import pandas as pd

from scripts.veto_study import holm, sign_tests, study, vetoes


class TestVetoStudy(unittest.TestCase):
    def test_threshold_and_cold_start(self):
        self.assertEqual(vetoes(dict(model="cold_start")), (None, []))
        warm = dict(model="cat60_ridge40", cost=.7, fundamental_no=.5)
        self.assertEqual(vetoes(warm)[1], [0, 10])
        warm["fundamental_no"] = .499
        self.assertEqual(vetoes(warm)[1], [0, 10, 20])
        with self.assertRaises(ValueError):
            vetoes(dict(warm, model="lag365"))

    def test_veto_never_substitutes_a_strike(self):
        frame = pd.DataFrame([
            dict(title="Test", ticker=str(k), event_id=e, movie_id=e, strike=k,
                 entry_ts=100, close_ts=190, label_ts=200, snapshot_ts=90, max_train_ts=70,
                 outcome_yes=1, mid_price=p+.01, yes_bid=p, yes_ask=p+.02, p_m2=.40, p_m3=.99)
            for e, k, p in [("e", 50,.56), ("e",55,.50), ("outside",80,.90)]])
        forecast = dict(model="cat60_ridge40",entry_ts=100,max_train_ts=80,
                        feature_cutoff_ts=100,p_yes={"50":.10,"55":.85})
        results, pairs, books, decisions = study(frame, {"e":forecast, "outside":forecast}, 7)
        self.assertEqual(books["A"][0]["ticker"], "55")
        self.assertGreater(books["A"][0]["qty"], 100)
        self.assertFalse(books["V20"])
        self.assertEqual(results[3]["avoided_losses"], 1)
        self.assertEqual(pairs[2]["mean"], -decisions[0]["baseline_pnl"]/2)
        self.assertEqual(books["A"], books["V40"])

    def test_two_week_exact_null_and_holm(self):
        frame = pd.DataFrame(dict(event_id=["x","y"], close_ts=[1,900000]))
        book = [dict(event_id=e, pnl=5) for e in frame.event_id]
        p = sign_tests(frame.itertuples(), book, [])
        self.assertEqual(p["p_raw"], .5)
        self.assertEqual(p["sign_p_raw"], .5)
        rows = [{"p":x} for x in [.01,.012,.9]]
        holm(rows, "p", "q")
        self.assertEqual([r["q"] for r in rows], [.03,.03,.9])

