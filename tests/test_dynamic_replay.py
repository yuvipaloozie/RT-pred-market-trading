import unittest

from scripts.dynamic_replay import replay, STRATEGIES


def quote(event="A", day=14, strike=60, entry=None, **changes):
    entry = entry if entry is not None else (20-day)*86400
    row = dict(event_id=event, movie_id=event, title=event, ticker=f"{event}-{strike}",
               strike=strike, entry_ts=entry, close_ts=entry+day*86400,
               snapshot_ts=entry, label_ts=21*86400, horizon_days=day,
               outcome_yes=0, yes_bid=.50, yes_ask=.54, p_s3=.25, embargo_proxy_ok=True)
    row.update(changes)
    return row


class TestDynamicReplay(unittest.TestCase):
    def test_independent_first_eligible_scan(self):
        rows = [quote(day=7), quote(day=11), quote(day=12, p_s3=.52),
                quote(day=13, embargo_proxy_ok=False), quote(day=14, yes_ask=.60)]
        for s in STRATEGIES:
            summary, trades = replay(rows,s)
            self.assertEqual(summary["n_trades"], 1)
            self.assertEqual(trades[0]["horizon_days"], 12 if s.startswith("A") else 11)

    def test_caps_include_fees_and_order_rounding(self):
        rows = [quote(strike=k) for k in [65, 55, 60]]
        for s in STRATEGIES:
            summary, trades = replay(rows,s)
            self.assertEqual([t["strike"] for t in trades],
                             [55] if s.endswith("1") else [55,60])
            self.assertLessEqual(summary["peak_locked"], 600 if s=="S3-L" else 300)
            self.assertGreater(summary["peak_locked"], 598 if s=="S3-L" else 298)
            self.assertEqual(summary["film_wins"], 1)
            for t in trades:
                self.assertAlmostEqual(t["price"]*t["qty"]+t["fee"], t["stake"])

    def test_strict_cash_timing(self):
        rows = [quote("A",entry=1,label_ts=20), quote("B",entry=20,label_ts=50),
                quote("C",entry=21,label_ts=60)]
        summary, trades = replay(rows, "A1")
        self.assertEqual(trades[0]["qty"],trades[1]["qty"])
        self.assertGreater(trades[2]["qty"],trades[1]["qty"])
        self.assertEqual(summary["max_open"], 2)
        self.assertAlmostEqual(summary["ending_equity"],10000+sum(t["pnl"] for t in trades))
        many = [quote(str(i)) for i in range(45)]
        self.assertLessEqual(replay(many,"A1")[0]["peak_locked"], 10000)

    def test_invalid_inputs(self):
        for row in (quote(snapshot_ts=9999999), quote(snapshot_ts=0),
                    quote(yes_bid=float("nan")), quote(day=4), quote(yes_ask=.50),
                    quote(embargo_proxy_ok=float("nan"))):
            self.assertFalse(replay([row],"A1")[1])
        for rows in ([quote(),quote()], [quote(label_ts=1)], [quote(s3_train_ts=6*86400)]):
            with self.assertRaises(ValueError):
                replay(rows,"S3-1")

    def test_rank_by_ev_roi_not_dollar_edge(self):
        # First has higher dollar edge, second has higher return per dollar.
        rows = [quote(strike=55,yes_bid=.25,yes_ask=.29,p_s3=.10),
                quote(strike=60,yes_bid=.37,yes_ask=.41,p_s3=.52)]
        t = replay(rows,"S3-1")[1][0]
        self.assertEqual((t["side"], t["strike"]), ("YES",60))

    def test_slippage_after_decision_and_depth(self):
        rows = [quote()]
        baseline = replay(rows,"S3-1",depth=10)[1][0]
        slipped = replay(rows,"S3-1",depth=10,slip=1)[1][0]
        self.assertEqual(slipped["qty"],10)
        self.assertAlmostEqual(slipped["price"]-baseline["price"],.01)
        self.assertLess(slipped["pnl"], baseline["pnl"])
        self.assertFalse(replay(rows,"S3-1",depth=0)[1])
        # At depth one the fee rounds to 2 cents and eliminates a borderline edge.
        self.assertFalse(replay([quote(p_s3=.452)],"S3-1",depth=1)[1])
