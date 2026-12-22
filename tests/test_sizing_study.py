from types import SimpleNamespace
import unittest

from scripts.sizing_study import fractions, replay_sized


class TestSizing(unittest.TestCase):
    def test_edges(self):
        for gap in (None, float("nan"), -10, 0, 10):
            self.assertEqual(set(fractions(gap).values()), {.03})
        self.assertEqual(fractions(20)["Light"], .03)
        self.assertEqual(fractions(20)["Half"], .03)
        self.assertEqual(fractions(30)["Steps"], .0225)
        self.assertEqual(fractions(31), dict(A=.03, Light=.0225, Half=.015, Steps=.015))

    def test_sizing_uses_only_prior_settlements(self):
        rows = [SimpleNamespace(event_id=e, title=e, ticker=e, movie_id=e,
                                entry_ts=t, close_ts=t+9, label_ts=t+10,
                                outcome_yes=0, yes_bid=.50, mid_price=.51, strike=60)
                for e, t in zip("abc", [100,110,111])]
        d = {r.event_id: dict(fractions=fractions(21), gap_cents=21) for r in rows}
        _, baseline = replay_sized(rows, d, "A")
        stats, half = replay_sized(rows[::-1], d, "Half")
        self.assertEqual(half[0]["qty"], half[1]["qty"])
        self.assertGreater(half[2]["qty"], half[1]["qty"])
        self.assertLessEqual(half[0]["stake"], 150)
        self.assertGreater(baseline[0]["stake"], 299)
        self.assertEqual([t["ticker"] for t in half], [t["ticker"] for t in baseline])
        self.assertAlmostEqual(stats["ending_equity"], 10000 + sum(t["pnl"] for t in half))
        self.assertEqual(stats["reduced"], 3)
