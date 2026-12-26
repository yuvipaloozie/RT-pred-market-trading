import unittest

import numpy as np
import pandas as pd

from scripts.edge_frequency import attach, calendar, contrasts, lagged_counts, listing_dates, stats


class FrequencyTests(unittest.TestCase):
    def test_prior_window_ignores_own_future_same_day_and_old_listings(self):
        opens = listing_dates(pd.DataFrame([
            dict(event_ticker=e, title=title, open_time=f"2025-01-{day:02d}T00:00:00Z")
            for e, day, title in [
                ("old", 1, "Old"), ("own", 2, "Own"), ("own", 4, "Own"),
                ("boundary", 2, "Film"), ("recent", 29, "Other"), ("tv", 20, "Series Season 2"),
                ("today", 30, "Today"), ("future", 31, "Tomorrow")
            ]
        ]))
        first = pd.Series([pd.Timestamp("2025-01-30T12:00Z")], index=["own"])
        self.assertEqual(lagged_counts(first, opens).iloc[0], 2)

    def test_no_trade_is_zero_and_two_legs_are_one_film(self):
        first = pd.Series(pd.to_datetime(["2025-01-01", "2025-01-08"], utc=True), index=["a", "b"])
        trades = [dict(event_id="a", stake=10, pnl=v, entry_ts=first.a.timestamp()) for v in (5,-1)]
        frame = attach(first, trades).assign(first=first)
        summary = stats(frame)
        self.assertEqual(summary["films"], 1)
        self.assertEqual(summary["per_opportunity"], 2)
        self.assertEqual(summary["roi_pct"], 20)
        annual, rolling = calendar(frame, first, first.a, first.a+pd.Timedelta(days=363))
        self.assertEqual(annual[0]["net_pnl"], 4)
        self.assertEqual(rolling[-1]["opportunities"], 2)
        trades[0]["entry_ts"] -= 1
        with self.assertRaises(ValueError):
            attach(first, trades)

    def test_adjusted_slope_removes_linear_trend(self):
        dates = pd.date_range("2024-01-01", periods=84, freq="7D", tz="UTC")
        high = np.arange(len(dates)) % 3 == 0
        frame = pd.DataFrame(dict(first=dates, high=high, stake=100.,
                                  pnl=np.arange(len(dates)) * .5 + high * 3.))
        result = contrasts(frame, dates[0], dates[-1], 4, draws=500)
        self.assertAlmostEqual(result["adjusted"]["per_opportunity"], 3.)
        self.assertAlmostEqual(result["delta"]["per_opportunity"], 2.25)
        self.assertAlmostEqual(result["delta"]["roi_pct"], 2.25)

