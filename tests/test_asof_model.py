"""Leakage and deployment regression tests for the shared calibration path."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from rt_quant.models.phase6 import walk
from rt_quant.models.live_s3 import S3LiveScorer


class TestPhaseSixModel(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            dict(horizon_days=7, title=f"Film {i}", event_id=str(i), strike=k,
                 is_festival_premiere=0, entry_ts=i+100, label_ts=i+104,
                 actual_score=42+i, outcome_yes=int(42+i > k),
                 mid_price=(80-k+i)/100)
            for i in range(20) for k in (40, 50, 60)
        ])

    def test_future_labels_and_overlapping_events_do_not_change_predictions(self):
        p = walk(self.frame, 7, True)
        self.assertTrue((p.max_train_ts < p.entry_ts).all())
        altered = self.frame.copy()
        altered.loc[altered.label_ts >= 118, ["actual_score", "outcome_yes"]] = [0, 0]
        q = walk(altered, 7, True)
        cols = ["forecast_mean", "p_m2", "p_m3"]
        np.testing.assert_array_equal(p.loc[p.entry_ts <= 118, cols], q.loc[q.entry_ts <= 118, cols])

    def test_live_equals_replay(self):
        scorer = S3LiveScorer()
        with patch("rt_quant.models.phase6.load_quotes", return_value=self.frame):
            scorer.load_or_train(as_of_ts=119)
        p = walk(self.frame, 7, True).tail(3)
        markets = [dict(ticker=str(row.strike), strike=row.strike, yes_bid=row.mid_price-.01,
                        yes_ask=row.mid_price+.01, mid_price=row.mid_price)
                   for row in p.itertuples()]
        event = dict(movie_title="Film 19", markets=markets, days_to_close=7,
                     event_ticker="19", series_ticker="TEST")
        scored = scorer.score_event(event, 2500, embargo_status="PRE_EMBARGO_WINDOW")
        for key, expected in (("p_regime_a", p.p_m3), ("p_market_cal", p.p_m2)):
            np.testing.assert_allclose([s[key] for s in scored["strikes"]], expected, atol=.000051)
