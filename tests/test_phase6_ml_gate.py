"""The historical comparison cannot authorize a new model."""
import unittest

import pandas as pd

from scripts.phase6_ml_gate import ablate, decision, quality


class TestMLGate(unittest.TestCase):
    def test_historical_winner_requires_forward_review(self):
        economics = [dict(control=c, equal=e, ci=[1., 2.])
                     for c in ("M2", "NO") for e in (False, True)]
        scores = dict(brier_gain_vs_control={c: dict(ci95=[.01, .02])
                                            for c in ("mid_price", "p_m2")})
        result = decision(economics, scores)
        self.assertFalse(result["new_models_enabled"])
        self.assertEqual(len(result["reasons"]), 1)

    def test_brier_averages_events_before_pooling(self):
        frame = pd.DataFrame(dict(event_id=["A", "A", "B"], outcome_yes=[0, 0, 1],
                                  close_ts=[1, 1, 900000], mid_price=.5, p_m2=.5,
                                  p_m3=.2, without_prior=.5, without_dispersion=.5))
        report = quality(frame)
        self.assertAlmostEqual(report["brier"]["p_m3"], .34)
        self.assertAlmostEqual(report["brier_gain_vs_control"]["p_m2"]["mean"], -.09)

    def test_ablations_exclude_unsettled_labels(self):
        frame = pd.DataFrame([
            dict(entry_ts=i+100, label_ts=i+103, snapshot_ts=i+99, max_train_ts=i+98,
                 event_id=i, ticker=f"{i}-{k}", title=f"Example {i}", strike=k,
                 actual_score=49+i, outcome_yes=int(49+i > k), mid_price=(90-k+i)/100)
            for i in range(18) for k in (40, 50, 60)
        ])
        before = ablate(frame)
        frame.loc[frame.label_ts >= 117, ["outcome_yes", "actual_score"]] = [0, 0]
        after = ablate(frame)
        cols = ["without_prior", "without_dispersion"]
        pd.testing.assert_frame_equal(before[cols], after[cols])
        frame.loc[0, "max_train_ts"] = 100
        with self.assertRaises(ValueError):
            ablate(frame)
