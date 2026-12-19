"""Unit tests for rt_quant core mathematical, friction, CDF, and risk-cap invariants."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rt_quant.backtest import contract_roi, fit_logistic_calibration, kalshi_taker_fee, movie_clustered_bootstrap
from rt_quant.execution import OrderRequest, PaperBroker
from rt_quant.models import count_monotonicity_violations, implied_expected_score


class TestFriction(unittest.TestCase):
    def test_kalshi_fee_symmetry_and_peak(self):
        self.assertAlmostEqual(kalshi_taker_fee(0.50), 0.0175, places=6)
        self.assertAlmostEqual(kalshi_taker_fee(0.20), kalshi_taker_fee(0.80), places=6)
        self.assertAlmostEqual(kalshi_taker_fee(0.0), 0.0, places=6)
        self.assertAlmostEqual(kalshi_taker_fee(1.0), 0.0, places=6)

    def test_taker_roi_strictly_worse_than_mid(self):
        mid_roi = contract_roi(side="NO", outcome_yes=0, mid=0.40, yes_bid=0.38, yes_ask=0.42, execution="mid")
        tkr_roi = contract_roi(side="NO", outcome_yes=0, mid=0.40, yes_bid=0.38, yes_ask=0.42, execution="taker")
        mkr_roi = contract_roi(side="NO", outcome_yes=0, mid=0.40, yes_bid=0.38, yes_ask=0.42, execution="maker")
        self.assertGreater(mkr_roi, mid_roi)
        self.assertGreater(mid_roi, tkr_roi)


class TestImpliedCDF(unittest.TestCase):
    def test_monotonicity_violation_detection(self):
        clean = [(40, 0.90), (50, 0.70), (60, 0.40), (70, 0.15)]
        self.assertEqual(count_monotonicity_violations(clean), (0, 3))
        broken = [(40, 0.70), (50, 0.80), (60, 0.40)]
        self.assertEqual(count_monotonicity_violations(broken), (1, 2))

    def test_implied_expected_score_uniform(self):
        # Uniform(0, 100) survival function G(k) = 1 - k/100 has exact mean 50.0
        ladder = [(20, 0.80), (40, 0.60), (60, 0.40), (80, 0.20)]
        self.assertAlmostEqual(implied_expected_score(ladder), 50.0, places=6)


class TestBootstrapAndCalibration(unittest.TestCase):
    def test_logistic_calibration_recovers_calibrated_market(self):
        probs = [0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8]
        outcomes = [1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
        alpha, beta = fit_logistic_calibration(probs, outcomes)
        self.assertAlmostEqual(alpha, 0.0, places=2)
        self.assertAlmostEqual(beta, 1.0, places=2)

    def test_movie_clustered_bootstrap_ci_bounds(self):
        groups = {f"M{i}": [0.10] for i in range(20)}
        res = movie_clustered_bootstrap(groups, lambda g: sum(v[0] for v in g.values()) / len(g), n_boot=300)
        self.assertAlmostEqual(res["point"], 0.10, places=6)
        self.assertLessEqual(res["ci_low"], res["ci_high"])


class TestRiskCaps(unittest.TestCase):
    def test_paper_broker_enforces_movie_risk_cap(self):
        broker = PaperBroker(bankroll=10_000.0, max_movie_risk_pct=0.02)  # $200 max per movie
        r1 = broker.submit_order(OrderRequest("RTJOKER2", "RTJOKER2-50", "NO", 0.55, 120.0))
        r2 = broker.submit_order(OrderRequest("RTJOKER2", "RTJOKER2-60", "NO", 0.70, 100.0))
        self.assertEqual(r1.status, "FILLED")
        self.assertEqual(r2.status, "REJECTED")
        self.assertEqual(r2.reason, "movie_risk_cap_exceeded")


if __name__ == "__main__":
    unittest.main()
