import unittest

import numpy as np
import pandas as pd

from scripts.overlay_forecasts import ablate, quality


class OverlayTests(unittest.TestCase):
    def test_event_weight(self):
        f = pd.DataFrame(dict(event_id=["a","a","b"], ticker=["x","y","z"],
                              outcome_yes=[1,1,0], actual_score=[80.,80.,40.],
                              film_mean=[70.,70.,40.], mkt_mean=50.))
        for col in ("p_film_yes","p_m2","p_m3","p_s3","p_s3_no_film","mid_price"):
            f[col] = [.75,.75,.5]
        result = quality(f)["models"]["film"]
        self.assertAlmostEqual(result["mae"], 5.)
        self.assertAlmostEqual(result["brier"], (.25**2 + .5**2)/2)
        self.assertAlmostEqual(result["auc"], 1.)

    def test_ablation_drops_both_training_and_test_difference(self):
        frame = pd.DataFrame(dict(entry_ts=list(range(1,31)), label_ts=list(range(4,34)),
                                  horizon_days=7, lp=.2, diff=np.arange(30), hype=0.,
                                  cal_drift=.1, live_drift=.02, event_id=list(range(30)),
                                  outcome_yes=np.arange(30)%2, film_train_n=10,
                                  s3_train_ts=[0]*28+[28,29]))
        before = ablate(frame)
        after = ablate(frame.assign(diff=-50.))
        np.testing.assert_array_equal(before.p_s3_no_film, after.p_s3_no_film)
        self.assertTrue(before.s3_cold.iloc[27])
        self.assertEqual(before.s3_train_n.iloc[28],25)

