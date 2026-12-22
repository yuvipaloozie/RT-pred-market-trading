import unittest
import numpy as np
import pandas as pd
from scripts.early_study import design, predict, simulate, MODELS


class TestEarlyStudy(unittest.TestCase):
    def test_late_features_fail(self):
        with self.assertRaises(ValueError):
            design(dict(status="ok",cutoff_ts=123),123)
        with self.assertRaises(ValueError):
            design(dict(status="ok",cutoff_ts=123,latest_rev_ts="2026-01-01T00:00:00Z"),456)
        self.assertTrue(np.isnan(design(None,123)).all())

    def test_no_late_training_and_equal_film_weight(self):
        df = pd.DataFrame([dict(event_id=i,entry_ts=100+i,label_ts=103+i,mid_price=.43+i/200,
                    outcome_yes=i%2,**{f"T{d}_{j}":float(i%7) for j in range(5) for d in (21,30)})
                    for i in range(32)])
        a = predict(df)
        self.assertTrue(a.loc[a.n_train<20,list(MODELS)].isna().all().all())
        self.assertEqual(a.loc[23,"n_train"],20)
        self.assertTrue((a.last_label<a.entry_ts).all())
        repeated = predict(pd.concat([df,df.iloc[[5]]],ignore_index=True))
        np.testing.assert_allclose(a[list(MODELS)],repeated.loc[:31,list(MODELS)],atol=1e-10)
        changed = df.copy()
        changed.loc[changed.label_ts>=128,"outcome_yes"] = 1-df.outcome_yes
        changed.loc[changed.entry_ts>128,"T30_1"] = 9999.
        b = predict(changed)
        np.testing.assert_allclose(a.loc[:28,list(MODELS)],b.loc[:28,list(MODELS)])

    def test_later_opportunity_and_warm_up(self):
        panel = pd.DataFrame([dict(event_id="film",movie_id="film",title="Film",ticker="film-60",
            strike=60,entry_ts=day*86400,label_ts=21*86400,close_ts=20*86400,horizon_days=20-day,
            outcome_yes=0,yes_bid=.5,yes_ask=.52,mid_price=.51,snapshot_ts=day*86400,
            embargo_proxy_ok=True) for day in (6,7,8)])
        pred = panel.assign(price=.5,T21=[.46,.4,.1],n_train=24,last_label=100)
        _,book = simulate(panel,pred,"T21")
        self.assertEqual([t["horizon_days"] for t in book],[13])
        _,early = simulate(panel,pred.assign(n_train=0,T21=np.nan),"T21")
        self.assertEqual([t["horizon_days"] for t in early],[14])
