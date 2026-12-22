"""Check live parity and chronology without mutating any study artifact."""
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scripts.dynamic_inputs import STORE, drift, predict


FIXTURE = Path(__file__).parent / "fixtures/replay"


class TestDynamicInputs(unittest.TestCase):
    def test_backfill_retains_prior_scans_and_early_forecasts(self):
        before = STORE.parent/"backfill/before/dynamic_pure.parquet"
        after = STORE/"dynamic_pure.parquet"
        if not before.exists() and not after.exists():
            before, after = FIXTURE / "before.parquet", FIXTURE / "dynamic_pure.parquet"
        keys = ["ticker","entry_ts"]
        old = duckdb.read_parquet(str(before)).df().set_index(keys).sort_index()
        new = duckdb.read_parquet(str(after)).df().set_index(keys).sort_index()
        self.assertTrue(old.index.isin(new.index).all())
        added = new[~new.index.isin(old.index)]
        months = pd.to_datetime(added.label_ts,unit="s",utc=True).dt.strftime("%Y-%m")
        self.assertTrue({f"2026-{m:02}" for m in range(1,10)} <= set(months))
        early = old[old.index.get_level_values("entry_ts") <= added.label_ts.min()]
        self.assertGreater(len(early),0)
        for col in ["p_s3","film_mean","p_m2","p_m3"]:
            np.testing.assert_allclose(early[col],new.loc[early.index,col],rtol=0,atol=1e-12)

    def test_drift_does_not_use_future_close(self):
        bars = [{"ts": ts, "c": c} for ts,c in [(0,.1), (100000,.3), (999999,.8), (1000000,.9)]]
        self.assertEqual(drift(bars, 999999), 0.)
        self.assertEqual(drift(bars, 1000000), .1)

    def test_unsettled_labels_cannot_change_earlier_scores(self):
        frame = pd.DataFrame([
            dict(event_id=i, ticker=f"{i}-{k}", entry_ts=100+i, snapshot_ts=99+i, title="Test",
                 horizon_days=7, label_ts=103+i, mid_price=.4+i*.01, strike=k, outcome_yes=int(i+43>k),
                 actual_score=43+i, film_train_ts=0, wiki_ts=0, production_ts=0, film_mean=65., live_drift=.1)
            for i in range(18) for k in (40,50,60)])
        before = predict(frame)
        frame.loc[frame.label_ts >= 117, ["actual_score","outcome_yes"]] = [0, 0]
        after = predict(frame)
        cols = ["p_s3","p_m3","p_m2"]
        pd.testing.assert_frame_equal(before[cols], after[cols])

    def test_anchor_parity(self):
        store = STORE if (STORE / "dynamic_pure.parquet").exists() else FIXTURE
        target = store / "dynamic_pure.parquet"
        frame = duckdb.read_parquet(str(target)).df()
        self.assertFalse(frame.duplicated(["ticker","entry_ts"]).any())
        self.assertFalse(frame.rt_verified.any())
        for h in (14,10,7,5):
            fixed = duckdb.read_parquet(str(store/f"phase6_{h}_pure.parquet")).df().set_index("ticker")
            dynamic = frame[frame.horizon_days==h].set_index("ticker")
            self.assertTrue(set(fixed.index) <= set(dynamic.index))
            cols = ["entry_ts","snapshot_ts","yes_bid","yes_ask","label_ts","outcome_yes"]
            np.testing.assert_allclose(fixed[cols], dynamic.loc[fixed.index, cols], rtol=0, atol=1e-12)
            # Only earlier settlements can change the expanding-window fit.
            added = dynamic.loc[~dynamic.index.isin(fixed.index)]
            cutoff = added.label_ts.min() if len(added) else float("inf")
            early = fixed[fixed.entry_ts <= cutoff]
            self.assertGreater(len(early),0)
            np.testing.assert_allclose(early[["p_m2","p_m3"]], dynamic.loc[early.index, ["p_m2","p_m3"]],
                                       rtol=0, atol=1e-12)
