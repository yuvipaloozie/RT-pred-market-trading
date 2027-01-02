"""Coverage, inference and time boundaries for RT-03."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import rt_early_study as study


def test_settlement_tie_does_not_change_shrinkage():
    history = pd.DataFrame(dict(entry_ts=np.arange(32), label_ts=np.arange(32)+2,
                                final_rt_score=np.arange(32)+40.))
    signal = history.final_rt_score + 1
    before = study.shrink(history, signal)
    history.loc[history.label_ts >= 29, "final_rt_score"] = 10.
    after = study.shrink(history, signal)
    pd.testing.assert_frame_equal(before.loc[:29], after.loc[:29])
    assert before.loc[30, "pooled_mean"] != after.loc[30, "pooled_mean"]


def test_alignment_preserves_later_days_and_rejects_future_prices(monkeypatch):
    panel = pd.DataFrame(dict(horizon_days=[14,13], entry_ts=[5,6], label_ts=[10,10],
                              snapshot_ts=[4,5], lp=[0.,0.], live_drift=[0.,0.],
                              hype=[0.,0.], mkt_mean=[50.,50.]))
    def fit(ref, entry):
        assert list(ref.horizon_days) == [14] and entry == 5
        return np.zeros(5), 0
    monkeypatch.setattr(study.ml.dyn, "legacy_fit", fit)
    def predict():
        return study.aligned_probabilities(panel, [50.,50.], [.25,.25])
    np.testing.assert_allclose(predict(), [.5,.25])
    panel.loc[0,"snapshot_ts"] = 6
    with pytest.raises(ValueError, match="quote"):
        predict()


def test_aggregate_and_matched_controls():
    report = json.loads(study.OUT.read_bytes())
    run = report.pop("run_id")
    assert run == hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()[:16]
    coverage = report["coverage"]
    assert coverage["matched_pool"] == coverage["pool"]
    assert coverage["wiki_after"] == coverage["production_after"] == coverage["t14_films"]
    for key, cases in report["stress"].items():
        row = report["results"][key]
        assert cases["base"] == row["scenarios"]["base"]["net_pnl"]
        if key.startswith("aligned_"):
            assert row["mae"] == report["results"][key.removeprefix("aligned_")]["mae"]


def test_gap_change_tracks_same_strike_and_removes_market_move():
    panel = pd.DataFrame(dict(event_id=["film"]*3, ticker=["a","b","a"],
                              horizon_days=[14,14,13], entry_ts=[1,1,2],
                              mid_price=[.50,.90,.60], outcome_yes=[1,0,1],
                              actual_score=[61]*3))
    row = study.day_stats(panel,[.48,.22,.63],[60,60,62]).loc["film"]
    assert row.prob_move == pytest.approx(.15)
    assert row.edge_move == pytest.approx(.05)
    assert row.next_move == 2
