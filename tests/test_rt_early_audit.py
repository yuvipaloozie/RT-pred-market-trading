"""Synthetic tests for the early-vintage timing audit, independent of private archives."""
import numpy as np
import pandas as pd
import pytest

from scripts import rt_early_audit as audit


def test_poison_only_data_unavailable_at_decision():
    end = int(pd.Timestamp("2024-03-02", tz="UTC").timestamp())
    record = dict(status="ok", cutoff_t14="2024-03-01", cutoff_date="2024-03-01",
                  t14_rev_ts="2024-03-01T11:00:00Z", latest_rev_ts="2024-03-01T11:00:00Z",
                  wiki_edits_30d=3, wiki_bytes_pre=42, trouble_nlp_count=1,
                  **dict.fromkeys(audit.ml.film.PRODUCTION, 2))
    safe = audit._hidden_features(audit.ml.film.features)
    for entry in (end-1, end, end+1):
        assert safe("Title",entry,record,record) == audit.ml.film.features("Title",entry,record,record)
    raw = audit._hidden_features(lambda _t,_e,w,p: (w,p))
    wiki, prod = raw("Title",end,record,record)
    assert wiki["wiki_edits_30d"] != record["wiki_edits_30d"]
    assert prod["t14_wiki_bytes"] != record["t14_wiki_bytes"]
    assert raw("Title",end+1,record,record) == (record,record)


def test_earlier_predictions_and_calibration_are_checked_separately():
    panel = pd.DataFrame(dict(entry_ts=[1]*30+[2,3], label_ts=[2]*30+[4,4],
                              snapshot_ts=[1]*32, horizon_days=[7]*30+[14,7],
                              actual_score=[50]*32, strike=[45]*32, outcome_yes=[0,1]*16,
                              lp=np.linspace(-1,1,32), mkt_mean=[60.]*32, diff=[0.]*32,
                              hype=[0.]*32, cal_drift=[0.]*32, live_drift=[0.]*32))
    scores = pd.DataFrame({"early_ridge":np.full(len(panel), 60.)})
    probs = {name:audit.ml.calibrate(panel,scores[name]) for name in scores}
    earlier = scores.iloc[:31].copy()
    actual = {name:path[:31].copy() for name,path in probs.items()}
    audit.compare_prefix(panel, scores, probs, 2, earlier, actual)
    with pytest.raises(ValueError,match="Missing model"):
        audit.compare_prefix(panel, scores, probs, 2, earlier, {})
    with pytest.raises(AssertionError):
        audit.compare_prefix(panel, scores, probs, 2, earlier+1, actual)
    actual["early_ridge"][30] += .01
    with pytest.raises(AssertionError):
        audit.compare_prefix(panel, scores, probs, 2, earlier, actual)


def test_aligned_calibrations_use_only_settled_t14_observations():
    panel = pd.DataFrame(dict(entry_ts=[1]*30+[2,3], label_ts=[2]*30+[4,4],
                              snapshot_ts=[1]*32, horizon_days=[14]*32,
                              actual_score=[40,70]*16, strike=[45]*32, outcome_yes=[0,1]*16,
                              lp=np.linspace(-1,1,32), mkt_mean=[60.]*32, diff=[0.]*32,
                              hype=[0.]*32, cal_drift=[0.]*32, live_drift=[0.]*32))
    scores = pd.DataFrame({name:np.linspace(45.,65.,32) for name in audit.study.CALIBRATION})
    probs = {name:audit.ml.calibrate(panel,scores[name]) for name in scores}
    full = audit.study.calibration_check(panel, scores, probs)
    before = audit.change_unknown(panel.iloc[:31], 2)
    old = {k:v[:31] for k,v in probs.items()}
    audit.compare_aligned(full, before, scores.iloc[:31], old)
    full["t14_price"][30] += .01
    with pytest.raises(AssertionError):
        audit.compare_aligned(full, before, scores.iloc[:31], old)


def test_shrinkage_omits_outcomes_at_and_after_entry():
    history = pd.DataFrame({"entry_ts":np.arange(1,31), "label_ts":np.arange(4,34),
                             "final_rt_score":np.linspace(20,90,30)})
    predicted = pd.Series(np.linspace(30,80,30))
    original = audit.study.shrink(history,predicted)
    future = history.label_ts >= 26
    history.loc[future,"final_rt_score"] = 0.
    predicted.loc[history.entry_ts > 26] = 1.
    changed = audit.study.shrink(history,predicted)
    pd.testing.assert_frame_equal(original.iloc[:26],changed.iloc[:26],check_exact=True)
    assert original.pooled_mean.iloc[-1] != changed.pooled_mean.iloc[-1]
