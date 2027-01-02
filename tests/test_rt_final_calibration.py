"""Check the calibration bridge independently of private archived inputs."""
import numpy as np
import pandas as pd

from scripts import rt_final_calibration as audit


def reference():
    rng = np.random.default_rng(40)
    n = 42
    return pd.DataFrame(dict(ticker=[str(i) for i in range(n)], event_id=np.arange(n)//3,
                             horizon_days=7, label_ts=20+np.arange(n)//3,
                             entry_ts=1, snapshot_ts=1, outcome_yes=np.arange(n)%2,
                             lp=rng.normal(size=n), diff=rng.normal(size=n),
                             hype=0., cal_drift=rng.normal(size=n)))


def test_weighted_fit_reproduces_legacy_and_excludes_tied_labels():
    frame = reference().assign(mass=1.)
    theta, last = audit.weighted_fit(frame, 31)
    regular, _ = audit.study.ml.dyn.legacy_fit(frame, 31)
    np.testing.assert_allclose(theta, regular, atol=1e-6)
    assert last == 30
    unknown = frame.label_ts >= 31
    frame.loc[unknown, "outcome_yes"] = 1-frame.loc[unknown, "outcome_yes"]
    np.testing.assert_allclose(audit.weighted_fit(frame, 31)[0], theta)


def test_more_strikes_preserve_each_original_films_mass():
    expanded = reference()
    old = expanded.iloc[:39:2]
    checks = audit.histories(old, expanded)
    w = checks["fixed_mass"].groupby("event_id").mass.sum()
    assert w.to_dict() == old.groupby("event_id").size().to_dict()
    assert len(checks["same_films"]) == 39
    assert len(checks["new"]) == 42


def test_entry_date_distinguishes_selection_from_sizing():
    def trade(t, dollars):
        return dict(ticker="A", entry_ts=t, pnl=dollars, qty=10)
    result = audit.changes([trade(1,12), trade(2,20)], [trade(1,10), trade(3,1)])
    assert result["shared_delta"] == -2
    assert result["dropped_profit"] == 20
    assert result["added_profit"] == 1
