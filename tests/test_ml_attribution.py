"""Offline checks for the protected-strategy comparison."""
from pathlib import Path

import pytest

from scripts import ml_attribution as study


def test_published_attribution_reconciles():
    report = study.load(Path(__file__).resolve().parents[1])
    a, fixed, kelly = report["rows"]
    assert fixed["net_pnl"] - a["net_pnl"] == pytest.approx(report["selection"])
    assert kelly["net_pnl"] - fixed["net_pnl"] == pytest.approx(report["sizing"])
    assert report["shared"] + report["skipped"] == pytest.approx(report["selection"])
    assert kelly["net_pnl"] - a["net_pnl"] == pytest.approx(report["total"])
    assert fixed["n_trades"] == kelly["n_trades"]
    assert fixed["films"] == kelly["films"]


def test_compare_isolates_sizing():
    def replay(qty, pnl, exit_ts=300):
        trade = dict(event_id="A", ticker="A-50", side="NO", entry_ts=100,
                     price=.5, trigger_ts=200, exit_ts=exit_ts, qty=qty, pnl=pnl)
        row = dict(films=1, n_trades=1, net_pnl=pnl, return_pct=pnl/100, sharpe=0,
                   max_dd_pct=0, peak_exposure_pct=1)
        return row, {"A":100}, [trade]

    base = replay(10, -3)
    fixed = replay(10, -3)
    result = study.compare([base, fixed, replay(5, -1.5)])
    assert result["selection_ci95"] == [0, 0]
    assert result["changed_qty"] == 1
    assert result["sizing"] == 1.5
    with pytest.raises(ValueError, match="exit times"):
        study.compare([base, fixed, replay(5, -1.5, exit_ts=301)])
