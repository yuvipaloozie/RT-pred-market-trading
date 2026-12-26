"""Shared strategy stresses with synthetic quotes and compact published results."""
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.common_stress import NAMES, SCENARIOS, alternatives, bootstrap, shuffle


def test_bootstrap_includes_skips_and_keeps_same_film_legs_together():
    ledger = [dict(event_id="A", pnl=3), dict(event_id="A", pnl=-1)]
    result = bootstrap({"A": 1, "B": 2}, ledger, draws=100)
    assert result["blocks"] == 1
    assert result["mean_per_opportunity"] == 1
    assert result["ci95"] == [1, 1]
    assert result["p"] == 1


def test_placebo_cannot_assign_both_sides_of_one_strike():
    scan = dict(event_id="A", entry_ts=100, snapshot_ts=99, embargo_proxy_ok=True,
                yes_bid=.48, yes_ask=.52)
    rows = [dict(scan, ticker="X", strike=60, outcome_yes=1),
            dict(scan, ticker="Y", strike=70, outcome_yes=0),
            dict(scan, ticker="Z", strike=80, outcome_yes=0, snapshot_ts=101)]
    pool = alternatives(pd.DataFrame(rows))
    assert pool["A", 100, "YES"] == {"X": (52, 1), "Y": (52, 0)}
    assert pool["A", 100, "NO"] == {"X": (52, 0), "Y": (52, 1)}
    legs = [dict(event_id="A", entry_ts=100, side=side, ticker=t, stake=.54, pnl=.46)
            for t, side in [("X", "YES"), ("Y", "NO")]]
    result = shuffle(pool, legs, draws=5000)
    # Two legal permutations win both legs or lose both. With replacement P(both) would be .25.
    assert result["random_p"] == pytest.approx(.5, abs=.025)
    assert result["random_range95"] == [-1.08, .92]
    legs[0]["pnl"] = 0
    with pytest.raises(ValueError, match="reconstruct"):
        shuffle(pool, legs)


def test_all_scenarios_reconcile_without_archived_quotes():
    data = Path(__file__).resolve().parents[1]/"data"
    report = json.loads((data/"common_stress.json").read_bytes())
    daily = json.loads((data/"daily_marks.json").read_bytes())
    assert report["capital"] == 10000
    assert report["scenarios"].keys() == SCENARIOS.keys()
    for case, results in report["scenarios"].items():
        assert set(results) == set(NAMES)
        for name, stats in results.items():
            assert stats["return_pct"] == pytest.approx(stats["net_pnl"]/100)
            if case.startswith("depth_100"):
                assert stats["contracts"] <= stats["n_trades"]*100
            if case == "base":
                mid = daily["strategies"][name]["metrics"]["mid"]
                assert stats["mid_dd_pct"] == pytest.approx(mid["max_dd_pct"])
                assert stats["return_pct"] == pytest.approx(mid["return_pct"])
                diag = report["diagnostics"][name]
                assert diag["p"] <= diag["p_holm"] <= 1
                assert diag["random_p"] <= diag["random_p_holm"] <= 1
                assert diag["mean_per_opportunity"]*report["opportunities"] == pytest.approx(stats["net_pnl"])
