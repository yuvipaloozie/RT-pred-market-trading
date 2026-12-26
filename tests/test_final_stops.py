"""Verify published downside-only comparisons without raw candles."""
import json
from pathlib import Path

import pytest

from scripts import final_stops


ROOT = Path(__file__).resolve().parents[1]


def test_losses_use_price_change_per_executed_leg_and_ignore_unsold():
    legs = [
        dict(price=.50, exit_price=.20, exit_qty=30),
        dict(price=.50, exit_price=.10, exit_qty=1),
        dict(price=.60, exit_price=None, exit_qty=0),
    ]
    assert final_stops.fill_losses(legs, 60) == dict(median_drop_pct=70, past_trigger_count=1)
    assert final_stops.fill_losses(legs[2:], 60) == dict(median_drop_pct=None, past_trigger_count=0)


def test_matched_grid_and_prior_replays():
    report = final_stops.load(ROOT)
    original = json.loads((ROOT / "data/exit_study.json").read_bytes())
    index = {(r["strategy"], r["rule"], r["scenario"]): r for r in original["rows"]}
    observed = {(r["strategy"], r["stop"], r["scenario"]) for r in report["rows"]}
    assert len(observed) == len(report["rows"]) == 180
    for r in report["rows"]:
        assert r["scenario"] in final_stops.SCENARIOS and r["stop"] in final_stops.STOPS
        assert r["rule"] == ("hold" if r["stop"] == 100 else f"relative{r['stop']}")
        assert 0 <= r["past_trigger_count"] <= r["exit_legs"] <= r["triggered"]
        assert (r["median_drop_pct"] is None) == (r["exit_legs"] == 0)
        if r["stop"] in (40, 50, 60, 100):
            prior = index[r["strategy"], r["rule"], r["scenario"]]
            assert all(r[k] == value for k, value in prior.items())
        if r["scenario"] == "thin":
            assert r["exit_qty"] <= 100 * r["exit_legs"]


def test_paired_diagnostics_and_expanded_holm_family():
    report = final_stops.load(ROOT)
    assert len(report["diagnostics"]) == 27 and report["family_size"] == 96
    for t in report["diagnostics"]:
        rows = [r for r in report["rows"] if r["stop"] == t["stop"] and r["strategy"] == t["strategy"]]
        base, = [r for r in rows if r["scenario"] == "base"]
        assert t["positive_scenarios"] == sum(r["delta"] > 0 for r in rows)
        assert t["early_delta"] + t["late_delta"] == pytest.approx(base["delta"])
        assert t["mean_delta"] * t["films"] == pytest.approx(base["delta"])
        assert t["p"] <= t["p_holm"] <= t["p_holm_all"] <= 1
