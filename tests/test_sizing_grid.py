"""Synthetic sizing and risk constraints with no raw market archive."""
import json
from pathlib import Path

import pytest

from scripts.sizing_grid import replay, STRATEGIES


def quote(name="film", strike=75, prob=.35, entry=100):
    return dict(event_id=name, title=name, movie_id=name, ticker=f"{name}-{strike}",
                strike=strike, horizon_days=7, entry_ts=entry, close_ts=200, label_ts=250,
                snapshot_ts=entry-1, yes_bid=.48, yes_ask=.52, outcome_yes=0,
                p_s3=prob, embargo_proxy_ok=True)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_three_legs_share_one_cap(strategy):
    rows = [quote(strike=x) for x in range(70, 74)]
    for n in (1, 2, 3):
        stats, trades = replay(rows, strategy, strikes=n, kelly=.50)
        assert len(trades) == n
        assert 298 < sum(t["stake"] for t in trades) <= 300
        assert stats["peak_exposure_pct"] <= 3


def test_overlapping_collateral_limit():
    rows = [quote(name=str(i)) for i in range(6)]
    stats, trades = replay(rows, "A2", portfolio_cap=.10)
    assert 999 <= sum(t["stake"] for t in trades) <= 1000
    assert stats["peak_exposure_pct"] <= 10
    with pytest.raises(ValueError):
        replay(rows, "A2", portfolio_cap=1.1)


def test_kelly_does_not_resize_flat_benchmark():
    for strategy in STRATEGIES:
        low = replay([quote()], strategy, kelly=.05)[0]["contracts"]
        high = replay([quote()], strategy, kelly=.50)[0]["contracts"]
        assert (low == high if strategy == "A2" else low < high)


def test_thresholds_are_independent():
    rows = [quote(), quote(name="second", prob=.65)]
    for kw, allowed in ((dict(no_ev=.15), "YES"), (dict(yes_ev=.15), "NO")):
        _, trades = replay(rows, "S3-2", **kw)
        assert [t["side"] for t in trades] == [allowed]
    _, trades = replay(rows, "S3-NO", yes_ev=0)
    assert [t["side"] for t in trades] == ["NO"]


def test_grid_coverage_and_reference_paths():
    data = Path(__file__).resolve().parents[1]/"data"
    study = json.loads((data/"sizing_grid.json").read_bytes())
    marks = json.loads((data/"daily_marks.json").read_bytes())
    assert study["marks_run"] == marks["run_id"]
    assert len(study["rows"]) == 432
    for row in study["rows"]:
        assert row["peak_exposure_pct"] <= row["portfolio_cap_pct"] + 1e-8
        assert row["n_trades"] <= row["strikes"] * row["films"]
        if (row["kelly_pct"] in (None, 15) and row["strikes"] == 2 and
                row["film_cap_pct"] == 3 and row["portfolio_cap_pct"] == 100):
            mid = marks["strategies"][row["strategy"]]["metrics"]["mid"]
            for key in ("sharpe", "max_dd_pct", "return_pct"):
                assert row[key] == pytest.approx(mid[key])
