"""Reliability tests using small fixtures and the published report only."""
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.side_calibration import eligible, first_crossing, score, specs


def row(**changes):
    return dict(dict(event_id="a", ticker="a-50", strike=50, yes_bid=.48,
                     yes_ask=.52, entry_ts=100, snapshot_ts=99, close_ts=200,
                     label_ts=201, film_train_ts=95, s3_train_ts=94,
                     max_train_ts=96, outcome_yes=1, p_s3=.58,
                     horizon_days=10, embargo_proxy_ok=True), **changes)


def test_fee_crossing_is_first_per_side_and_strike():
    rows = pd.DataFrame([row(entry_ts=102, p_s3=.8), row(entry_ts=101),
                         row(p_s3=.56), row(entry_ts=103, p_s3=.25)])
    yes = eligible(rows, "YES")
    assert first_crossing(yes, 1).entry_ts.tolist() == [100]
    assert first_crossing(yes, 3).entry_ts.tolist() == [101]
    no = first_crossing(eligible(rows, "NO"), 3)
    assert no.entry_ts.tolist() == [103]
    assert no.win.iloc[0] == 0
    assert no.pred.iloc[0] == .75
    assert no.cost.iloc[0] == pytest.approx(.52 + .07*.52*.48)


def test_future_training_and_invalid_quotes():
    with pytest.raises(ValueError, match="Late s3_train_ts"):
        eligible(pd.DataFrame([row(s3_train_ts=100)]), "NO")
    bad = [row(snapshot_ts=101), row(yes_bid=.4), row(embargo_proxy_ok=False)]
    assert eligible(pd.DataFrame(bad), "YES").empty


def test_brier_and_clustered_uncertainty():
    rows = eligible(pd.DataFrame([row(), row(strike=51)]), "YES")
    one = score(rows, "YES", 3)
    assert one["gap_ci95"] is None
    assert one["n"] == 2 and one["films"] == 1
    assert one["market_brier"] == pytest.approx(.25)
    assert one["brier"] == pytest.approx((1-.58)**2)
    second = eligible(pd.DataFrame([row(event_id="b", outcome_yes=0)]), "YES")
    mixed = score(pd.concat([rows, second], ignore_index=True), "YES", 3)
    assert mixed["gap_ci95"] == pytest.approx([-58, 42])
    empty = score(rows.iloc[:0], "YES", 8)
    assert empty["real_cents"] is None


def test_published_threshold_grid_and_side_attribution():
    data = Path(__file__).resolve().parents[1]/"data"
    report = json.loads((data/"side_calibration.json").read_bytes())
    grid = report["replays"]
    assert [(r["strategy"], r["yes_cents"], r["no_cents"]) for r in grid] == list(specs())
    for r in grid:
        assert r["yes_pnl"] + r["no_pnl"] == pytest.approx(r["net_pnl"])
        assert r["yes_legs"] + r["no_legs"] == r["legs"]
        for side, selected in r["selected"].items():
            assert selected["n"] == r[side.lower()+"_legs"]
    for row in report["calibration"]:
        bins = [x for x in report["confidence_by_ev"]
                if x["side"] == row["side"] and x["ev_cents"] == row["ev_cents"]]
        assert sum(b["n"] for b in bins) == row["n"]
