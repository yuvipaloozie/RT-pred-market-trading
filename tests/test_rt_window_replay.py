"""Synthetic expanded-window accounts requiring no local Kalshi history."""
import pandas as pd
import pytest

from scripts import rt_window_replay as replay

DAY = replay.DAY


@pytest.fixture
def panel(monkeypatch):
    close = 40*DAY + 36000
    rows, quotes = [], {}
    for h, p in ((30, .6), (21, .2), (14, .2), (5, .2)):
        entry = close-h*DAY
        ts = entry-36000
        quotes[ts] = (.48, .50)
        rows.append(dict(event_id="movie", title="movie", ticker="movie-60", strike=60.,
                         opened=8*DAY, entry_ts=entry, horizon_days=h, snapshot_ts=ts,
                         close_ts=close, label_ts=close+DAY, outcome_yes=0, embargo_proxy_ok=True,
                         yes_bid=.48, yes_ask=.50, p_s3=p, s3_train_ts=0, film_train_ts=0,
                         max_train_ts=0))
    quotes[20*DAY] = (.79, .80)
    quotes[21*DAY] = (.81, .82)
    monkeypatch.setattr(replay.audit, "verify_settlements", lambda rows: None)
    monkeypatch.setattr(replay, "_bars", lambda original_only: {"movie-60": (sorted(quotes), quotes)})
    return pd.DataFrame(rows)


def test_first_eligible_is_unique_even_after_a_stop(panel):
    span = replay.calendar(panel)
    metrics, legs, nav = replay.run(panel.iloc[::-1], calendar=span)
    assert len(legs) == 1 and legs[0]["horizon_days"] == 21
    assert legs[0]["trigger_ts"] == 20*DAY
    assert legs[0]["exit_ts"] == 21*DAY and legs[0]["exit_price"] == .18
    assert nav[-1] == metrics["ending_equity"] < 10000
    later, book, other_nav = replay.run(panel[panel.horizon_days <= 14], calendar=span)
    assert len(book) == 1 and book[0]["horizon_days"] == 14 and not book[0]["exit_ts"]
    assert later["dates"] == metrics["dates"] and other_nav[-1] > 10000


def test_empty_entry_day_cap_and_future_outcomes(panel):
    m, legs, nav = replay.run(panel, max_age_hours=6)
    assert legs == [] and m["net_pnl"] == 0 and nav == [10000.] * len(m["dates"])
    panel.loc[0, "p_s3"] = .2
    _, capped, nav = replay.run(panel, depth=100)
    _, altered, changed = replay.run(panel.assign(outcome_yes=1), depth=100)
    assert capped[0]["qty"] == altered[0]["qty"] == 100
    assert capped[0]["horizon_days"] == 30 and changed == nav
    # Earlier sale settles this leg without using the movie's outcome.
    assert capped[0]["pnl"] == altered[0]["pnl"]


@pytest.mark.parametrize("field", ["film_train_ts", "s3_train_ts", "wiki_ts", "production_ts"])
def test_no_training_or_feature_at_decision_time(panel, field):
    panel[field] = panel.entry_ts
    with pytest.raises(ValueError, match="clock"):
        replay.run(panel)


def test_invalid_scans(panel):
    with pytest.raises(ValueError, match="Duplicate"):
        replay.run(pd.concat([panel, panel]))
    with pytest.raises(ValueError, match="archive"):
        replay.run(panel.assign(yes_bid=.40))
    with pytest.raises(ValueError, match="clock"):
        replay.run(panel.assign(snapshot_ts=panel.entry_ts+1))


def test_execution_prefix_crosses_stop_without_knowing_sale(panel):
    checks = replay.verify_prefix(panel)
    assert [row["orders"] for row in checks] == [1, 1, 1]
    assert [row["exits"] for row in checks] == [0, 1, 1]
