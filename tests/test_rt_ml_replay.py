"""Out-of-time comparison tests using a small in-memory paper market."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import rt_ml_replay as replay


def test_align_by_ticker_and_time():
    panel = pd.DataFrame([("film", "X", 1), ("film", "X", 2)], columns=replay.KEY)
    predicted = pd.Series([.2, .6])
    assert replay._align(panel, panel.iloc[::-1], predicted).tolist() == [.6, .2]
    with pytest.raises(ValueError, match="index"):
        replay._align(panel, panel, predicted.iloc[::-1])
    with pytest.raises(ValueError, match="exactly once"):
        replay._align(panel.iloc[[0, 0]], panel, [.2, .6])
    with pytest.raises(ValueError, match="exactly once"):
        replay._align(panel.iloc[:1], panel, [.2])
    for invalid in ([.2], [.2, float("nan")], [.2, 1.2]):
        with pytest.raises(ValueError, match="probability"):
            replay._align(panel, panel, invalid)


def _market():
    d = replay.audit.DAY
    data = SimpleNamespace(day0=0, dates=[f"2026-01-{i:02}" for i in range(1, 12)],
                           bars={}, bids={}, forecasts={})
    scans = []
    for i, film in enumerate(("stopped", "settled", "skipped")):
        ts = 2*i*d
        entry = ts + 36000
        row = SimpleNamespace(event_id=film, ticker=film, title=film, strike=50, opened=ts,
                              snapshot_ts=ts, entry_ts=entry, close_ts=ts+5*d+36000, label_ts=ts+6*d,
                              yes_bid=.5, yes_ask=.52, outcome_yes=False, embargo_proxy_ok=True,
                              p_s3=.8 if film == "skipped" else .2)
        scans.append(((entry, film), [row]))
        prices = {ts: (.5, .52)}
        if film == "stopped":
            prices.update({d: (.79, .80), d+1: (.81, .82)})
        data.bars[film] = (sorted(prices), prices)
        data.bids[film, "NO"] = [(t, round(100*(1-ask))) for t, (_, ask) in prices.items()]
        data.forecasts[film, "NO"] = [(entry, 1-row.p_s3)]
    return data, scans


def test_reconciled_scans_and_execution_stress():
    data, scans = _market()
    cases, nav = replay._scenarios(data, scans, {"stopped"})
    base = cases["base"]
    assert (base["films"], base["n_trades"], base["exited"]) == (2, 2, 1)
    assert base["film_pnl"]["stopped"] < 0 < base["film_pnl"]["settled"]
    assert base["film_pnl"]["skipped"] == 0
    assert round(sum(base["film_pnl"].values()), 2) == base["net_pnl"]
    assert nav[-1] == base["ending_equity"]
    assert cases["depth100"]["contracts"] == 200 < base["contracts"]
    assert cases["fresh12h"]["net_pnl"] == base["net_pnl"]
    assert cases["fresh6h"]["ending_equity"] == 10000
    assert cases["no_conflict"]["exited"] == 0
    json.dumps(cases, allow_nan=False)


def test_later_settlement_cannot_change_earlier_nav():
    data, scans = _market()
    base, nav = replay._scenarios(data, scans, set())
    later = scans[1][1][0]
    later.outcome_yes = True
    shocked, changed = replay._scenarios(data, scans, set())
    assert base["base"]["film_pnl"]["stopped"] == shocked["base"]["film_pnl"]["stopped"]
    cutoff = later.label_ts // replay.audit.DAY
    assert nav[:cutoff] == changed[:cutoff]
    assert nav[-1] != changed[-1]
