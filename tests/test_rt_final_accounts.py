"""Five matched research accounts. Synthetic inputs and published aggregates only."""
import json

import pandas as pd
import pytest

from scripts import rt_final_accounts as accounts


@pytest.fixture
def archive(monkeypatch):
    replay = accounts.replay
    day = replay.DAY
    entry = 20 * day + 36000
    close = entry + 14 * day
    rows, bars = [], {}
    for i, (bid, p) in enumerate(((.48, .32), (.40, .32), (.39, .20))):
        ticker = f"film-{i}"
        prices = {entry-36000:(bid,bid+.02), entry+day:(.84,.86), entry+2*day:(.86,.88)}
        bars[ticker] = (sorted(prices), prices)
        rows.append(dict(event_id="film", title="film", ticker=ticker, strike=60.+i,
                         opened=8*day, entry_ts=entry, horizon_days=14, snapshot_ts=entry-36000,
                         close_ts=close, label_ts=close+day, outcome_yes=0, embargo_proxy_ok=True,
                         yes_bid=bid, yes_ask=bid+.02, p_s3=p, s3_train_ts=0, film_train_ts=0,
                         max_train_ts=0, volume=101.))
    monkeypatch.setattr(replay.audit, "verify_settlements", lambda rows: None)
    monkeypatch.setattr(replay, "_bars", lambda original_only: bars)
    panel = pd.DataFrame(rows)
    return replay._prepare(panel, replay.calendar(panel), 24, False)


@pytest.mark.parametrize("name", accounts.NAMES)
def test_stop_timing_and_budget(archive, name):
    data, scans = archive
    result, legs = accounts.simulate(data, scans, name)
    assert len(legs)==2
    cap = 600 if name=="S3-NO-6" else 300
    assert cap-2 <= sum(t["stake"] for t in legs) <= cap
    assert result["nav"][-1] == result["cash"][-1] == result["ending_equity"]
    assert all(t["exit_ts"] == t["entry_ts"]+2*accounts.engine.DAY for t in legs) if name!="A2" else not result["exited"]
    assert all(t["qty"]==100 for t in accounts.simulate(data, scans, name, depth=100)[1])
    cases = accounts._stress(data, scans, name, result, legs, set())
    assert cases["fresh6"]==0
    assert cases["cap100"]==cases["active100"]


def test_five_frozen_aggregates():
    obj=json.loads(accounts.OUTPUT.read_bytes())
    assert accounts.replay.audit.stop_caps.fingerprint(obj) == obj["run_id"]
    assert tuple(obj["results"])==accounts.NAMES
    for row in obj["results"].values():
        assert len(row["cash"])==len(obj["dates"])==len(row["nav"])
        assert min(row["cash"])>=0
        assert round(sum(row["film_pnl"].values()),2)==row["net_pnl"]
        assert row["ending_equity"]==row["nav"][-1]==row["cash"][-1]
    assert round(obj["attribution"]["selection"]+obj["attribution"]["sizing"],2)==obj["attribution"]["total"]
