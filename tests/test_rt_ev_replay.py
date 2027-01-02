"""Synthetic bid/ask and first-eligible checks without private market data."""
import pandas as pd
import pytest

from scripts import rt_ev_replay as ev


@pytest.fixture
def panel(monkeypatch):
    day = ev.engine.DAY
    entry = day*10 + 3600
    rows, bars = [], {}
    # Strongest offer YES >60. Next best NO >55 conflicts. NO >70 is compatible.
    for strike, p in [(60,.83),(55,.21),(70,.29)]:
        ticker = f"film-{strike}"
        prices = {entry-3600:(.49,.51), entry+day:(.18,.21), entry+2*day:(.15,.17)}
        bars[ticker] = sorted(prices), prices
        rows.append(dict(event_id="film", title="film", ticker=ticker, strike=strike,
                         opened=day, entry_ts=entry, horizon_days=14, snapshot_ts=entry-3600,
                         close_ts=entry+14*day, label_ts=entry+15*day,
                         outcome_yes=int(65>strike), embargo_proxy_ok=True, yes_bid=.49,
                         yes_ask=.51, p_s3=p, s3_train_ts=0, film_train_ts=0, max_train_ts=0))
    monkeypatch.setattr(ev.replay.audit,"verify_settlements",lambda _:None)
    monkeypatch.setattr(ev.replay,"_bars",lambda _:bars)
    return pd.DataFrame(rows)


def test_yes_exit_bid_and_compatible_strikes(panel):
    m, (yes,no) = ev.run(panel,"S3-EV")
    assert (yes["side"],yes["strike"]) == ("YES",60)
    assert (no["side"],no["strike"]) == ("NO",70)
    assert yes["trigger_ts"] == yes["entry_ts"]+ev.engine.DAY
    assert yes["exit_ts"] == yes["entry_ts"]+2*ev.engine.DAY
    assert yes["exit_price"] == .15
    assert no["exit_ts"] is None
    assert yes["win"] == no["win"] == 1
    assert yes["price"] == no["price"] == .51
    assert yes["stake"]+no["stake"] <= 300
    assert m["nav"][1] == pytest.approx(m["cash"][1]+.195*yes["qty"]+.805*no["qty"])
    assert m["ending_equity"] == pytest.approx(10000+yes["pnl"]+no["pnl"])
    assert m["worse"] < m["net_pnl"]


@pytest.mark.parametrize("name", ("A2-Protected","S3-NO"))
def test_protected_parity(panel,name):
    data,scans = ev.prepare(panel,name)
    paths,book = ev.simulate(data,scans,name)
    reference,legs = ev.accounts.simulate(data,scans,name)
    assert paths["nav"]==reference["nav"]
    assert paths["cash"]==reference["cash"]
    assert [(t["ticker"],t["qty"]) for t in legs]==[(t["ticker"],t["qty"]) for t in book]
    assert all(t["side"]=="NO" for t in book)


def test_penalty_reduces_kelly_and_does_not_flip_a_side(panel):
    # With two legs the 3% cap still binds, but the split can change.
    small=panel.iloc[[0,2]].copy()
    small["yes_bid"]=.35
    small["yes_ask"]=.37
    for row in small.itertuples():
        ev.replay._bars(False)[row.ticker][1][row.snapshot_ts]=(.35,.37)
    small["p_s3"]=[.45,.45]
    _, (base,_)=ev.run(small,"S3-EV")
    _, (_,penalized)=ev.run(small,"S3-Conservative",small.p_s3,[.03,0])
    assert penalized["qty"] < base["qty"]
    assert penalized["adjusted_edge"]==pytest.approx(base["raw_edge"]-.03)
    m,empty=ev.run(small,"S3-Conservative",small.p_s3,[.8,.8])
    assert not empty and m["net_pnl"]==m["worse"]==0


def test_reject_misaligned_or_late_predictions(panel):
    with pytest.raises(ValueError,match="index"):
        ev.prepare(panel,"S3-Adaptive",panel.p_s3.iloc[::-1])
    with pytest.raises(ValueError,match="unsettled"):
        ev.prepare(panel.assign(adapt_last_ts=panel.entry_ts),"S3-Adaptive",panel.p_s3)
    with pytest.raises(ValueError,match="uncertainty"):
        ev.prepare(panel,"S3-Conservative",panel.p_s3)

