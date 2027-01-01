"""Tiny quote histories exercise cash, timing and forecast boundaries without raw data."""
from types import SimpleNamespace

import pytest

from scripts import exit_engine as engine

D = engine.DAY


def leg(ticker="a", entry=1, win=1):
    return dict(event_id=ticker, title=ticker, ticker=ticker, strike=65, side="NO",
                price=.50, qty=10, fee=.18, stake=5.18, win=win, entry_ts=entry,
                snapshot_ts=entry-1, close_ts=5*D, label_ts=6*D)


def sample(*legs):
    keys = [(t["ticker"], t["side"]) for t in legs]
    return SimpleNamespace(
        dates=[f"2026-01-0{i}" for i in range(1, 8)], day0=0,
        groups={"A2":[(t["entry_ts"],3000,[(t,3000)]) for t in legs]},
        bids={key:[(D,20),(2*D,80),(3*D,55),(4*D,45),(5*D,99)] for key in keys},
        forecasts={key:[(t["entry_ts"],.90)] for key,t in zip(keys,legs)},
        bars={key[0]:([],{}) for key in keys})


@pytest.mark.parametrize("rule,threshold,signal,execution",[
    ("stop",30,D,2*D), ("relative",60,D,2*D), ("profit",20,2*D,3*D),
    ("high",80,2*D,3*D), ("trail",35,4*D,None), ("time",1,4*D,4*D),
    ("hold",0,None,None), ("ev",0,None,None)])
def test_bid_timing(rule, threshold, signal, execution):
    s, (t,) = engine.replay(sample(leg()), "A2", rule, threshold, recycle=False)
    assert t["trigger_ts"] == signal
    assert t["exit_ts"] == execution
    assert s["ending_equity"] == pytest.approx(10000+t["pnl"])


def test_refresh_uses_only_available_forecasts_and_net_sale_value():
    d = sample(leg())
    d.forecasts["a","NO"].extend([(2*D,.795),(3*D,.5)])
    _,(t,) = engine.replay(d,"A2","refresh",0,recycle=False)
    # An 80c bid at day 2 nets less than 79.5c. Day 3 update changes the decision.
    assert t["fair_ts"] == t["trigger_ts"] == 3*D
    assert t["exit_ts"] == 4*D


def test_partial_exit_and_settlement_reconcile():
    d = sample(leg())
    s,(t,) = engine.replay(d,"A2","partial",20,recycle=False,paths=True)
    assert t["exit_qty"] == 5 and t["exit_fee"] == .09
    assert t["pnl"] == 2.48
    assert s["cash"][3] == 9997.48
    assert s["cash"][-1] == s["nav"][-1] == 10002.48
    assert s["avg_days"] == pytest.approx(4.5-1/D)


def test_depth_delay_and_worse_sale_on_losing_leg():
    d = sample(leg(win=0))
    _,(t,) = engine.replay(d,"A2","stop",30,recycle=False,depth=3,delay=2,slip=5)
    assert t["exit_qty"] == 3 and t["exit_price"] == .50
    assert t["pnl"] == -3.74
    _,(t,) = engine.replay(d,"A2","stop",30,recycle=False,depth=0)
    assert t["pnl"] == -5.18 and t["exit_ts"] is None


def test_recycled_cash_affects_only_later_entries():
    def sizes(ts):
        _,trades = engine.replay(sample(leg(),leg("b",entry=ts)),"A2","stop",30)
        return [t["qty"] for t in trades]
    a,b = sizes(2*D)
    assert a == b
    assert sizes(2*D+1)[1] > a


def test_whole_film_sends_sibling_to_its_own_next_bid():
    a,b = leg(),leg("b")
    b["event_id"] = a["event_id"]
    d = sample(a,b)
    d.groups["A2"] = [(1,6000,[(a,3000),(b,3000)])]
    d.bids["b","NO"] = [(D,60),(3*D,70)]
    _,trades = engine.replay(d,"A2","film",30,recycle=False)
    assert [t["trigger_ts"] for t in trades] == [D,D]
    assert [t["exit_ts"] for t in trades] == [2*D,3*D]


def test_invalid_execution_delay():
    with pytest.raises(ValueError):
        engine.replay(sample(leg()),"A2","stop",30,delay=0)


def test_no_orders_leave_capital_idle():
    data = sample()
    result, trades = engine.replay(data, "A2", "relative", 60, paths=True)
    assert not trades and result["contracts"] == 0
    assert result["avg_days"] is None
    assert result["nav"] == result["cash"] == [10000] * len(data.dates)


@pytest.mark.parametrize("field,value", [
    ("snapshot_ts", 2), ("snapshot_ts", -D), ("close_ts", 1), ("label_ts", 1),
])
def test_frozen_trade_requires_valid_as_of_times(field, value):
    t = leg()
    t[field] = value
    with pytest.raises(ValueError, match="Invalid trade timeline"):
        engine.replay(sample(t), "A2", "hold", 0)


def test_cannot_replay_prior_entry_after_releasing_future_proceeds():
    d = sample(leg(), leg("later", 3*D), leg("earlier", D))
    with pytest.raises(ValueError, match="Out-of-order entry"):
        engine.replay(d, "A2", "relative", 60)
