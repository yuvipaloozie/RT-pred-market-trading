"""Synthetic slippage checks with two settlements and one stop."""
from types import SimpleNamespace

import pytest

from scripts import rt_early_stress as stress


def market():
    day = stress.engine.DAY
    data = SimpleNamespace(day0=0, dates=[f"2026-01-{i:02}" for i in range(1, 18)],
                           bars={}, bids={}, forecasts={})
    scans = []
    for name, entry in [("sale", 36000), ("first", 2*day+36000), ("last", 8*day+36000)]:
        ts = entry-36000
        row = SimpleNamespace(ticker=name, event_id=name, title=name, strike=60,
                              entry_ts=entry, snapshot_ts=ts, opened=ts,
                              close_ts=entry+5*day, label_ts=entry+6*day, p_s3=.2,
                              yes_bid=.48, yes_ask=.50, outcome_yes=0, embargo_proxy_ok=True)
        prices = {ts: (.48, .50)}
        if name == "sale":
            # A 21-cent bid would trigger a 54-cent entry, but not a 52-cent one.
            prices.update({day: (.76,.79), day+1: (.78,.80), day+2: (.80,.83)})
        data.bars[name] = (sorted(prices), prices)
        data.forecasts[name,"NO"] = [(entry, .8)]
        data.bids[name,"NO"] = [(t,round(100*(1-p[1]))) for t,p in prices.items()]
        scans.append(((entry, name),[row]))
    return data, scans


def test_repriced_orders_preserve_timing_and_recompute_fees():
    data, scans = market()
    cases = stress._cases(data, scans)
    base = cases["base"]
    assert base["net_pnl"] > cases["stop1"]["net_pnl"]
    assert base["contracts"] > cases["entry2"]["contracts"]
    assert cases["slip2"]["net_pnl"] < cases["entry2"]["net_pnl"]
    assert all((r["films"],r["n_trades"],r["exited"]) == (3,3,1) for r in cases.values())
    groups, paths, _ = stress._plan(data,scans)
    metrics, fills, nav, cash = stress._reprice(data,groups,0,0)
    assert metrics == base
    assert (nav, cash) == (paths["nav"],paths["cash"])
    metrics, fills, _, cash = stress._reprice(data,groups,2,1)
    day = stress.engine.DAY
    qty, fee = stress.engine.order(30000,54,100000)
    assert fills[0] == ("sale",36000,qty,day+1,day+2)
    assert cash[0] == (1000000-qty*54-fee)/100
    assert metrics["exit_fees"] == stress.engine.fee(qty,16)/100


def test_settlement_at_next_entry_does_not_resize_it():
    data, scans = market()
    def stress_path():
        groups, _, _ = stress._plan(data,scans)
        return stress._reprice(data,groups,2,1)
    _, before, nav, _ = stress_path()
    scans[1][1][0].outcome_yes = 1
    _, after, changed, _ = stress_path()
    assert before == after
    assert changed[:8] == nav[:8] and changed[-1] < nav[-1]


def test_invalid_clock_and_unknown_costs():
    data, scans = market()
    groups, _, _ = stress._plan(data,scans)
    with pytest.raises(ValueError,match="order"):
        stress._reprice(data,groups[::-1],1,1)
    with pytest.raises(ValueError,match="execution case"):
        stress._reprice(data,groups,-1,1)
