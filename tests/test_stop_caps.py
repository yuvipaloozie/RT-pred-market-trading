"""Portfolio sensitivity checks without the quote archive."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import exit_engine, stop_caps


@pytest.mark.parametrize("strategy,kelly,stop", [
    ("A2", None, False), ("A2", None, True), ("S3-NO", 50, True),
])
def test_frozen_accounts_size_only_after_realization(strategy, kelly, stop):
    """Future outcomes and exit prices must never resize an earlier order."""
    day = exit_engine.DAY
    sale, settlement = 2*day, 6*day
    entries = [100, sale, sale+1, settlement, settlement+1]

    def simulate(outcome, bid):
        scans, forecasts, bars, bids = [], {}, {}, {}
        for i, entry in enumerate(entries):
            key = str(i)
            row = SimpleNamespace(ticker=key, title=key, entry_ts=entry, snapshot_ts=entry-1,
                                  close_ts=entry+5*day, label_ts=settlement if not i else entry+6*day,
                                  strike=65, embargo_proxy_ok=True, yes_bid=.50, yes_ask=.52,
                                  p_s3=.25, outcome_yes=outcome if not i else 0)
            scans.append(((entry, key), [row]))
            forecasts[key, "NO"] = [(entry, .75)]
            bids[key, "NO"] = [(day, 20), (sale, bid)] if not i else []
            bars[key] = ([], {})
        data = SimpleNamespace(bids=bids, forecasts=forecasts, bars=bars, day0=0,
                               dates=[f"2026-01-{i:02d}" for i in range(1, 14)])
        result, _, book = stop_caps.plan(exit_engine, data, scans, strategy, kelly, 100, stop)
        assert result["net_pnl"] == pytest.approx(sum(t["pnl"] for t in book))
        return book[0], [t["qty"] for t in book]

    first, base = simulate(0, 10)
    _, flip_label = simulate(1, 10)
    _, flip_sale = simulate(0, 90)
    if stop:
        assert (first["trigger_ts"], first["exit_ts"]) == (day, sale)
        assert base == flip_label  # A sold position cannot also collect settlement.
        assert base[:2] == flip_sale[:2]
        assert base[2] < flip_sale[2]
    else:
        assert first["trigger_ts"] is first["exit_ts"] is None
        assert base == flip_sale
        assert base[:4] == flip_label[:4]
        assert base[4] > flip_label[4]


def test_cap_can_delay_entries_until_after_proceeds():
    # Four films exhaust a 10% cap. A fifth retries at the sale instant and one second later.
    groups, bids, forecasts, bars = [], {}, {}, {}
    def candidate(i, t):
        tick = str(i)
        key = tick, "NO"
        bids[key] = [(200, 15), (300, 12)] if i == 0 else []
        forecasts.setdefault(key, []).append((t, .75))
        bars[tick] = ([], {})
        row = SimpleNamespace(ticker=tick, title=tick, snapshot_ts=t, entry_ts=t, close_ts=90000,
                              label_ts=92000, strike=75, embargo_proxy_ok=True, yes_bid=.50,
                              yes_ask=.52, p_s3=.25, outcome_yes=1)
        groups.append(((t,tick),[row]))
    for i in range(5):
        candidate(i,100)
    candidate(4,300)
    candidate(4,301)
    data = SimpleNamespace(bids=bids,forecasts=forecasts,bars=bars,day0=0,
                           dates=["2026-01-01","2026-01-02","2026-01-03"])
    hold, dates, _ = stop_caps.plan(exit_engine,data,groups,"A2",None,10,False)
    assert hold["films"]==4 and "4" not in dates
    stop, dates, _ = stop_caps.plan(exit_engine,data,groups,"A2",None,10,True)
    assert stop["films"]==5 and dates["4"]==301
    assert stop["peak_exposure_pct"]<=10


def test_matching_controls_and_caps():
    report = stop_caps.load(Path(__file__).resolve().parents[1])
    rows = report["rows"]
    assert len(rows)==28
    for row in rows:
        hold, = [x for x in rows if x["rule"]=="hold" and all(
            row[key]==x[key] for key in ("strategy","kelly_pct","portfolio_cap_pct"))]
        assert row["delta"]==pytest.approx(row["net_pnl"]-hold["net_pnl"])
        assert row["peak_exposure_pct"]<=row["portfolio_cap_pct"]+1e-8
        assert row["films"]==hold["films"]+row["added_vs_hold"]-row["missed_vs_hold"]
        assert row["changed_dates"]<=row["films"]-row["added_vs_hold"]
        if row["portfolio_cap_pct"]==100:
            assert row["skipped_films"]==row["delayed_films"]==row["changed_dates"]==0
