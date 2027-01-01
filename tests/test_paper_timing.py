"""Exercise the independent account checks without venue data or a paper ledger."""
from types import SimpleNamespace

import pytest

from scripts import audit_paper_timing as audit


@pytest.mark.parametrize("name", audit.ACCOUNTS)
def test_daily_prefix_and_cash_reconciliation(name):
    d = audit.DAY

    def replay(outcome, bid):
        row = SimpleNamespace(ticker="Film-65", event_id="Film", title="Film", strike=65,
                              opened=0, entry_ts=2, snapshot_ts=1, close_ts=5*d, label_ts=6*d,
                              embargo_proxy_ok=True, yes_bid=.50, yes_ask=.52,
                              p_s3=.25, outcome_yes=outcome)
        key = row.ticker, "NO"
        quotes = {1: (.50, .52), d: (.78, .80), 2*d: (1-bid/100-.02, 1-bid/100)}
        data = SimpleNamespace(day0=0, dates=[f"2026-01-0{i}" for i in range(1, 8)],
                               bars={row.ticker: (sorted(quotes), quotes)},
                               bids={key: [(d, 20), (2*d, bid)]}, forecasts={key: [(2, .75)]})
        scans = [((2, row.event_id), [row])]
        paths, trades = audit.account(data, scans, name)
        stop = audit.ACCOUNTS[name][2]
        audit.reconcile(data, scans, paths, trades, stop)
        prefix = audit.prefix((paths, trades), data, 2*d-1)
        paths["cash"][1] += .01
        with pytest.raises(AssertionError):
            audit.reconcile(data, scans, paths, trades, stop)
        return prefix, paths["ending_equity"]

    first, end = replay(0, 15)
    changed, later = replay(1, 70)
    assert first == changed
    assert end != later
