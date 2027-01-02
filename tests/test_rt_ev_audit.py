"""Independent known-answer ledger checks. No archive or engine dependencies."""
from types import SimpleNamespace

import pytest

from scripts.rt_ev_audit import DAY, verify


@pytest.fixture
def account():
    bars = {100: (.48, .50), DAY: (.20, .22), DAY+1: (0, .42), 2*DAY: (.19, .21)}
    data = SimpleNamespace(day0=0, dates=[f"1970-01-0{i}" for i in range(1, 8)],
                           bars={"T": (None, bars)})
    row = SimpleNamespace(ticker="T", event_id="film", strike=60, entry_ts=100,
                          horizon_days=5, close_ts=5*DAY+100, label_ts=6*DAY+100,
                          opened=1, snapshot_ts=100, yes_bid=.48, yes_ask=.50,
                          embargo_proxy_ok=True, p_s3=.7, outcome_yes=1)
    trade = dict(ticker="T", event_id="film", strike=60, entry_ts=100, snapshot_ts=100,
                 close_ts=row.close_ts, label_ts=row.label_ts, side="YES", qty=100,
                 price=.50, fee=1.75, stake=51.75, trigger_ts=DAY, exit_ts=2*DAY,
                 exit_qty=100, exit_price=.19, exit_fee=1.08, win=1, pnl=-33.83)
    metrics = dict(cash=[9948.25]*2+[9966.17]*5, nav=[9997.25, 9969.25]+[9966.17]*5,
                   ending_equity=9966.17, net_pnl=-33.83, n_trades=1, films=1)
    return data, [((100, "film"), [row])], metrics, [trade]


def test_yes_stop_skips_zero_bid_and_ignores_eventual_win(account):
    assert verify(*account, "S3-EV")["orders"] == 1


def test_no_receives_dollar_at_label_only(account):
    data, scans, metrics, trades = account
    row = scans[0][1][0]
    row.p_s3, row.outcome_yes = .20, 0
    data.bars["T"][1].update({row.close_ts: (.09, .11), row.close_ts+1: (.01, .03)})
    trades[0].update(side="NO", price=.52, stake=53.75, trigger_ts=None, exit_ts=None,
                     exit_qty=0, exit_price=None, exit_fee=0, pnl=46.25)
    metrics.update(cash=[9946.25]*6+[10046.25], ending_equity=10046.25, net_pnl=46.25,
                   nav=[9997.25, 10025.25]+[10026.25]*3+[10036.25, 10046.25])
    assert verify(*account, "S3-NO")["orders"] == 1


@pytest.mark.parametrize("field,value", [
    ("exit_ts", DAY), ("price", .48), ("fee", 1.74), ("exit_fee", 1.07), ("pnl", 48.25),
])
def test_catches_corrupt_transactions(account, field, value):
    account[3][0][field] = value
    with pytest.raises(ValueError):
        verify(*account, "S3-EV")


def test_rejects_training_at_entry(account):
    account[1][0][1][0].s3_train_ts = 100
    with pytest.raises(ValueError, match="Late input"):
        verify(*account, "S3-EV")


def test_catches_bad_mark_even_when_ending_equity_matches(account):
    account[2]["nav"][0] += .01
    with pytest.raises(ValueError, match="Daily NAV"):
        verify(*account, "S3-EV")
