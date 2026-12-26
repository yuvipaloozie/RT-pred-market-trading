"""Published account and side checks without requiring raw quote history."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.dynamic_replay import _candidate
from scripts.read_tearsheets import load

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("prob,side", [(.65, "YES"), (.35, "NO"), (.50, None), (.56, None)])
def test_two_sided_fee_hurdle(prob, side):
    quote = SimpleNamespace(yes_bid=.48, yes_ask=.52, embargo_proxy_ok=True,
                            strike=75, entry_ts=10, snapshot_ts=9, p_s3=prob)
    choice = _candidate(quote, baseline=False)
    # At 56%, the gross 4c edge falls below 3c after fees.
    assert (choice[3] if choice else None) == side
    assert _candidate(quote, baseline=True)[3] == "NO"


def test_published_accounts():
    report = load(ROOT)
    events, attribution = report["events"], report["comparison"]
    assert set(events) == {"A2", "S3-NO", "S3-2"}
    assert len({e["opportunities"] for e in events.values()}) == 1
    for e in events.values():
        assert e["films"] <= e["opportunities"]
        assert e["films"] <= e["legs"] <= 2*e["films"]
        assert e["mean_film"] * e["films"] == pytest.approx(e["net_pnl"])
    assert sum(t["pnl"] for t in attribution["yes_details"]) == pytest.approx(attribution["yes_pnl"])
    net = events["S3-2"]["net_pnl"]
    assert attribution["yes_pnl"] + attribution["no_pnl"] == pytest.approx(net)
    assert net - events["S3-NO"]["net_pnl"] == pytest.approx(attribution["delta_vs_no"])


def test_stale_input(monkeypatch):
    original = Path.read_bytes
    def changed(path):
        raw = original(path)
        return raw + b" " if path.name == "daily_marks.json" else raw
    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="Stale report input data/daily_marks.json"):
        load(ROOT)
