"""Cross-check exported annual accounts against raw order and daily ledgers."""
import csv
import json
from pathlib import Path

import pytest


def rows(name):
    with Path(f"data/rt_ev_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_reconcile_ev_exports():
    report = json.loads(Path("data/rt_ev_study.json").read_bytes())
    annual, daily, orders = map(rows, ("annual", "daily", "orders"))
    assert len(annual) == 15
    for name, account in report["accounts"].items():
        balance = 10000
        years = [r for r in annual if r["strategy"] == name]
        assert [r["year"] for r in years] == ["2024", "2025", "2026"]
        for row in years:
            year = row["year"]
            assert float(row["opening"]) == pytest.approx(balance)
            trades = [o for o in orders if o["year"] == year and o["strategy"] == name]
            assert len({o["event_id"] for o in trades}) == int(row["films"])
            assert all(5 <= int(o["horizon_days"]) <= 14 for o in trades)
            for side in ("yes", "no"):
                subset = [o for o in trades if o["side"].lower() == side]
                assert len(subset) == int(row[side + "_orders"])
                net = sum(float(o["pnl"]) for o in subset)
                assert net == pytest.approx(float(row[side + "_pnl"]))
                balance += net
            end = next(r for r in reversed(daily) if r["date"].startswith(year))
            assert balance == pytest.approx(float(end[name]))
            assert balance == pytest.approx(float(row["ending"]))
        assert balance == pytest.approx(account["ending_equity"])

