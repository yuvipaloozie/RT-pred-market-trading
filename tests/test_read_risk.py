"""Verify published studies on CI without the raw archive."""
from pathlib import Path

from scripts.read_risk import load


def test_shared_accounts_and_caps():
    report = load(Path(__file__).resolve().parents[1])
    assert report["fills"]["grid_run"] == report["sizing"]["run_id"]
    for r in report["sizing"]["rows"]:
        assert r["peak_exposure_pct"] <= r["portfolio_cap_pct"] + 1e-7
        assert r["n_trades"] <= r["films"] * r["strikes"]
    for r in report["fills"]["rows"]:
        assert r["contracts"] <= r["depth"] * r["n_trades"]
    for r in report["calibration"]["replays"]:
        assert round(r["yes_pnl"] + r["no_pnl"], 2) == r["net_pnl"]
        if r["strategy"] != "S3-2":
            assert r["yes_legs"] == 0
    for accounts in report["stress"]["scenarios"].values():
        assert set(accounts) == {"A2", "S3-NO", "S3-2"}
