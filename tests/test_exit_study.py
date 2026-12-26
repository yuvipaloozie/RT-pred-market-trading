"""Exit-study checks use tiny fixtures and the published report, without raw market data."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts.exit_study import NAMES, RULES, SCENARIOS, cohort_dates, paired, placebo


def test_differences_pair_film_legs_and_preserve_skips():
    hold = [dict(event_id=e, pnl=0) for e in "aabcd"]
    book = [dict(event_id=e, pnl=p) for e,p in zip("aabcd",[50,-48,-1,10,30])]
    dates = dict(a=1,b=2,c=30*86400,d=31*86400)
    result = paired(hold, book, dates, 3, draws=500)
    assert result["films"] == 4 and result["blocks"] == 2
    assert result["early_delta"] == 1 and result["late_delta"] == 40
    assert result["drop_top3_delta"] == -1
    assert result["mean_delta"] == 10.25
    with pytest.raises(ValueError, match="cohort"):
        paired(hold, book[:-1], dates, 3)


def test_cohorts_share_first_date_across_books():
    a = [dict(event_id="A", entry_ts=267000), dict(event_id="B",entry_ts=170000)]
    b = [dict(event_id="A", entry_ts=300)]
    dates, cutoff = cohort_dates({"one":a,"two":b})
    assert dates == {"A":300,"B":170000}
    assert cutoff == 86400


def test_timing_placebo_excludes_entry_and_close_and_waits_one_bid():
    bids = {("abc","NO"):[(5,10),(6,30),(7,50),(8,70)]}
    leg = dict(entry_ts=5, close_ts=8, label_ts=9, ticker="abc", side="NO", win=0,
               event_id="A",exit_qty=10,exit_price=.50,exit_fee=.18)
    result = placebo(bids, [leg], "stop", draws=50)
    assert result["placebo_mean"] == pytest.approx(4.82)
    assert result["placebo_actual"] == 4.82
    assert result["placebo_p"] == 1


def test_published_exit_grid_matches_daily_hold_and_attribution():
    data = Path(__file__).resolve().parents[1]/"data"
    report = json.loads((data/"exit_study.json").read_bytes())
    daily = json.loads((data/"daily_marks.json").read_bytes())
    assert report["marks_run"] == daily["run_id"]
    run_id = report.pop("run_id")
    assert hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16] == run_id
    index = {(r["strategy"], r["rule"], r["scenario"]):r for r in report["rows"]}
    assert len(index) == len(report["rows"]) == len(NAMES)*len(RULES)*len(SCENARIOS)
    for s in NAMES:
        for sid in SCENARIOS:
            ctrl = index[s,"hold",sid]
            assert ctrl["ending_equity"] == daily["strategies"][s]["nav"][-1]
            assert ctrl["exit_legs"] == ctrl["delta"] == 0
            for rid in RULES:
                r = index[s,rid,sid]
                assert r["net_pnl"]-ctrl["net_pnl"] == pytest.approx(r["delta"])
                assert 0 <= r["winners_sold"] <= r["exit_legs"] <= r["n_trades"]
                if sid == "frozen":
                    assert r["contracts"] == ctrl["contracts"]
                if sid in ("depth100","thin"):
                    assert r["exit_qty"] <= 100*r["exit_legs"]
    assert len(report["diagnostics"]) == len(NAMES)*(len(RULES)-1)
    for test in report["diagnostics"]:
        s,rid = test["strategy"], test["rule"]
        assert test["early_delta"]+test["late_delta"] == pytest.approx(index[s,rid,"base"]["delta"])
        assert test["placebo_actual"] == index[s,rid,"frozen"]["delta"]
        assert test["p"] <= test["p_holm"] <= 1
        assert test["placebo_p"] <= test["placebo_p_holm"] <= 1

