"""Offline consistency checks. No raw archive needed on CI."""
from pathlib import Path

import pytest

from scripts import read_exits, read_tearsheets


ROOT = Path(__file__).resolve().parents[1]


def test_exits_cover_all_accounts_and_no_double_payouts():
    study = read_exits.load(ROOT)
    assert len(study["rows"]) == 3*27*8
    for row in study["rows"]:
        assert 0 <= row["exit_qty"] <= row["contracts"]
        assert row["triggered"] >= row["exit_legs"]
        assert abs(row["ending_equity"]-10000-row["net_pnl"]) < .001
        if row["scenario"] in ("depth100","thin"):
            assert row["exit_qty"] <= 100 * row["exit_legs"]
    frozen = {(x["strategy"],x["rule"]):x["delta"] for x in study["rows"] if x["scenario"]=="frozen"}
    for d in study["diagnostics"]:
        assert d["placebo_actual"] == frozen[d["strategy"],d["rule"]]
        assert d["p"] <= d["p_holm"] <= 1


def test_bad_baseline_is_rejected():
    study = read_exits.load(ROOT)
    next(x for x in study["rows"] if x["rule"]=="hold")["sharpe"] += .1
    with pytest.raises(ValueError,match="Changed hold"):
        read_exits.validate(study,read_tearsheets.load(ROOT))
