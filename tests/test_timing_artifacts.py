"""CI checks the published account paths without loading private market files."""
import csv
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import stop_caps, three_scanner
from scripts.audit_paper_timing import ACCOUNTS


def test_published_accounts():
    study = stop_caps.load(".")
    audit = json.loads(Path("data/rt_timing.json").read_bytes())
    assert audit["stop_run"] == study["run_id"]
    with Path("data/paper_rules_replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == audit["days"]
    first = date.fromisoformat(rows[0]["date"])
    assert all(date.fromisoformat(r["date"]) == first+timedelta(days=i) for i, r in enumerate(rows))
    for name, (strategy, kelly, stop) in ACCOUNTS.items():
        ref, = [r for r in study["rows"] if r["portfolio_cap_pct"] == 100
                and (r["strategy"], r["kelly_pct"], r["rule"]) ==
                (strategy, kelly, "relative60" if stop else "hold")]
        base = audit["cases"]["Base"][name]
        nav = np.array([float(r[name]) for r in rows])
        assert nav[0] == study["capital"] == 10000
        assert nav[-1] == base["equity"] == round(10000+ref["net_pnl"], 2)
        assert (base["films"], base["orders"]) == (ref["films"], ref["n_trades"])
        daily = np.diff(nav, prepend=10000)/np.r_[10000, nav[:-1]]
        assert daily.mean()*np.sqrt(365.25)/daily.std(ddof=1) == pytest.approx(ref["sharpe"])
        dd = 100*(1-nav/np.maximum.accumulate(nav))
        assert max(dd) == pytest.approx(ref["max_dd_pct"])
        assert all(audit["cases"][age][name]["films"] <= base["films"] for age in ("1h","6h","12h"))


def test_paper_model_rejects_replacement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("data/paper_s3_inputs.json").write_text(json.dumps({
        "hashes": {"panel.parquet": "wrong"}, "panel": "panel.parquet", "run_id": "original"}))
    Path("panel.parquet").write_bytes(b"new research")
    with pytest.raises(ValueError, match="Frozen S3"):
        three_scanner._paper_panel.__wrapped__()
