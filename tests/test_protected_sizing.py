"""Check the film cap comparison without the private historical archive."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import protected_sizing as study


def test_published_paths_match_frozen_account_and_metrics():
    report = json.loads(Path("data/protected_sizing.json").read_bytes())
    assert report["run_id"] == study.stop_caps.fingerprint(report)
    assert report["stop_run"] == study.stop_caps.load(".")["run_id"]
    assert report["capital"] == 10000
    with Path("data/paper_rules_replay.csv").open() as stream:
        original = list(csv.DictReader(stream))
    assert report["dates"] == [r["date"] for r in original]
    assert report["rows"][0]["nav"] == [float(r["S3-NO Protected"]) for r in original]
    assert [r["film_cap_pct"] for r in report["rows"]] == [3, 5, 6, 8, 10]
    for row in report["rows"]:
        assert (row["films"], row["n_trades"], row["triggered"], row["exited"]) == (89, 138, 40, 34)
        nav = np.array(row["nav"])
        assert nav[-1] == row["ending_equity"]
        metrics = study.engine.daily.metrics(nav, np.zeros_like(nav), report["dates"])
        for key in ("return_pct", "max_dd_pct", "sharpe", "weekly_sharpe", "sortino"):
            assert metrics[key] == pytest.approx(row[key])


def test_film_cap_is_shared_by_two_strikes():
    d = study.engine.DAY
    rows = [SimpleNamespace(ticker=f"film-{strike}", event_id="film", title="film", strike=strike,
                            entry_ts=2, snapshot_ts=1, close_ts=5*d, label_ts=6*d, embargo_proxy_ok=True,
                            yes_bid=.50, yes_ask=.52, p_s3=.25, outcome_yes=False) for strike in (65, 70)]
    data = SimpleNamespace(day0=0, dates=[f"2026-01-0{i}" for i in range(1, 8)],
                           bars={r.ticker: ([1], {1: (.50, .52)}) for r in rows},
                           bids={(r.ticker, "NO"): [] for r in rows},
                           forecasts={(r.ticker, "NO"): [(2, .75)] for r in rows})
    _, _, trades = study.stop_caps.plan(study.engine, data, [((2, "film"), rows)], "S3-NO", 50, 100, True)
    quotes = {(r.ticker, r.entry_ts): r for r in rows}
    for cap in (3, 6):
        result = study.resize(data, quotes, trades, cap)
        assert result["n_trades"] == 2
        assert cap - .02 < result["peak_exposure_pct"] <= cap
