"""S3 timing, eligibility and feature provenance without private venue files."""
from copy import deepcopy
import json

import pandas as pd
import pytest

from scripts import rt_window_models as models


MID = "kalshi:KXRTMOANA2"


def scans():
    records = json.loads((models.early.EXTRA / "features.json").read_bytes())[MID]
    close = int(pd.Timestamp(records["21"]["close_date"], tz="UTC").timestamp()) + 36000
    raw = pd.DataFrame([dict(movie_id=MID, event_id=MID.split(":")[1], title="Moana 2",
                             horizon_days=h, close_ts=close, entry_ts=close-h*86400)
                        for h in (30, 29, 21, 20, 14, 0)])
    return records, raw


def test_asof_snapshots_and_independent_original_fields(monkeypatch):
    records, raw = scans()
    wiki = {MID: dict(records["21"], cutoff_date=records["21"]["close_date"])}
    monkeypatch.setattr(models, "_original", lambda: (wiki, {}))
    output = models.feature_rows(raw).set_index("horizon_days")
    assert output.wiki_source.tolist() == ["none", "T30", "T30", "T21", "T21", "T21"]
    assert (output.wiki_ts < output.entry_ts).all()
    assert (output.production_ts < output.entry_ts).all()
    wiki[MID]["cutoff_date"] = (pd.Timestamp(records["21"]["cutoff_date"])
                                + pd.Timedelta(days=2)).date().isoformat()
    mixed = models.feature_rows(raw).set_index("horizon_days")
    assert mixed.loc[14, "wiki_source"] == "original"
    assert mixed.loc[14, "production_source"] == "T21"
    same = models.feature_rows(raw, consolidated=False).set_index("horizon_days")
    assert same.loc[14, "production_source"] == "none"
    assert same.loc[20, "production_source"] == "T21"
    assert not models.feature_rows(raw, original_only=True).production.any()


def test_cutoff_tie_and_unavailable_revision_cannot_change_prior(monkeypatch):
    records, raw = scans()
    monkeypatch.setattr(models, "_original", lambda: ({}, {}))
    raw = raw.iloc[[2]].copy()
    raw["entry_ts"] = records["21"]["cutoff_ts"]
    expected = models.feature_rows(raw, {MID: records})
    assert expected.wiki_source.item() == "T30"
    altered = deepcopy(records)
    altered["21"].update(wiki_edits_30d=999999, t14_prod_section_bytes=999999)
    pd.testing.assert_frame_equal(expected, models.feature_rows(raw, {MID: altered}))


def test_prior_ignores_labels_at_or_after_decision(monkeypatch):
    def fit(train, fields):
        assert len(train) == 10
        return train.final_rt_score.mean()

    def predict(model, row, quotes):
        assert "final_rt_score" not in row and "label_ts" not in row
        return {"score": model if model is not None else 60.}

    monkeypatch.setattr(models, "_original", lambda: ({}, {}))
    monkeypatch.setattr(models.film, "fit", fit)
    monkeypatch.setattr(models.film, "forecast", predict)
    raw = pd.DataFrame([dict(event_id=str(i), movie_id="kalshi:"+str(i), horizon_days=30,
                             ticker="test"+str(i), strike=50, entry_ts=i+100, snapshot_ts=i+99,
                             title="Test", label_ts=i+102, actual_score=i, is_festival_premiere=int(i<10))
                        for i in range(16)])
    before = models.film_priors(raw, {})
    assert before.film_train_n.tolist() == [0, 0, 10, 10, 10, 10]
    assert before.film_mean.iloc[2] == 4.5
    cut = raw.iloc[12].entry_ts
    raw.loc[raw.label_ts >= cut, "actual_score"] = 100
    short = models.film_priors(raw[raw.entry_ts <= cut], {})
    assert short.film_mean.tolist() == before.film_mean.iloc[:3].tolist()
    raw.loc[0, "snapshot_ts"] = 101
    with pytest.raises(ValueError, match="clock"):
        models.film_priors(raw, {})
