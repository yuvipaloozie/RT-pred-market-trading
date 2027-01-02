"""Synthetic film snapshots exercise the challenger fits without private data."""
import pandas as pd
import pytest

from scripts import rt_ml_candidates as models


def history(n=32):
    rows = []
    for i in range(n):
        entry = 1600000000 + (i // 2) * 86400
        features = models.film.features("Movie " + "x" * i, entry)
        rows.append(dict(features, event_id=f"E{i}", entry_ts=entry, label_ts=entry+100,
                         final_rt_score=20+2*i, actual_score=20+2*i, volume=200*i))
    return pd.DataFrame(rows).set_index("event_id")


def test_cold_start_and_fixed_blends():
    data = history()
    row = data.iloc[-1]
    cold = models.fit(data.iloc[:9], row.entry_ts)
    assert models.predict(cold, row, 60.) == dict.fromkeys(models.NAMES, 60.)
    fitted = models.fit(data.iloc[:-2], row.entry_ts)
    scores = models.predict(fitted, row, 65.)
    assert tuple(scores) == models.NAMES
    assert all(4 <= v <= 96 for v in scores.values())
    assert scores["expanded"] == pytest.approx(
        65./2 + (scores["extra_trees"] + scores["compact_ridge"] + scores["kernel"])/6)
    assert scores["compact_ensemble"] == pytest.approx(
        (scores["compact_trees"] + scores["compact_ridge"])/2)
    assert fitted.scaler.mean_[models.FULL.index("length")] == data.iloc[:-2].length.mean()


def test_no_future_labels_market_fields_or_order_effect():
    data = history()
    row = data.iloc[-1].copy()
    train = data.iloc[:-2]
    a = models.predict(models.fit(train, row.entry_ts), row, 64.)
    # Change non-features in the training set, and all target values at prediction.
    train = train.assign(actual_score=100., volume=1e9, outcome_yes=1, yes_bid=.99)
    row["actual_score"] = row["final_rt_score"] = -999.
    row["volume"] = 1e9
    b = models.predict(models.fit(train.iloc[::-1].reset_index(), row.entry_ts), row, 64.)
    assert a == b


def test_training_rejects_duplicate_film_or_unsettled_outcome():
    train = history()
    cutoff = train.label_ts.max()
    with pytest.raises(ValueError, match="strictly before"):
        models.fit(train, cutoff)
    with pytest.raises(ValueError, match="one row"):
        models.fit(pd.concat([train, train.iloc[:1]]), cutoff+1)


@pytest.mark.parametrize("source", ["production", "wiki"])
def test_no_future_snapshots_or_future_fits(source):
    train = history()
    cutoff = train.label_ts.max()+1
    fitted = models.fit(train, cutoff)
    row = train.iloc[-1].to_dict()
    with pytest.raises(ValueError, match="fitted after"):
        models.predict(fitted, row, 60.)
    row.update(entry_ts=cutoff)
    row[source] = 1
    row[source+"_ts"] = cutoff
    with pytest.raises(ValueError, match="snapshot"):
        models.predict(fitted, row, 60.)
    train.loc["E0", source] = 1
    train.loc["E0", source+"_ts"] = cutoff
    with pytest.raises(ValueError, match="snapshot"):
        models.fit(train, cutoff)


def test_compact_arms_ignore_omitted_features():
    data = history()
    train, row = data.iloc[:-2], data.iloc[-1].copy()
    a = models.predict(models.fit(train, row.entry_ts), row, 64.)
    row["colon"] = 1
    b = models.predict(models.fit(train.assign(colon=train.length % 2), row.entry_ts), row, 64.)
    for key in ("compact_trees", "compact_ridge", "compact_ensemble"):
        assert a[key] == b[key]
