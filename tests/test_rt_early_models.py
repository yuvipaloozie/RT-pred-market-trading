"""Synthetic film histories exercise the early-vintage models without the archive."""
import numpy as np
import pandas as pd
import pytest

from scripts import rt_early_models as models


def sample(n=22):
    rows = []
    for i in range(n):
        entry = 1600000000 + (i//2)*86400
        r = models.film.features("Film " + "x"*i, entry)
        r.update(event_id=f"E{i}", entry_ts=entry, label_ts=entry+100,
                 final_rt_score=10+(7*i)%90, source="kalshi",
                 release_date=str(pd.Timestamp(entry, unit="s").date()))
        for h in (21,30):
            for source in ("production", "wiki"):
                r[f"t{h}_{source}_ts"] = entry-(h-14)*86400
            for j, name in enumerate(models.TREND):
                r[f"t{h}_{name}"] = np.log1p(i**(j+1)+h)
        rows.append(r)
    frame = pd.DataFrame(rows).set_index("event_id")
    return frame.iloc[:-2], frame.iloc[-1].copy()


def test_early_matches_plain_and_baseline():
    train, row = sample()
    assert models.predict(models.fit(train.iloc[:9],row.entry_ts),row)==dict.fromkeys(models.NAMES,60.)
    fit = models.fit(train.iloc[::-1].reset_index(), row.entry_ts)
    preds = models.predict(fit, row)
    assert tuple(preds)==models.NAMES
    assert all(4 <= value <= 96 for value in preds.values())
    baseline = models.film.fit(train,models.film.FEATURES)
    assert preds["early_s3"]==pytest.approx(models.film.forecast(baseline,row,pd.DataFrame())["score"])
    assert preds["early_ridge"]==models.compact_predict(models.compact_fit(train,row.entry_ts),row)
    assert models.plain_predict(models.plain_fit(train,row.entry_ts),row)=={
        k:preds[k] for k in models.PLAIN}


def test_features_and_reduction_exclude_future_and_market_inputs():
    train, row = sample()
    a = models.fit(train, row.entry_ts)
    expected = models.predict(a,row)
    b = models.fit(train.assign(release_date="2099-01-01", source="unrelated",
                               yes_bid=.88, actual_score=0., volume=1e12), row.entry_ts)
    row["final_rt_score"] = 9999.
    row["yes_bid"] = 0.
    assert expected == models.predict(b,row)
    assert a.pca.n_samples_==len(train)
    assert a.pca.n_components_==4
    assert a.scaler.mean_[0]==pytest.approx(train.length.mean())
    changed = models.predict(a,dict(row,t21_edits=200))
    assert all(expected[k]==changed[k] for k in models.PLAIN)
    assert changed["trend_ridge"]!=expected["trend_ridge"]


def test_missing_vintages_use_training_means():
    train,row = sample()
    train.loc["E0","t30_wiki_ts"]=0
    train["t21_production_ts"]=0
    a = models.fit(train,row.entry_ts)
    assert a.fill[0]==pytest.approx((train.t21_edits-train.t30_edits).iloc[1:].mean())
    assert a.fill[-1]==0.
    row["t30_wiki_ts"]=0
    assert models.predict(a,row)==models.predict(a,dict(row,t30_edits=1e10))


def test_reject_bad_clock_or_duplicate():
    train,row = sample()
    with pytest.raises(ValueError,match="one row"):
        models.fit(pd.concat([train,train.iloc[:1]]),row.entry_ts)
    with pytest.raises(ValueError,match="strictly before"):
        models.fit(train,train.label_ts.max())
    with pytest.raises(ValueError,match="snapshot clock"):
        models.fit(train.assign(t21_wiki_ts=train.entry_ts),row.entry_ts)
    with pytest.raises(ValueError,match="Reversed"):
        models.fit(train.assign(t21_production_ts=train.t30_production_ts),row.entry_ts)
    a = models.fit(train,row.entry_ts)
    with pytest.raises(ValueError,match="snapshot clock"):
        models.predict(a,dict(row,t21_wiki_ts=row.entry_ts))
    with pytest.raises(ValueError,match="after decision"):
        models.predict(a,train.iloc[0])
