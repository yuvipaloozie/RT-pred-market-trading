"""Fixed film priors for the offline T−21/T−30 comparison.

Each fit sees a single horizon and one settled score per training film. The
caller keeps the existing S3 training schedule and downstream calibration.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rt_quant.models.prior import _logit, _sigmoid

if __package__:
    from . import fundamental_pit as film
    from .rt_ml_candidates import COMPACT, FULL, _check_features
else:
    import fundamental_pit as film
    from rt_ml_candidates import COMPACT, FULL, _check_features


PLAIN = ("early_s3", "early_ridge")
NAMES = (*PLAIN, "trend_ridge", "pca_ridge", "robust_ridge")
TREND = ("edits", "bytes", "t14_prod_section_bytes")
ALPHA = 30.
COMPONENTS = 4


def pair(history, archive):
    """Keep both vintages separate even where newer observations are available."""
    if __package__:
        from . import rt_early_inputs
    else:
        import rt_early_inputs
    return rt_early_inputs.pair(history, archive)


def _train(train, entry_ts):
    if "event_id" in train.columns:
        train = train.set_index("event_id")
    if train.index.has_duplicates or train.index.hasnans:
        raise ValueError("Expected one row per training film")
    if not ((train.entry_ts < train.label_ts) & (train.label_ts < entry_ts)).all():
        raise ValueError("Outcomes must settle strictly before prediction")
    if not train.final_rt_score.between(0, 100).all():
        raise ValueError("Invalid film target")
    if not np.isfinite(train[list(FULL)].to_numpy(dtype=float)).all():
        raise ValueError("Invalid film features")
    for row in train.to_dict("records"):
        _check_features(row)
    train = train.sort_index().sort_values("entry_ts", kind="stable")
    # Rebuild the two inputs to CatBoost's cohort weights from known information.
    # Do not use auxiliary fields, such as actual release dates or final budgets.
    return train[[*FULL, "final_rt_score", "entry_ts"]].assign(
        source="kalshi", release_date=pd.to_datetime(train.entry_ts, unit="s", utc=True).dt.strftime("%Y-%m-%d"))


def _changes(row):
    """Changes in log counts. Edits compare two overlapping 30-day windows."""
    changes = []
    for name in TREND:
        source = "production" if name == "t14_prod_section_bytes" else "wiki"
        earlier, later = (row[f"t{h}_{source}_ts"] for h in (30, 21))
        if not (0 <= earlier < row["entry_ts"] and 0 <= later < row["entry_ts"]):
            raise ValueError("Invalid early snapshot clock")
        if not earlier or not later:
            changes.append(np.nan)
            continue
        if earlier >= later:
            raise ValueError("Reversed early snapshots")
        delta = float(row["t21_"+name]) - float(row["t30_"+name])
        if not np.isfinite(delta):
            raise ValueError("Invalid early feature")
        changes.append(delta)
    return np.array(changes)


def _check_row(model, row):
    if row["entry_ts"] < model.entry_ts:
        raise ValueError("Model fitted after decision")
    _check_features(row)
    if not np.isfinite([row[c] for c in FULL]).all():
        raise ValueError("Invalid film features")


@dataclass(frozen=True)
class Plain:
    entry_ts: int
    s3: tuple | None
    ridge: film.RegimeADistributionalPrior


def _plain(train, entry_ts, with_s3=True):
    if len(train) < 10:
        return None
    s3 = film.fit(train, film.FEATURES) if with_s3 else None
    ridge = film.RegimeADistributionalPrior(
        feature_cols=COMPACT, ridge_alpha=ALPHA, scale_alpha=50.).fit(train)
    return Plain(entry_ts, s3, ridge)


def compact_fit(train, entry_ts):
    return _plain(_train(train, entry_ts), entry_ts, with_s3=False)


def compact_predict(model, row):
    if model is None:
        return 60.
    _check_row(model, row)
    return float(model.ridge.predict_dist(row).mean_score)


def plain_fit(train, entry_ts):
    return _plain(_train(train, entry_ts), entry_ts)


def plain_predict(model, row):
    if model is None:
        return dict.fromkeys(PLAIN, 60.)
    ridge = compact_predict(model, row)
    if model.s3 is None:
        raise ValueError("Fit S3 before predicting")
    # The market calibration consumes only the film mean, never strike information.
    score = film.forecast(model.s3, row, pd.DataFrame())["score"]
    return dict(early_s3=score, early_ridge=ridge)


@dataclass(frozen=True)
class Models:
    plain: Plain
    fill: np.ndarray
    scaler: StandardScaler
    trend: Ridge
    pca: PCA
    reduced: Ridge
    robust: Ridge


def fit(train, entry_ts):
    data = _train(train, entry_ts)
    if len(data) < 10:
        return None
    if "event_id" in train.columns:
        train = train.set_index("event_id")
    changes = np.stack([_changes(r) for r in train.loc[data.index].to_dict("records")])
    # No coverage flag for a missing pair. An entirely missing training column
    # is constant at zero and receives no weight in that fit.
    fill = np.nansum(changes, axis=0) / np.maximum(1, np.isfinite(changes).sum(axis=0))
    x = np.column_stack((data[list(COMPACT)], np.where(np.isnan(changes), fill, changes)))
    scaler = StandardScaler()
    z = np.clip(scaler.fit_transform(x), -4., 4.)
    y = _logit(data.final_rt_score.to_numpy(dtype=float) / 100)
    trend = Ridge(alpha=ALPHA).fit(z, y)
    pca = PCA(n_components=COMPONENTS, svd_solver="full").fit(z)
    reduced = Ridge(alpha=ALPHA).fit(pca.transform(z), y)
    # One Huber reweighting step with a median absolute deviation scale.
    residual = y - trend.predict(z)
    scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    threshold = max(1e-8, 1.345 * scale)
    weights = threshold / np.maximum(np.abs(residual), threshold)
    robust = Ridge(alpha=ALPHA).fit(z, y, sample_weight=weights)
    return Models(_plain(data, entry_ts), fill, scaler, trend, pca, reduced, robust)


def predict(models, row):
    if models is None:
        return dict.fromkeys(NAMES, 60.)
    scores = plain_predict(models.plain, row)
    changes = _changes(row)
    x = np.r_[[row[c] for c in COMPACT], np.where(np.isnan(changes), models.fill, changes)]
    z = np.clip(models.scaler.transform(x.reshape(1, -1)), -4., 4.)
    logits = (models.trend.predict(z)[0], models.reduced.predict(models.pca.transform(z))[0],
              models.robust.predict(z)[0])
    for name, value in zip(NAMES[2:], logits, strict=True):
        scores[name] = float(np.clip(100 * _sigmoid(value), 4., 96.))
    return scores
