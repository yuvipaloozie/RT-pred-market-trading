"""Offline challengers for S3's film score, before the shared market calibration.

Each fit receives one settled observation per movie at a single horizon.
Choices and blend weights are fixed. No market, strike or execution fields
enter these regressors. The caller supplies the incumbent's exact score.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import fundamental_pit as film
else:
    import fundamental_pit as film


NAMES = ("extra_trees", "compact_trees", "compact_ridge", "kernel",
         "expanded", "compact_ensemble")
FULL = tuple(film.FEATURES)
# Keep coverage flags and aggregate production scores instead of sparse subflags.
COMPACT = ("length", "sequel", "production", "t14_prod_trouble_score",
           "t14_source_prestige_score", "wiki", "edits", "bytes", "trouble")
_COMPACT_IDX = [FULL.index(field) for field in COMPACT]


@dataclass(frozen=True)
class Candidates:
    entry_ts: int
    extra_trees: ExtraTreesRegressor
    compact_trees: ExtraTreesRegressor
    compact_ridge: film.RegimeADistributionalPrior
    scaler: StandardScaler
    kernel: KernelRidge
    center: float


def _trees():
    return ExtraTreesRegressor(n_estimators=64, max_depth=4, min_samples_leaf=5,
                               max_features=.75, random_state=20261221, n_jobs=1)


def _check_features(row):
    for source in ("production", "wiki"):
        if row[source] and not 0 < row.get(source + "_ts", 0) < row["entry_ts"]:
            raise ValueError(f"Missing or late {source} snapshot")


def fit(train, entry_ts):
    """Fit only on eligible films. Reject late labels instead of silently filtering."""
    if "event_id" in train.columns:
        train = train.set_index("event_id")
    if train.index.has_duplicates or train.index.hasnans:
        raise ValueError("Each training film must have one row")
    if not ((train.entry_ts < train.label_ts) & (train.label_ts < entry_ts)).all():
        raise ValueError("Training labels must settle strictly before the decision")
    if len(train) < 10:
        return None
    # Ensure a stable order even when two movies enter at the same time.
    train = train.sort_index().sort_values("entry_ts", kind="stable")
    for row in train.to_dict("records"):
        _check_features(row)
    x = train[list(FULL)].to_numpy(dtype=float)
    y = train.final_rt_score.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not train.final_rt_score.between(0, 100).all():
        raise ValueError("Invalid film features or score")
    scaler = StandardScaler().fit(x)
    z = np.clip(scaler.transform(x), -4., 4.)
    center = float(y.mean())
    # Center the kernel target so dissimilar movies revert to the training mean.
    kernel = KernelRidge(alpha=2., kernel="rbf", gamma=.5 / len(FULL)).fit(z, y-center)
    ridge = film.RegimeADistributionalPrior(
        feature_cols=COMPACT, ridge_alpha=30., scale_alpha=50.).fit(train)
    return Candidates(entry_ts, _trees().fit(x, y), _trees().fit(x[:, _COMPACT_IDX], y),
                      ridge, scaler, kernel, center)


def predict(models, row, baseline):
    """Return film score estimates in RT points. Preserve the common cold start."""
    if not 0 <= baseline <= 100:
        raise ValueError("Invalid incumbent score")
    if models is None:
        return dict.fromkeys(NAMES, float(baseline))
    if row["entry_ts"] < models.entry_ts:
        raise ValueError("Model was fitted after this decision")
    _check_features(row)
    x = np.array([[row[field] for field in FULL]], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid film features")
    z = np.clip(models.scaler.transform(x), -4., 4.)
    trees = float(np.clip(models.extra_trees.predict(x)[0], 4., 96.))
    small = float(np.clip(models.compact_trees.predict(x[:, _COMPACT_IDX])[0], 4., 96.))
    ridge = float(models.compact_ridge.predict_dist(row).mean_score)
    kernel = float(np.clip(models.center + models.kernel.predict(z)[0], 4., 96.))
    return dict(extra_trees=trees, compact_trees=small, compact_ridge=ridge, kernel=kernel,
                expanded=baseline / 2 + (trees + ridge + kernel) / 6,
                compact_ensemble=(small + ridge) / 2)
