"""Upgraded Phase 1 distributional base-rate models and market-anchored logit calibration.

Provides three complementary distributional PDF/CDF models returning `BetaScoreDist`
on [0, 100]:
  1. `HierarchicalEBBetaPrior`: Precision-weighted Bayesian hierarchical additive model
     combining Director, Writer, Studio, Genre, MPAA, Window, Franchise, and
     Prior-Installment effects with Ridge meta-weights + heteroscedastic Beta scale.
  2. `HistGBDTDistributionalPrior`: Regularized HistGradientBoostingRegressor on logit-RT
     with out-of-fold residual scale estimation and optional cohort-shift sample weighting.
  3. `EnsembleDistributionalPrior`: Mixture moment-matching ensemble combining
     `RegimeADistributionalPrior`, `HierarchicalEBBetaPrior`, and
     `HistGBDTDistributionalPrior` via the exact Law of Total Variance (within-model
     aleatoric variance + between-model epistemic disagreement variance).

Also exposes `fit_market_anchored_logit`, a slope-anchored L2-regularized Newton-Raphson
logistic calibrator shrinking slope beta -> 1.0 and intercept/extra features -> 0.0.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from rt_quant.features.eb_features import FEATURE_COLUMNS
from rt_quant.models.prior import (
    BetaScoreDist,
    RegimeADistributionalPrior,
    _logit,
    _sigmoid,
    beta_from_mean_std,
)


def _row_float(row: Mapping | pd.Series, key: str, default: float = 0.0) -> float:
    val = row.get(key, default)
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _weighted_std(values: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return 19.0
    if weights is None:
        return float(np.std(vals))
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float(np.std(vals))
    mu = float(np.sum(w * vals) / w_sum)
    var = float(np.sum(w * (vals - mu) ** 2) / w_sum)
    return math.sqrt(max(var, 1e-8))


def compute_cohort_weights(
    df: pd.DataFrame,
    recency_halflife_days: float = 1460.0,
    kalshi_boost: float = 2.0,
    commercial_boost: float = 1.25,
) -> np.ndarray:
    """Compute cohort-shift sample weights upweighting recent & commercial/Kalshi releases."""
    n = len(df)
    if n == 0:
        return np.ones(0, dtype=float)

    weights = np.ones(n, dtype=float)

    # 1. Recency decay (with 0.35 floor so historical films retain statistical power)
    if "release_date" in df.columns:
        dts = pd.to_datetime(df["release_date"], errors="coerce")
        if dts.notna().any():
            max_dt = dts.max()
            days_ago = (max_dt - dts).dt.days.fillna(recency_halflife_days).clip(lower=0.0).to_numpy(dtype=float)
            decay = np.exp(-math.log(2.0) * days_ago / max(recency_halflife_days, 30.0))
            weights *= 0.35 + 0.65 * decay

    # 2. Commercial / Kalshi-like release boost
    source_vals = (
        df["source"].fillna("").astype(str).str.lower().to_numpy()
        if "source" in df.columns
        else np.full(n, "", dtype=object)
    )
    has_budget = (
        df["has_budget"].fillna(0.0).to_numpy(dtype=float)
        if "has_budget" in df.columns
        else np.zeros(n, dtype=float)
    )
    log_budget = (
        df["log_budget"].fillna(0.0).to_numpy(dtype=float)
        if "log_budget" in df.columns
        else np.zeros(n, dtype=float)
    )
    is_franchise = (
        df["is_franchise"].fillna(0.0).to_numpy(dtype=float)
        if "is_franchise" in df.columns
        else np.zeros(n, dtype=float)
    )

    commercial_budget_thresh = math.log1p(15.0)
    for i in range(n):
        if "kalshi" in source_vals[i]:
            weights[i] *= kalshi_boost
        elif (has_budget[i] > 0.5 and log_budget[i] >= commercial_budget_thresh) or is_franchise[i] > 0.5:
            weights[i] *= commercial_boost

    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 0.0 else np.ones(n, dtype=float)


def combine_beta_mixture(
    dists: Sequence[BetaScoreDist],
    weights: Optional[Sequence[float]] = None,
    min_conc: float = 2.5,
    max_conc: float = 35.0,
    min_std: float = 8.0,
    max_std: float = 28.0,
) -> BetaScoreDist:
    """Moment-match a weighted mixture of BetaScoreDists via the exact Law of Total Variance.

    Total variance = E[Var(S | M)] + Var(E[S | M]), explicitly incorporating
    between-model epistemic disagreement variance.
    """
    if not dists:
        return beta_from_mean_std(68.0, 20.0, min_conc=min_conc, max_conc=max_conc)

    if weights is None:
        w = np.full(len(dists), 1.0 / len(dists), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(dists):
            raise ValueError("weights length must match dists length.")
        w = np.clip(w, 0.0, None)
        s = float(np.sum(w))
        w = w / s if s > 0.0 else np.full(len(dists), 1.0 / len(dists), dtype=float)

    means = np.array([d.mean_score for d in dists], dtype=float)
    stds = np.array([d.std_score for d in dists], dtype=float)

    ens_mean = float(np.sum(w * means))
    within_var = float(np.sum(w * (stds ** 2)))
    epistemic_var = float(np.sum(w * ((means - ens_mean) ** 2)))
    ens_std = float(np.clip(math.sqrt(max(within_var + epistemic_var, 1e-6)), min_std, max_std))
    return beta_from_mean_std(ens_mean, ens_std, min_conc=min_conc, max_conc=max_conc)


class HierarchicalEBBetaPrior:
    """Precision-weighted Bayesian hierarchical additive Beta distributional prior.

    Models each movie's logit-RT residual over `global_prior_mean` as a Ridge-weighted
    combination of precision-scaled Empirical-Bayes effects (Director, Writer, Studio,
    Genre, MPAA, Window, Franchise, Prior Installment) plus film-level context, paired
    with a precision-aware heteroscedastic Beta scale model.
    """

    def __init__(
        self,
        meta_alpha: float = 30.0,
        scale_alpha: float = 45.0,
        cohort_weighting: bool = False,
    ) -> None:
        self.meta_alpha = float(meta_alpha)
        self.scale_alpha = float(scale_alpha)
        self.cohort_weighting = bool(cohort_weighting)
        self.mean_scaler = StandardScaler()
        self.scale_scaler = StandardScaler()
        self.meta_model = Ridge(alpha=self.meta_alpha)
        self.scale_model = Ridge(alpha=self.scale_alpha)
        self.base_std_score_: float = 19.0
        self.fallback_prior_mean_: float = 68.0
        self.is_fitted_: bool = False
        self._small_sample_fallback: bool = False

    @staticmethod
    def _extract_row_vectors(row: Mapping | pd.Series, fallback_prior: float = 68.0) -> tuple[float, np.ndarray, np.ndarray]:
        prior_mean = _row_float(row, "global_prior_mean", fallback_prior)
        dir_eb = _row_float(row, "director_eb_score", prior_mean)
        dir_prec = _row_float(row, "director_eb_precision", _row_float(row, "director_has_history", 0.0) * 0.35)
        wr_eb = _row_float(row, "writer_eb_score", prior_mean)
        wr_hist = _row_float(row, "writer_has_history", 0.0)
        stu_eb = _row_float(row, "studio_eb_score", prior_mean)
        stu_prec = _row_float(row, "studio_eb_precision", 0.5)
        gen_eb = _row_float(row, "genre_eb_score", prior_mean)
        mpaa_eb = _row_float(row, "mpaa_eb_score", prior_mean)
        win_eb = _row_float(row, "window_eb_score", prior_mean)
        fra_eb = _row_float(row, "franchise_eb_score", prior_mean)
        prev_rt = _row_float(row, "prev_installment_rt_score", prior_mean)
        has_prev = _row_float(row, "has_prev_installment", 0.0)

        is_seq = _row_float(row, "is_sequel", 0.0)
        is_fra = _row_float(row, "is_franchise", 0.0)
        is_fest = _row_float(row, "is_festival_premiere", 0.0)
        is_q4 = _row_float(row, "is_awards_q4", 0.0)
        is_dump = _row_float(row, "is_dump_window", 0.0)
        log_bud = _row_float(row, "log_budget", math.log1p(35.0))
        has_bud = _row_float(row, "has_budget", 0.0)
        rt_norm = _row_float(row, "runtime_norm", 0.0)
        hype_div = _row_float(row, "hype_base_divergence", 0.0)

        d_dir = (dir_eb - prior_mean) / 25.0
        d_wr = (wr_eb - prior_mean) / 25.0
        d_stu = (stu_eb - prior_mean) / 25.0
        d_gen = (gen_eb - prior_mean) / 25.0
        d_mpaa = (mpaa_eb - prior_mean) / 25.0
        d_win = (win_eb - prior_mean) / 25.0
        d_fra = (fra_eb - prior_mean) / 25.0
        d_prev = ((prev_rt - prior_mean) / 25.0) * has_prev

        x_mean = np.array(
            [
                d_dir,
                d_dir * dir_prec,
                d_wr,
                d_wr * wr_hist,
                d_stu,
                d_stu * stu_prec,
                d_gen,
                d_mpaa,
                d_win,
                d_fra,
                d_prev,
                has_prev,
                is_seq,
                is_fra,
                is_fest,
                is_q4,
                is_dump,
                log_bud * has_bud,
                has_bud,
                rt_norm,
                hype_div,
            ],
            dtype=float,
        )

        # Precision & structural uncertainty indicators for heteroscedastic scale
        x_scale = np.array(
            [
                dir_prec,
                stu_prec,
                wr_hist,
                has_prev,
                is_fra,
                is_fest,
                is_dump,
                has_bud,
                abs(d_dir) + abs(d_stu),
            ],
            dtype=float,
        )
        return prior_mean, x_mean, x_scale

    def _build_matrices(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        priors: list[float] = []
        xm_list: list[np.ndarray] = []
        xs_list: list[np.ndarray] = []
        for _, r in df.iterrows():
            p, xm, xs = self._extract_row_vectors(r, self.fallback_prior_mean_)
            priors.append(p)
            xm_list.append(xm)
            xs_list.append(xs)
        return (
            np.asarray(priors, dtype=float),
            np.vstack(xm_list),
            np.vstack(xs_list),
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "HierarchicalEBBetaPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        if len(valid) < 5:
            self.fallback_prior_mean_ = float(valid["final_rt_score"].mean()) if len(valid) > 0 else 68.0
            self.base_std_score_ = 20.0
            self._small_sample_fallback = True
            self.is_fitted_ = True
            return self

        self._small_sample_fallback = False
        self.fallback_prior_mean_ = float(valid["final_rt_score"].mean())
        priors, X_mean, X_scale = self._build_matrices(valid)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)

        prior_logit = _logit(priors / 100.0)
        y_resid_logit = _logit(y_score / 100.0) - prior_logit

        weights = sample_weight
        if weights is None and self.cohort_weighting:
            weights = compute_cohort_weights(valid)

        Xm_s = self.mean_scaler.fit_transform(X_mean)
        self.meta_model.fit(Xm_s, y_resid_logit, sample_weight=weights)

        pred_logit = prior_logit + self.meta_model.predict(Xm_s)
        pred_score = 100.0 * _sigmoid(pred_logit)
        resid = y_score - pred_score

        df_inflate = math.sqrt(len(valid) / max(1.0, len(valid) - X_mean.shape[1] - 1.0))
        df_inflate = min(df_inflate, 1.35)
        self.base_std_score_ = float(
            np.clip(_weighted_std(resid, weights) * df_inflate, 10.5, 26.0)
        )

        Xs_s = self.scale_scaler.fit_transform(X_scale)
        log_abs_resid = np.log(np.clip(np.abs(resid) * 1.2533 * df_inflate, 7.5, 32.0))
        self.scale_model.fit(Xs_s, log_abs_resid, sample_weight=weights)
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("HierarchicalEBBetaPrior must be fitted before prediction.")
        if self._small_sample_fallback:
            return beta_from_mean_std(self.fallback_prior_mean_, self.base_std_score_, min_conc=2.5, max_conc=25.0)

        prior_mean, xm, xs = self._extract_row_vectors(row, self.fallback_prior_mean_)
        xm_s = self.mean_scaler.transform(xm.reshape(1, -1))
        xs_s = self.scale_scaler.transform(xs.reshape(1, -1))

        mu_logit = float(_logit(prior_mean / 100.0)) + float(self.meta_model.predict(xm_s)[0])
        mu_score = float(100.0 * _sigmoid(mu_logit))
        pred_std = float(np.exp(self.scale_model.predict(xs_s)[0]))
        std_score = float(np.clip(0.50 * self.base_std_score_ + 0.50 * pred_std, 10.0, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=28.0)


class HistGBDTDistributionalPrior:
    """Histogram GBDT distributional prior on logit-RT with OOF residual scale & cohort weighting."""

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        max_depth: int = 3,
        l2_regularization: float = 5.0,
        min_samples_leaf: int = 15,
        max_iter: int = 80,
        learning_rate: float = 0.05,
        cohort_weighting: bool = True,
        recency_halflife_days: float = 1460.0,
        kalshi_boost: float = 2.0,
        n_oof_splits: int = 5,
        scale_alpha: float = 50.0,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.max_depth = int(max_depth)
        self.l2_regularization = float(l2_regularization)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.cohort_weighting = bool(cohort_weighting)
        self.recency_halflife_days = float(recency_halflife_days)
        self.kalshi_boost = float(kalshi_boost)
        self.n_oof_splits = int(n_oof_splits)
        self.scale_alpha = float(scale_alpha)
        self.random_state = int(random_state)

        self.mean_model: Optional[HistGradientBoostingRegressor] = None
        self.scale_scaler = StandardScaler()
        self.scale_model = Ridge(alpha=self.scale_alpha)
        self.active_cols_: list[str] = list(feature_cols)
        self.base_std_score_: float = 19.0
        self.fallback_mean_: float = 68.0
        self.is_fitted_: bool = False
        self._small_sample_fallback: bool = False

    def _make_regressor(self, n_samples: int) -> HistGradientBoostingRegressor:
        eff_leaf = min(self.min_samples_leaf, max(3, n_samples // 4))
        return HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            l2_regularization=self.l2_regularization,
            min_samples_leaf=eff_leaf,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

    def _extract_matrix(self, df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(df), len(cols)), dtype=float)
        for j, c in enumerate(cols):
            if c in df.columns:
                out[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "HistGBDTDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        n = len(valid)
        if n < 8:
            self.fallback_mean_ = float(valid["final_rt_score"].mean()) if n > 0 else 68.0
            self.base_std_score_ = 20.0
            self._small_sample_fallback = True
            self.is_fitted_ = True
            return self

        self._small_sample_fallback = False
        self.fallback_mean_ = float(valid["final_rt_score"].mean())
        self.active_cols_ = [c for c in self.feature_cols if c in valid.columns]
        if not self.active_cols_:
            self.active_cols_ = list(self.feature_cols)

        X = self._extract_matrix(valid, self.active_cols_)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        y_logit = _logit(y_score / 100.0)

        weights = sample_weight
        if weights is None and self.cohort_weighting:
            weights = compute_cohort_weights(
                valid,
                recency_halflife_days=self.recency_halflife_days,
                kalshi_boost=self.kalshi_boost,
            )

        # Fit full mean model
        self.mean_model = self._make_regressor(n)
        self.mean_model.fit(X, y_logit, sample_weight=weights)

        # Out-of-fold residual scale estimation (unbiased dispersion, zero test leakage)
        n_splits = min(self.n_oof_splits, n // 8)
        if n_splits >= 2:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            oof_pred_logit = np.empty(n, dtype=float)
            for tr_idx, va_idx in kf.split(X):
                m_fold = self._make_regressor(len(tr_idx))
                w_tr = weights[tr_idx] if weights is not None else None
                m_fold.fit(X[tr_idx], y_logit[tr_idx], sample_weight=w_tr)
                oof_pred_logit[va_idx] = m_fold.predict(X[va_idx])
            oof_pred_score = 100.0 * _sigmoid(oof_pred_logit)
            resid = y_score - oof_pred_score
            inflate = 1.0
        else:
            pred_score = 100.0 * _sigmoid(self.mean_model.predict(X))
            resid = y_score - pred_score
            inflate = 1.15

        self.base_std_score_ = float(
            np.clip(_weighted_std(resid, weights) * inflate, 10.5, 26.0)
        )

        Xs = self.scale_scaler.fit_transform(X)
        log_abs_resid = np.log(np.clip(np.abs(resid) * 1.2533 * inflate, 8.0, 32.0))
        self.scale_model.fit(Xs, log_abs_resid, sample_weight=weights)
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("HistGBDTDistributionalPrior must be fitted before prediction.")
        if self._small_sample_fallback or self.mean_model is None:
            return beta_from_mean_std(self.fallback_mean_, self.base_std_score_, min_conc=2.5, max_conc=25.0)

        x = np.array([[_row_float(row, c, 0.0) for c in self.active_cols_]], dtype=float)
        mu_score = float(100.0 * _sigmoid(self.mean_model.predict(x)[0]))
        xs = self.scale_scaler.transform(x)
        pred_std = float(np.exp(self.scale_model.predict(xs)[0]))
        std_score = float(np.clip(0.60 * self.base_std_score_ + 0.40 * pred_std, 10.5, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)


class EnsembleDistributionalPrior:
    """Calibrated Beta mixture ensemble combining Ridge, Hierarchical EB, and HistGBDT priors.

    Uses exact Law of Total Variance moment-matching so epistemic disagreement between
    the three model families automatically widens predictive uncertainty.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        weights: Sequence[float] = (0.30, 0.35, 0.35),
        ridge_alpha: float = 25.0,
        scale_alpha: float = 40.0,
        meta_alpha: float = 30.0,
        cohort_weighting: bool = True,
        gbdt_kwargs: Optional[dict] = None,
    ) -> None:
        if len(weights) != 3:
            raise ValueError("weights must have length 3: (ridge, hierarchical_eb, hist_gbdt).")
        w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
        self.weights = tuple((w / np.sum(w)).tolist()) if float(np.sum(w)) > 0 else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        self.feature_cols = list(feature_cols)

        self.ridge_model = RegimeADistributionalPrior(
            feature_cols=self.feature_cols,
            ridge_alpha=ridge_alpha,
            scale_alpha=scale_alpha,
        )
        self.hier_model = HierarchicalEBBetaPrior(
            meta_alpha=meta_alpha,
            scale_alpha=scale_alpha,
            cohort_weighting=cohort_weighting,
        )
        gbdt_params = dict(gbdt_kwargs or {})
        gbdt_params.setdefault("feature_cols", self.feature_cols)
        gbdt_params.setdefault("cohort_weighting", cohort_weighting)
        self.gbdt_model = HistGBDTDistributionalPrior(**gbdt_params)
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "EnsembleDistributionalPrior":
        self.ridge_model.fit(train_df)
        self.hier_model.fit(train_df)
        self.gbdt_model.fit(train_df)
        self.is_fitted_ = True
        return self

    def predict_components(self, row: pd.Series | dict) -> dict[str, BetaScoreDist]:
        if not self.is_fitted_:
            raise RuntimeError("EnsembleDistributionalPrior must be fitted before prediction.")
        return {
            "ridge": self.ridge_model.predict_dist(row),
            "hierarchical_eb": self.hier_model.predict_dist(row),
            "hist_gbdt": self.gbdt_model.predict_dist(row),
        }

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        comps = self.predict_components(row)
        dists = [comps["ridge"], comps["hierarchical_eb"], comps["hist_gbdt"]]
        return combine_beta_mixture(dists, weights=self.weights, min_conc=2.5, max_conc=35.0)


class ExtraTreesDistributionalPrior:
    """Randomized-Trees distributional prior estimating uncertainty directly from tree spread.

    Combines aleatoric out-of-bag/residual variance with per-movie epistemic tree-ensemble
    variance (`Var_t[f_t(x)]`) across 160 randomized trees.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        n_estimators: int = 160,
        max_depth: int = 9,
        min_samples_leaf: int = 8,
        cohort_weighting: bool = True,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.cohort_weighting = bool(cohort_weighting)
        self.random_state = int(random_state)
        self.model = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=0.7,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.base_std_score_: float = 19.0
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "ExtraTreesDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = np.column_stack(
            [
                valid[c].fillna(0.0).to_numpy(dtype=float) if c in valid.columns else np.zeros(len(valid))
                for c in self.feature_cols
            ]
        )
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        y_logit = _logit(y_score / 100.0)
        sw = compute_cohort_weights(valid) if self.cohort_weighting else None
        self.model.fit(X, y_logit, sample_weight=sw)
        pred_s = 100.0 * _sigmoid(self.model.predict(X))
        self.base_std_score_ = float(np.clip(_weighted_std(y_score - pred_s, sw) * 1.15, 11.5, 26.0))
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("ExtraTreesDistributionalPrior must be fitted before prediction.")
        x = np.array([[_row_float(row, c, 0.0) for c in self.feature_cols]], dtype=float)
        tree_logits = np.array([est.predict(x)[0] for est in self.model.estimators_], dtype=float)
        tree_scores = 100.0 * _sigmoid(tree_logits)
        mu_score = float(np.mean(tree_scores))
        epistemic_std = float(np.std(tree_scores))
        std_score = float(np.clip(math.sqrt(0.65 * (self.base_std_score_ ** 2) + 1.2 * (epistemic_std ** 2)), 10.5, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)


class MLPDistributionalPrior:
    """Deep Feedforward Neural Network (64 -> 32 ReLU + L2 decay + early stopping) Beta prior."""

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha: float = 2.0,
        max_iter: int = 220,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            alpha=self.alpha,
            learning_rate_init=0.005,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.base_std_score_: float = 19.0
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "MLPDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = np.column_stack(
            [
                valid[c].fillna(0.0).to_numpy(dtype=float) if c in valid.columns else np.zeros(len(valid))
                for c in self.feature_cols
            ]
        )
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        y_logit = _logit(y_score / 100.0)
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y_logit)
        pred_s = 100.0 * _sigmoid(self.model.predict(Xs))
        self.base_std_score_ = float(np.clip(float(np.std(y_score - pred_s)) * 1.12, 11.5, 26.0))
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("MLPDistributionalPrior must be fitted before prediction.")
        x = np.array([[_row_float(row, c, 0.0) for c in self.feature_cols]], dtype=float)
        xs = self.scaler.transform(x)
        mu_score = float(100.0 * _sigmoid(self.model.predict(xs)[0]))
        return beta_from_mean_std(mu_score, self.base_std_score_, min_conc=2.5, max_conc=25.0)


class QuantileGBDTDistributionalPrior:
    """Non-parametric Quantile-GBDT distributional prior predicting (q10, q50, q90) directly.

    Fits three HistGradientBoostingRegressor quantile heads (alpha=0.10, 0.50, 0.90) on
    RT scores and moment-matches the predicted quantile band into a calibrated BetaScoreDist.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        max_depth: int = 3,
        l2_regularization: float = 6.0,
        min_samples_leaf: int = 20,
        max_iter: int = 80,
        cohort_weighting: bool = True,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.cohort_weighting = bool(cohort_weighting)
        base_kw = dict(
            max_depth=int(max_depth),
            l2_regularization=float(l2_regularization),
            min_samples_leaf=int(min_samples_leaf),
            max_iter=int(max_iter),
            learning_rate=0.05,
            random_state=int(random_state),
        )
        self.q10_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **base_kw)
        self.q50_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **base_kw)
        self.q90_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **base_kw)
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "QuantileGBDTDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = np.column_stack(
            [
                valid[c].fillna(0.0).to_numpy(dtype=float) if c in valid.columns else np.zeros(len(valid))
                for c in self.feature_cols
            ]
        )
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        sw = compute_cohort_weights(valid) if self.cohort_weighting else None
        self.q10_model.fit(X, y_score, sample_weight=sw)
        self.q50_model.fit(X, y_score, sample_weight=sw)
        self.q90_model.fit(X, y_score, sample_weight=sw)
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("QuantileGBDTDistributionalPrior must be fitted before prediction.")
        x = np.array([[_row_float(row, c, 0.0) for c in self.feature_cols]], dtype=float)
        q10 = float(np.clip(self.q10_model.predict(x)[0], 2.0, 96.0))
        q50 = float(np.clip(self.q50_model.predict(x)[0], 4.0, 96.0))
        q90 = float(np.clip(self.q90_model.predict(x)[0], q10 + 8.0, 99.0))
        # Robust mean from Tukey trimean / 3-quantile average (captures RT negative skew)
        mu_score = float(np.clip(0.25 * q10 + 0.50 * q50 + 0.25 * q90, 5.0, 95.0))
        # Normal-equivalent std from 80% central interval (q90 - q10) / 2.563
        std_score = float(np.clip((q90 - q10) / 2.563, 10.5, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)


def fit_market_anchored_logit(
    X: np.ndarray,
    y: np.ndarray,
    lam_intercept: float = 2.0,
    lam_slope: float = 4.0,
    lam_feats: float = 12.0,
    max_iter: int = 25,
    tol: float = 1e-6,
) -> np.ndarray:
    """L2-regularized Newton-Raphson logistic calibration shrinking theta toward [0, 1, 0, ...].

    Column 0 of X must be `logit(p_mkt)`. Regularizing `(beta - 1)^2` instead of `beta^2`
    prevents shrinkage toward a flat 50% coin flip and preserves tail sharpness, while
    shrinking intercept and extra residual features toward 0.0.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float).ravel()

    n, d = X_arr.shape
    X_aug = np.column_stack([np.ones(n, dtype=float), X_arr])
    prior = np.zeros(d + 1, dtype=float)
    prior[1] = 1.0  # prior slope = 1.0 (calibrated market)

    reg = np.full(d + 1, float(lam_feats), dtype=float)
    reg[0] = float(lam_intercept)
    reg[1] = float(lam_slope)
    P = np.diag(reg)

    theta = prior.copy()
    for _ in range(max_iter):
        z = np.clip(X_aug @ theta, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.clip(p * (1.0 - p), 1e-6, 0.25)
        grad = X_aug.T @ (y_arr - p) - P @ (theta - prior)
        H = (X_aug.T * w) @ X_aug + P
        step = np.linalg.solve(H, grad)
        theta += step
        if float(np.max(np.abs(step))) < tol:
            break
    return theta
