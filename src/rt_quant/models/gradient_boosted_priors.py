"""Production GBDT distributional priors powered by LightGBM, XGBoost, and CatBoost.

Each model outputs a full calibrated `BetaScoreDist(alpha, beta)` on [0, 100]:
  1. `LightGBMDistributionalPrior`: Quantile-regression LightGBM (`q10`, `q50`, `q90`)
     with L1/L2 regularization, feature subsampling, and cohort-shift weighting.
  2. `XGBoostDistributionalPrior`: Regularized XGBoost on logit-RT with cohort weighting
     and heteroscedastic residual scale.
  3. `CatBoostDistributionalPrior`: Native probabilistic `CatBoostRegressor(loss_function='RMSEWithUncertainty')`
     jointly predicting (mu, sigma^2) while ingesting raw categoricals (`director`, `writer`,
     `studio`, `primary_genre`, `release_window`) via ordered target statistics.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from rt_quant.features.eb_features import FEATURE_COLUMNS
from rt_quant.models.distributional_gbdt import _row_float, _weighted_std, compute_cohort_weights
from rt_quant.models.prior import BetaScoreDist, _logit, _sigmoid, beta_from_mean_std

CAT_COLUMNS = [
    "director",
    "writer",
    "lead_actor",
    "producer",
    "studio",
    "primary_genre",
    "release_window",
]


def _numeric_matrix(df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    return np.column_stack(
        [
            df[c].fillna(0.0).to_numpy(dtype=float) if c in df.columns else np.zeros(len(df))
            for c in feature_cols
        ]
    )


class LightGBMDistributionalPrior:
    """Quantile-regression LightGBM (`q10`, `q50`, `q90`) mapped to BetaScoreDist."""

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        n_estimators: int = 110,
        max_depth: int = 4,
        num_leaves: int = 15,
        learning_rate: float = 0.045,
        reg_alpha: float = 1.0,
        reg_lambda: float = 6.0,
        cohort_weighting: bool = True,
        random_state: int = 42,
    ) -> None:
        import lightgbm as lgb

        self.feature_cols = list(feature_cols)
        self.cohort_weighting = bool(cohort_weighting)
        base_kw = dict(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            num_leaves=int(num_leaves),
            learning_rate=float(learning_rate),
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            min_child_samples=20,
            reg_alpha=float(reg_alpha),
            reg_lambda=float(reg_lambda),
            random_state=int(random_state),
            verbose=-1,
            n_jobs=1,
        )
        self.q10_model = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **base_kw)
        self.q50_model = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **base_kw)
        self.q90_model = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **base_kw)
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "LightGBMDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = _numeric_matrix(valid, self.feature_cols)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        sw = compute_cohort_weights(valid) if self.cohort_weighting else None
        self.q10_model.fit(X, y_score, sample_weight=sw)
        self.q50_model.fit(X, y_score, sample_weight=sw)
        self.q90_model.fit(X, y_score, sample_weight=sw)
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | Mapping) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("LightGBMDistributionalPrior must be fitted before prediction.")
        x = np.array([[_row_float(row, c, 0.0) for c in self.feature_cols]], dtype=float)
        q10 = float(np.clip(self.q10_model.predict(x)[0], 2.0, 96.0))
        q50 = float(np.clip(self.q50_model.predict(x)[0], 4.0, 96.0))
        q90 = float(np.clip(self.q90_model.predict(x)[0], q10 + 8.0, 99.0))
        mu_score = float(np.clip(0.25 * q10 + 0.50 * q50 + 0.25 * q90, 5.0, 95.0))
        std_score = float(np.clip((q90 - q10) / 2.563, 10.5, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)


class XGBoostDistributionalPrior:
    """Regularized XGBoost distributional prior on logit-RT with cohort-shift weighting."""

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        n_estimators: int = 110,
        max_depth: int = 3,
        learning_rate: float = 0.045,
        reg_alpha: float = 1.0,
        reg_lambda: float = 6.0,
        min_child_weight: float = 12.0,
        cohort_weighting: bool = True,
        random_state: int = 42,
    ) -> None:
        import xgboost as xgb

        self.feature_cols = list(feature_cols)
        self.cohort_weighting = bool(cohort_weighting)
        self.model = xgb.XGBRegressor(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=0.80,
            colsample_bytree=0.75,
            reg_alpha=float(reg_alpha),
            reg_lambda=float(reg_lambda),
            min_child_weight=float(min_child_weight),
            objective="reg:squarederror",
            random_state=int(random_state),
            n_jobs=1,
            verbosity=0,
        )
        self.base_std_score_: float = 19.0
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "XGBoostDistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = _numeric_matrix(valid, self.feature_cols)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        y_logit = _logit(y_score / 100.0)
        sw = compute_cohort_weights(valid) if self.cohort_weighting else None
        self.model.fit(X, y_logit, sample_weight=sw)
        pred_s = 100.0 * _sigmoid(self.model.predict(X))
        self.base_std_score_ = float(np.clip(_weighted_std(y_score - pred_s, sw) * 1.15, 11.5, 26.0))
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | Mapping) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("XGBoostDistributionalPrior must be fitted before prediction.")
        x = np.array([[_row_float(row, c, 0.0) for c in self.feature_cols]], dtype=float)
        mu_score = float(100.0 * _sigmoid(self.model.predict(x)[0]))
        return beta_from_mean_std(mu_score, self.base_std_score_, min_conc=2.5, max_conc=25.0)


class CatBoostDistributionalPrior:
    """Native probabilistic CatBoost (`RMSEWithUncertainty`) with ordered categorical encoding.

    Jointly predicts `(mu, sigma^2)` in RT score space while natively encoding high-cardinality
    film categoricals (`director`, `writer`, `studio`, `primary_genre`, `release_window`).
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        cat_cols: Sequence[str] = CAT_COLUMNS,
        iterations: int = 240,
        depth: int = 5,
        learning_rate: float = 0.045,
        l2_leaf_reg: float = 8.0,
        cohort_weighting: bool = True,
        random_state: int = 42,
    ) -> None:
        from catboost import CatBoostRegressor

        self.feature_cols = list(feature_cols)
        self.cat_cols = list(cat_cols)
        self.cohort_weighting = bool(cohort_weighting)
        self.model = CatBoostRegressor(
            loss_function="RMSEWithUncertainty",
            iterations=int(iterations),
            depth=int(depth),
            learning_rate=float(learning_rate),
            l2_leaf_reg=float(l2_leaf_reg),
            max_ctr_complexity=2,
            random_seed=int(random_state),
            verbose=0,
            allow_writing_files=False,
        )
        self.is_fitted_: bool = False

    def _build_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.feature_cols:
            out[c] = df[c].fillna(0.0).astype(float) if c in df.columns else 0.0
        for c in self.cat_cols:
            out[c] = df[c].fillna("Unknown").astype(str) if c in df.columns else "Unknown"
        return out

    def fit(self, train_df: pd.DataFrame) -> "CatBoostDistributionalPrior":
        from catboost import Pool

        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X_df = self._build_frame(valid)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        sw = compute_cohort_weights(valid) if self.cohort_weighting else None
        pool = Pool(X_df, y_score, cat_features=self.cat_cols, weight=sw)
        self.model.fit(pool)
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | Mapping) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("CatBoostDistributionalPrior must be fitted before prediction.")
        rec = {}
        for c in self.feature_cols:
            rec[c] = _row_float(row, c, 0.0)
        for c in self.cat_cols:
            val = row.get(c, "Unknown")
            rec[c] = str(val) if val is not None and str(val) != "nan" else "Unknown"
        x_df = pd.DataFrame([rec])
        pred = self.model.predict(x_df)[0]
        # RMSEWithUncertainty returns [mean, variance]
        mu_score = float(np.clip(pred[0], 4.0, 96.0))
        std_score = float(np.clip(math.sqrt(max(float(pred[1]), 64.0)), 10.5, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)
