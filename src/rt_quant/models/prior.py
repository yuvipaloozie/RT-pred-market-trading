"""Regime A Distributional Prior: full predictive Beta(alpha, beta) CDF on [0, 100].

Models each movie's pre-embargo Rotten Tomatoes Tomatometer score S_m in [0, 100] as
a Beta distribution whose mean and concentration are estimated strictly via
expanding-window chronological regression on PIT Empirical-Bayes & hype features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rt_quant.features.eb_features import FEATURE_COLUMNS


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    p_c = np.clip(p, 0.03, 0.97)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_c = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z_c))


@dataclass(frozen=True)
class BetaScoreDist:
    """Predictive Beta(alpha, beta) distribution scaled to RT scores [0, 100]."""

    alpha: float
    beta: float

    @property
    def concentration(self) -> float:
        return self.alpha + self.beta

    @property
    def mean_score(self) -> float:
        return 100.0 * self.alpha / (self.alpha + self.beta)

    @property
    def std_score(self) -> float:
        a, b = self.alpha, self.beta
        var = (a * b) / ((a + b) ** 2 * (a + b + 1.0))
        return 100.0 * math.sqrt(max(var, 1e-12))

    def cdf(self, score: float | np.ndarray) -> float | np.ndarray:
        x = np.clip(np.asarray(score, dtype=float) / 100.0, 0.0, 1.0)
        val = stats.beta.cdf(x, self.alpha, self.beta)
        return float(val) if np.ndim(score) == 0 else val

    def survival(self, strike: float) -> float:
        """Return P(S > strike) for a Kalshi/Polymarket threshold contract."""
        return float(1.0 - self.cdf(strike))

    def quantile(self, q: float) -> float:
        return float(100.0 * stats.beta.ppf(np.clip(q, 1e-6, 1.0 - 1e-6), self.alpha, self.beta))

    def pdf(self, score: float | np.ndarray) -> float | np.ndarray:
        """Return probability density f(s) on [0, 100] (integrates to 1 over 0..100)."""
        x = np.clip(np.asarray(score, dtype=float) / 100.0, 1e-4, 1.0 - 1e-4)
        val = stats.beta.pdf(x, self.alpha, self.beta) / 100.0
        return float(val) if np.ndim(score) == 0 else val

    def crps(self, actual_score: float, n_grid: int = 201) -> float:
        """Continuous Ranked Probability Score (in RT score points; lower is better)."""
        grid = np.linspace(0.0, 100.0, n_grid)
        cdf_vals = self.cdf(grid)
        heaviside = (grid >= float(actual_score)).astype(float)
        integrand = (cdf_vals - heaviside) ** 2
        return float(np.trapezoid(integrand, grid))


@dataclass(frozen=True)
class LogitNormalScoreDist:
    """Strictly unimodal bell-curve Logit-Normal distribution on (0, 100).

    Models Z = logit(S / 100) ~ Normal(mu_z, sigma_z^2), guaranteeing zero boundary
    spikes at 0% or 100% while naturally capturing RT negative skewness near 100%.
    """

    mu_z: float
    sigma_z: float

    @property
    def mean_score(self) -> float:
        grid = np.linspace(0.5, 99.5, 199)
        return float(np.trapezoid(1.0 - self.cdf(grid), grid))

    def pdf(self, score: float | np.ndarray) -> float | np.ndarray:
        s = np.clip(np.asarray(score, dtype=float), 0.2, 99.8)
        x = s / 100.0
        z = np.log(x / (1.0 - x))
        jac = 1.0 / (100.0 * x * (1.0 - x))
        val = stats.norm.pdf(z, loc=self.mu_z, scale=max(self.sigma_z, 1e-3)) * jac
        return float(val) if np.ndim(score) == 0 else val

    def cdf(self, score: float | np.ndarray) -> float | np.ndarray:
        s = np.asarray(score, dtype=float)
        x = np.clip(s / 100.0, 1e-5, 1.0 - 1e-5)
        z = np.log(x / (1.0 - x))
        val = stats.norm.cdf(z, loc=self.mu_z, scale=max(self.sigma_z, 1e-3))
        if np.ndim(score) == 0:
            if float(score) <= 0.0:
                return 0.0
            if float(score) >= 100.0:
                return 1.0
            return float(val)
        val = np.where(s <= 0.0, 0.0, np.where(s >= 100.0, 1.0, val))
        return val

    def survival(self, strike: float) -> float:
        return float(1.0 - self.cdf(strike))

    def crps(self, actual_score: float, n_grid: int = 201) -> float:
        grid = np.linspace(0.0, 100.0, n_grid)
        cdf_vals = self.cdf(grid)
        heaviside = (grid >= float(actual_score)).astype(float)
        return float(np.trapezoid((cdf_vals - heaviside) ** 2, grid))


def logit_normal_from_mean_std(mean_score: float, std_score: float) -> LogitNormalScoreDist:
    """Convert (mean_score, std_score) on [0, 100] to a matched LogitNormalScoreDist."""
    mu = float(np.clip(mean_score / 100.0, 0.04, 0.96))
    mu_z = float(math.log(mu / (1.0 - mu)))
    # Delta-method Jacobian d(logit)/dp = 1 / (p(1-p))
    jac = 1.0 / max(mu * (1.0 - mu), 0.06)
    sigma_z = float(np.clip((std_score / 100.0) * jac, 0.20, 2.20))
    return LogitNormalScoreDist(mu_z=mu_z, sigma_z=sigma_z)


def beta_from_mean_std(
    mean_score: float,
    std_score: float,
    min_conc: float = 2.5,
    max_conc: float = 80.0,
    enforce_unimodal: bool = True,
    min_shape: float = 1.25,
) -> BetaScoreDist:
    """Convert (mean_score, std_score) on [0, 100] into a valid BetaScoreDist.

    When `enforce_unimodal=True` (default), ensures both alpha >= min_shape and
    beta >= min_shape (> 1.0), eliminating J-shaped boundary spikes at 0% and 100%
    while preserving the exact target mean `mu = alpha / (alpha + beta)`.
    """
    mu = float(np.clip(mean_score / 100.0, 0.04, 0.96))
    var = float(max((std_score / 100.0) ** 2, 1e-4))
    max_var = mu * (1.0 - mu) * 0.92
    var = min(var, max_var)
    conc = float(np.clip(mu * (1.0 - mu) / var - 1.0, min_conc, max_conc))
    if enforce_unimodal:
        min_conc_unimodal = float(min_shape) / min(mu, 1.0 - mu)
        conc = max(conc, min_conc_unimodal)
    return BetaScoreDist(alpha=max(0.5, mu * conc), beta=max(0.5, (1.0 - mu) * conc))


def market_ladder_to_beta(
    ladder: Sequence[Tuple[float, float]],
    default_std: float = 12.0,
    variance_temp: float = 1.0,
) -> BetaScoreDist:
    """Fit a unimodal BetaScoreDist matching the implied mean & variance of a strike ladder.

    `variance_temp > 1.0` applies out-of-sample dispersion temperature scaling to correct
    under-dispersed (U-shaped PIT) posteriors.
    """
    if not ladder:
        return beta_from_mean_std(60.0, 20.0)
    ordered = sorted(ladder, key=lambda x: x[0])
    pts = [(0.0, 1.0)] + [(float(k), float(np.clip(p, 0.0, 1.0))) for k, p in ordered] + [(100.0, 0.0)]
    # Enforce monotone non-increasing survival for clean integration
    surv = [pts[0][1]]
    for _, p in pts[1:]:
        surv.append(min(surv[-1], p))
    ks = np.array([pt[0] for pt in pts], dtype=float)
    gs = np.array(surv, dtype=float)

    # E[S] = integral_0^100 G(s) ds, E[S^2] = integral_0^100 2 s G(s) ds
    mean_s = float(np.trapezoid(gs, ks))
    second_moment = float(np.trapezoid(2.0 * ks * gs, ks))
    var_s = max(second_moment - mean_s ** 2, 25.0)
    std_s = float(np.clip(math.sqrt(var_s) * float(variance_temp), 5.0, 28.0)) if len(ordered) >= 2 else default_std * float(variance_temp)
    return beta_from_mean_std(mean_s, std_s)


def market_ladder_crps(
    ladder: Sequence[Tuple[float, float]],
    actual_score: float,
    n_grid: int = 201,
) -> float:
    """Compute CRPS directly from the piecewise-linear market-implied CDF."""
    ordered = sorted(ladder, key=lambda x: x[0])
    ks = np.array([0.0] + [float(k) for k, _ in ordered] + [100.0])
    surv_raw = [1.0] + [float(np.clip(p, 0.0, 1.0)) for _, p in ordered] + [0.0]
    surv = [surv_raw[0]]
    for p in surv_raw[1:]:
        surv.append(min(surv[-1], p))
    cdf_knots = 1.0 - np.array(surv)
    grid = np.linspace(0.0, 100.0, n_grid)
    cdf_vals = np.interp(grid, ks, cdf_knots)
    heaviside = (grid >= float(actual_score)).astype(float)
    return float(np.trapezoid((cdf_vals - heaviside) ** 2, grid))


class RegimeADistributionalPrior:
    """Heteroscedastic Beta distributional prior trained on PIT film features."""

    def __init__(
        self,
        feature_cols: Sequence[str] = FEATURE_COLUMNS,
        ridge_alpha: float = 25.0,
        scale_alpha: float = 40.0,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.ridge_alpha = float(ridge_alpha)
        self.scale_alpha = float(scale_alpha)
        self.scaler = StandardScaler()
        self.mean_model = Ridge(alpha=self.ridge_alpha)
        self.scale_model = Ridge(alpha=self.scale_alpha)
        self.base_std_score_: float = 19.0
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "RegimeADistributionalPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = valid[self.feature_cols].fillna(0.0).to_numpy(dtype=float)
        y_score = valid["final_rt_score"].to_numpy(dtype=float)
        y_logit = _logit(y_score / 100.0)

        Xs = np.clip(self.scaler.fit_transform(X), -4.0, 4.0)
        self.mean_model.fit(Xs, y_logit)

        # Estimate out-of-sample-like residual scale (inflated slightly by df correction)
        pred_score = 100.0 * _sigmoid(self.mean_model.predict(Xs))
        abs_resid = np.abs(y_score - pred_score)
        df_inflate = math.sqrt(len(valid) / max(1.0, len(valid) - X.shape[1] - 1.0))
        self.base_std_score_ = float(
            np.clip(np.std(y_score - pred_score) * df_inflate, 11.0, 26.0)
        )
        # Predict heteroscedastic dispersion from absolute residuals (scaled by sqrt(pi/2))
        self.scale_model.fit(Xs, np.log(np.clip(abs_resid * 1.2533 * df_inflate, 8.0, 32.0)))
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | dict) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("RegimeADistributionalPrior must be fitted before prediction.")
        x = np.array([[float(row.get(c, 0.0) or 0.0) for c in self.feature_cols]], dtype=float)
        xs = np.clip(self.scaler.transform(x), -4.0, 4.0)
        mu_score = float(100.0 * _sigmoid(self.mean_model.predict(xs)[0]))
        pred_std = float(np.exp(self.scale_model.predict(xs)[0]))
        # Shrink heteroscedastic std toward global residual std for stability
        std_score = float(np.clip(0.55 * self.base_std_score_ + 0.45 * pred_std, 11.0, 27.0))
        return beta_from_mean_std(mu_score, std_score, min_conc=2.5, max_conc=25.0)


def blend_fundamental_and_market(
    fund_dist: BetaScoreDist,
    mkt_dist: BetaScoreDist,
    market_bias_correction: float = 0.0,
    fund_weight: float = 0.08,
    hype_divergence: float = 0.0,
    hype_slope: float = 0.0,
) -> BetaScoreDist:
    """Pool Regime A fundamental Beta prior with debiased market-implied Beta distribution.

    All calibration parameters (`market_bias_correction`, `fund_weight`, `hype_slope`)
    must be estimated strictly on prior historical movies in expanding-window OOS validation.
    """
    w_f = float(np.clip(fund_weight, 0.0, 1.0))
    # Debiased market mean: shift by expanding-window OOS bias + hype-divergence adjustment
    debiased_mkt_mean = float(
        np.clip(
            mkt_dist.mean_score + market_bias_correction - hype_slope * hype_divergence,
            4.0,
            96.0,
        )
    )
    blended_mean = w_f * fund_dist.mean_score + (1.0 - w_f) * debiased_mkt_mean
    # Keep distribution calibrated to market uncertainty + small disagreement variance
    within_var = w_f * (fund_dist.std_score ** 2) + (1.0 - w_f) * (mkt_dist.std_score ** 2)
    between_var = w_f * (1.0 - w_f) * ((fund_dist.mean_score - debiased_mkt_mean) ** 2)
    blended_std = float(np.clip(math.sqrt(within_var + between_var), 6.0, 24.0))
    return beta_from_mean_std(blended_mean, blended_std, min_conc=3.0, max_conc=60.0)


def calibrated_market_cdf_crps(
    ladder: Sequence[Tuple[float, float]],
    actual_score: float,
    alpha: float,
    beta: float,
    extra_logit_shift: float = 0.0,
    n_grid: int = 201,
) -> float:
    """Compute CRPS of the logit-calibrated + fundamental-shifted market survival curve."""
    ordered = sorted(ladder, key=lambda x: x[0])
    ks = np.array([0.0] + [float(k) for k, _ in ordered] + [100.0])
    cal_surv = [1.0]
    for _, p in ordered:
        z = float(_logit(np.clip(p, 0.01, 0.99)))
        p_cal = float(_sigmoid(alpha + beta * z + extra_logit_shift))
        cal_surv.append(min(cal_surv[-1], p_cal))
    cal_surv.append(0.0)
    cdf_knots = 1.0 - np.array(cal_surv)
    grid = np.linspace(0.0, 100.0, n_grid)
    cdf_vals = np.interp(grid, ks, cdf_knots)
    heaviside = (grid >= float(actual_score)).astype(float)
    return float(np.trapezoid((cdf_vals - heaviside) ** 2, grid))
