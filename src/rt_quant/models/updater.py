"""Regime B Post-Embargo Sequential Bayesian Updater.

Once the first k = 15..40 critic reviews drop, early reviews disproportionately come
from film festivals and studio-selected press junkets, creating a positive selection
bias that decays as general wide-release critics publish.

This module:
1. Estimates the early-review selection bias delta(k, top_critic_share, franchise)
   strictly from historical review trajectories (zero lookahead).
2. Updates the Regime A Beta(alpha_0, beta_0) prior with bias-corrected,
   overdispersion-weighted early review evidence.
3. Combines the already-locked first k reviews with the Beta-Binomial posterior
   predictive distribution of the remaining (N - k) reviews to produce the exact
   final-score predictive distribution F_m(s | D_k).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .prior import BetaScoreDist, beta_from_mean_std


def _logit(p: float) -> float:
    p_c = min(max(float(p), 0.02), 0.98)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(z: float) -> float:
    z_c = min(max(float(z), -20.0), 20.0)
    return 1.0 / (1.0 + math.exp(-z_c))


@dataclass(frozen=True)
class RegimeBUpdateResult:
    """Output of a single Regime B sequential update at review count k."""

    k_reviews: int
    n_fresh: int
    raw_early_score: float
    estimated_bias_logit: float
    bias_corrected_rate: float
    posterior: BetaScoreDist
    naive_anchor: BetaScoreDist


class RegimeBBayesianUpdater:
    """Selection-bias-corrected Beta-Binomial sequential updater for post-embargo reviews."""

    def __init__(
        self,
        decay_k: float = 28.0,
        overdispersion_eta: float = 0.55,
        default_n_total: int = 180,
    ) -> None:
        self.decay_k = float(decay_k)
        self.overdispersion_eta = float(overdispersion_eta)
        self.default_n_total = int(default_n_total)
        # Fitted selection-bias parameters (in log-odds units)
        self.delta_base_: float = 0.30
        self.delta_franchise_: float = 0.08
        self.top_critic_damp_: float = 0.25
        self.is_fitted_: bool = False

    def fit(
        self,
        movies_df: pd.DataFrame,
        reviews_df: pd.DataFrame,
        eval_ks: Sequence[int] = (15, 25, 40),
    ) -> "RegimeBBayesianUpdater":
        """Estimate early-review selection bias strictly on historical movies."""
        score_map = dict(zip(movies_df["movie_id"], movies_df["final_rt_score"]))
        fran_map = dict(zip(movies_df["movie_id"], movies_df["is_franchise"]))

        X_rows: list[list[float]] = []
        y_vals: list[float] = []

        for mid, grp in reviews_df.groupby("movie_id"):
            if mid not in score_map or pd.isna(score_map[mid]):
                continue
            final_p = float(score_map[mid]) / 100.0
            final_logit = _logit(final_p)
            is_fran = float(fran_map.get(mid, 0))
            ordered = grp.sort_values(["review_ts", "review_idx"])
            n_tot = len(ordered)
            fresh_cum = ordered["is_fresh"].to_numpy(dtype=float).cumsum()
            top_cum = ordered["is_top_critic"].to_numpy(dtype=float).cumsum()

            for k in eval_ks:
                if n_tot < k + 20:
                    continue
                early_p = fresh_cum[k - 1] / float(k)
                top_share = top_cum[k - 1] / float(k)
                decay = math.exp(-float(k) / self.decay_k)
                # Basis functions for selection bias in log-odds space
                X_rows.append([decay, decay * is_fran, -decay * top_share])
                y_vals.append(_logit(early_p) - final_logit)

        if len(X_rows) >= 15:
            X = np.asarray(X_rows, dtype=float)
            y = np.asarray(y_vals, dtype=float)
            # Ridge regression with gentle shrinkage toward domain prior
            lam = 5.0
            prior_theta = np.array([0.30, 0.08, 0.20])
            A = X.T @ X + lam * np.eye(3)
            b = X.T @ y + lam * prior_theta
            theta = np.linalg.solve(A, b)
            self.delta_base_ = float(np.clip(theta[0], 0.0, 0.80))
            self.delta_franchise_ = float(np.clip(theta[1], -0.20, 0.40))
            self.top_critic_damp_ = float(np.clip(theta[2], 0.0, 0.60))
        self.is_fitted_ = True
        return self

    def predict_selection_bias_logit(
        self,
        k_reviews: int,
        top_critic_share: float = 0.25,
        is_franchise: int = 0,
    ) -> float:
        decay = math.exp(-float(k_reviews) / self.decay_k)
        bias = (
            self.delta_base_ * decay
            + self.delta_franchise_ * decay * float(is_franchise)
            - self.top_critic_damp_ * decay * float(top_critic_share)
        )
        return float(max(0.0, bias))

    def update(
        self,
        prior: BetaScoreDist,
        n_fresh: int,
        k_reviews: int,
        top_critic_share: float = 0.25,
        is_franchise: int = 0,
        n_total: int | None = None,
    ) -> RegimeBUpdateResult:
        """Sequentially update Regime A Beta prior with the first k critic reviews."""
        k = max(1, int(k_reviews))
        f = int(np.clip(n_fresh, 0, k))
        n_tot = max(k + 1, int(n_total or self.default_n_total))
        raw_p = f / float(k)

        bias_logit = self.predict_selection_bias_logit(k, top_critic_share, is_franchise)
        corr_p = _sigmoid(_logit(raw_p) - bias_logit)

        # Overdispersion-adjusted effective evidence weight w_k
        w_k = self.overdispersion_eta * float(k)
        alpha_rem = prior.alpha + w_k * corr_p
        beta_rem = prior.beta + w_k * (1.0 - corr_p)

        # Finite-population posterior predictive for final score S_final = 100 * (f + F_rem) / n_tot
        m_rem = n_tot - k
        mu_rem = alpha_rem / (alpha_rem + beta_rem)
        conc_rem = alpha_rem + beta_rem

        mean_final = 100.0 * (f + m_rem * mu_rem) / float(n_tot)
        var_f_rem = (
            m_rem
            * mu_rem
            * (1.0 - mu_rem)
            * (conc_rem + m_rem)
            / (conc_rem + 1.0)
        )
        std_final = 100.0 * math.sqrt(max(var_f_rem, 1e-6)) / float(n_tot)
        posterior = beta_from_mean_std(mean_final, max(std_final, 2.5), min_conc=4.0, max_conc=220.0)

        # Retail naive anchor: unadjusted early score with binomial sampling std
        naive_std = 100.0 * math.sqrt(max(raw_p * (1.0 - raw_p), 0.02) / float(k))
        naive_anchor = beta_from_mean_std(100.0 * raw_p, max(naive_std, 3.0), min_conc=4.0, max_conc=220.0)

        return RegimeBUpdateResult(
            k_reviews=k,
            n_fresh=f,
            raw_early_score=100.0 * raw_p,
            estimated_bias_logit=bias_logit,
            bias_corrected_rate=100.0 * corr_p,
            posterior=posterior,
            naive_anchor=naive_anchor,
        )

    def exact_strike_survival(
        self,
        prior: BetaScoreDist,
        n_fresh: int,
        k_reviews: int,
        strike: float,
        top_critic_share: float = 0.25,
        is_franchise: int = 0,
        n_total: int | None = None,
    ) -> float:
        """Exact Beta-Binomial P(final RT score > strike | first k reviews)."""
        k = max(1, int(k_reviews))
        f = int(np.clip(n_fresh, 0, k))
        n_tot = max(k + 1, int(n_total or self.default_n_total))
        raw_p = f / float(k)
        bias_logit = self.predict_selection_bias_logit(k, top_critic_share, is_franchise)
        corr_p = _sigmoid(_logit(raw_p) - bias_logit)
        w_k = self.overdispersion_eta * float(k)
        alpha_rem = prior.alpha + w_k * corr_p
        beta_rem = prior.beta + w_k * (1.0 - corr_p)
        m_rem = n_tot - k
        # Need (f + F_rem) / n_tot > strike / 100  <=>  F_rem > floor(strike/100 * n_tot) - f
        req_total = math.floor(float(strike) / 100.0 * n_tot)
        req_rem = req_total - f
        if req_rem < 0:
            return 1.0
        if req_rem >= m_rem:
            return 0.0
        return float(stats.betabinom.sf(req_rem, m_rem, alpha_rem, beta_rem))
