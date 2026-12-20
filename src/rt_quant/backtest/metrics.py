"""Out-of-sample probabilistic scoring metrics: CRPS and Movie-Clustered Brier Skill Score."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from .bootstrap import movie_clustered_bootstrap


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def movie_clustered_bss(
    df: pd.DataFrame,
    model_prob_col: str,
    market_prob_col: str = "mid_price",
    outcome_col: str = "outcome_yes",
    event_col: str = "event_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute Brier Skill Score (1 - BS_model / BS_market) with movie-clustered bootstrap."""
    sub = df.dropna(subset=[model_prob_col, market_prob_col, outcome_col]).copy()
    groups: dict[str, list[tuple[float, float, float]]] = {}
    for ev, grp in sub.groupby(event_col):
        groups[str(ev)] = list(
            zip(
                grp[model_prob_col].astype(float),
                grp[market_prob_col].astype(float),
                grp[outcome_col].astype(float),
            )
        )

    def _bss(g: dict[str, list[tuple[float, float, float]]]) -> float:
        bs_m_num = 0.0
        bs_k_num = 0.0
        n = 0
        for rows in g.values():
            for pm, pk, y in rows:
                bs_m_num += (pm - y) ** 2
                bs_k_num += (pk - y) ** 2
                n += 1
        if n == 0 or bs_k_num <= 1e-12:
            return 0.0
        return 1.0 - (bs_m_num / bs_k_num)

    res = movie_clustered_bootstrap(groups, _bss, n_boot=n_boot, seed=seed)
    res["bs_model"] = brier_score(sub[model_prob_col], sub[outcome_col])
    res["bs_market"] = brier_score(sub[market_prob_col], sub[outcome_col])
    res["n_contracts"] = int(len(sub))
    res["n_movies"] = int(len(groups))
    return res


def movie_clustered_crps_skill(
    movie_df: pd.DataFrame,
    model_crps_col: str,
    market_crps_col: str = "crps_market",
    event_col: str = "event_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute CRPS Skill Score (1 - CRPS_model / CRPS_market) via movie bootstrap."""
    sub = movie_df.dropna(subset=[model_crps_col, market_crps_col]).copy()
    groups = {
        str(r[event_col]): [(float(r[model_crps_col]), float(r[market_crps_col]))]
        for _, r in sub.iterrows()
    }

    def _crpss(g: dict[str, list[tuple[float, float]]]) -> float:
        cm = sum(v[0][0] for v in g.values())
        ck = sum(v[0][1] for v in g.values())
        if ck <= 1e-12:
            return 0.0
        return 1.0 - (cm / ck)

    res = movie_clustered_bootstrap(groups, _crpss, n_boot=n_boot, seed=seed)
    res["crps_model"] = float(sub[model_crps_col].mean())
    res["crps_market"] = float(sub[market_crps_col].mean())
    res["crps_gain_pts"] = res["crps_market"] - res["crps_model"]
    res["n_movies"] = int(len(sub))
    return res
