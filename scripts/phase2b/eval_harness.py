"""Phase 2b — Base-Rate v2 Standalone Evaluation Harness.

Strictly read-only against `data/pit_store/`. Reproduces the exact v1 Zero-Market
Base-Rate Benchmark on the 83 Kalshi OOS movies (`r = +0.4366`, `MAE = 18.11`,
`RMSE = 21.62`, `CRPS = 12.15`) and provides clean ablation + PIT leak-check
utilities for Sprints 1, 2, and 3.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import duckdb
import numpy as np
import pandas as pd

from rt_quant.backtest import (
    brier_score,
    logit,
    movie_clustered_bss,
    movie_clustered_crps_skill,
    run_fractional_kelly_backtest,
    sigmoid,
)
from rt_quant.features import FEATURE_COLUMNS, build_pit_features
from rt_quant.models import (
    BetaScoreDist,
    CatBoostDistributionalPrior,
    LightGBMDistributionalPrior,
    RegimeADistributionalPrior,
    beta_from_mean_std,
    calibrated_market_cdf_crps,
    combine_beta_mixture,
    fit_market_anchored_logit,
    market_ladder_crps,
    market_ladder_to_beta,
)
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS


DATA_PIT = ROOT / "data" / "pit_store"
DATA_P2B = ROOT / "data" / "phase2b"
DATA_P2B.mkdir(parents=True, exist_ok=True)


def load_base_warehouse() -> dict[str, pd.DataFrame]:
    """Read-only load of core PIT store tables via DuckDB."""
    con = duckdb.connect()
    movies_df = con.execute(
        f"SELECT * FROM read_parquet('{(DATA_PIT / 'movies.parquet').as_posix()}') ORDER BY release_date ASC"
    ).fetchdf()
    pageviews_df = con.execute(
        f"SELECT * FROM read_parquet('{(DATA_PIT / 'pageviews.parquet').as_posix()}')"
    ).fetchdf()
    snaps_all = con.execute(
        f"SELECT * FROM read_parquet('{(DATA_PIT / 'market_snapshots.parquet').as_posix()}') WHERE venue = 'kalshi'"
    ).fetchdf()
    oos_v1 = con.execute(
        f"SELECT * FROM read_parquet('{(DATA_PIT / 'oos_movies.parquet').as_posix()}')"
    ).fetchdf()
    con.close()
    return {
        "movies": movies_df,
        "pageviews": pageviews_df,
        "snaps": snaps_all,
        "oos_v1": oos_v1,
    }


def save_parquet_duckdb(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame to Parquet via DuckDB (no pyarrow required)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("tmp_df", df)
    con.execute(f"COPY tmp_df TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()


def read_parquet_duckdb(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").fetchdf()
    con.close()
    return df


def compute_eb_column_pit(
    df: pd.DataFrame,
    col: str,
    m_strength: float = 3.0,
    prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Strictly chronological expanding-window EB score for a person/entity column.

    Same-day movies do NOT observe each other's scores.
    Returns DataFrame with `{prefix}_eb_score`, `{prefix}_has_history`, `{prefix}_eb_precision`.
    """
    pfx = prefix or col
    work = df[["movie_id", "release_date", col, "final_rt_score"]].copy()
    work["release_date"] = work["release_date"].astype(str).str.slice(0, 10)
    work = work.sort_values(["release_date", "movie_id"]).reset_index(drop=True)

    global_sum = 0.0
    global_cnt = 0
    stats: dict[str, list[float]] = {}  # key -> [sum_y, count]

    rows = []
    for _, grp in work.groupby("release_date", sort=True):
        g_mean = (global_sum / global_cnt) if global_cnt > 0 else 65.0
        for _, r in grp.iterrows():
            raw = r[col]
            key = "Unknown" if (raw is None or pd.isna(raw) or str(raw).strip() in ("", "Unknown", "nan", "None")) else str(raw).strip()
            s, c = stats.get(key, [0.0, 0])
            if key == "Unknown":
                eb = g_mean
                has_h = 0.0
                prec = 0.0
            else:
                eb = (s + m_strength * g_mean) / (c + m_strength)
                has_h = 1.0 if c > 0 else 0.0
                prec = float(c / (c + m_strength))
            rows.append((r["movie_id"], eb, has_h, prec))

        # Update strictly AFTER date batch
        for _, r in grp.iterrows():
            y = r["final_rt_score"]
            if y is None or pd.isna(y):
                continue
            yf = float(y)
            global_sum += yf
            global_cnt += 1
            raw = r[col]
            key = "Unknown" if (raw is None or pd.isna(raw) or str(raw).strip() in ("", "Unknown", "nan", "None")) else str(raw).strip()
            if key != "Unknown":
                if key not in stats:
                    stats[key] = [0.0, 0]
                stats[key][0] += yf
                stats[key][1] += 1

    return pd.DataFrame(
        rows,
        columns=["movie_id", f"{pfx}_eb_score", f"{pfx}_has_history", f"{pfx}_eb_precision"],
    )


def summarize_predictions(df: pd.DataFrame, mean_col: str, crps_col: str) -> dict[str, float]:
    actual = df["actual_score"].to_numpy(dtype=float)
    pred = df[mean_col].to_numpy(dtype=float)
    std = df[mean_col.replace("_mean", "_std")].to_numpy(dtype=float) if mean_col.replace("_mean", "_std") in df.columns else None
    out = {
        "n": int(len(df)),
        "corr": float(np.corrcoef(pred, actual)[0, 1]) if len(df) > 2 else 0.0,
        "mae": float(np.mean(np.abs(pred - actual))),
        "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
        "crps": float(df[crps_col].mean()),
        "bias": float(np.mean(pred - actual)),
    }
    if std is not None:
        out["mean_std"] = float(np.mean(std))
    return out


def eval_base_rate_v1_compatible(
    feat_df: pd.DataFrame,
    snaps_all: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
    cat_cols: Optional[list[str]] = None,
    cat_kwargs: Optional[dict[str, Any]] = None,
    ridge_kwargs: Optional[dict[str, Any]] = None,
    weight_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
    min_train_year: str = "2016-01-01",
    ridge_min_year: Optional[str] = None,
    cat_weight: float = 0.60,
    refit_every: int = 6,
    use_lgb: bool = False,
    lgb_kwargs: Optional[dict[str, Any]] = None,
    ens_weights: Optional[tuple[float, ...]] = None,
    dispersion_temp: float = 1.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run strictly chronological expanding-window OOS evaluation on the 83 Kalshi movies.

    Zero market prices are ever fed into the base-rate models.
    """
    fcols = list(feature_cols or FEATURE_COLUMNS)
    ccols = list(cat_cols or CAT_COLUMNS)
    c_kw = dict(iterations=220, depth=5, cohort_weighting=True)
    if cat_kwargs:
        c_kw.update(cat_kwargs)
    r_kw = dict(ridge_alpha=30.0, scale_alpha=50.0)
    if ridge_kwargs:
        r_kw.update(ridge_kwargs)
    l_kw = dict(n_estimators=110, max_depth=4, num_leaves=15, cohort_weighting=True)
    if lgb_kwargs:
        l_kw.update(lgb_kwargs)

    snaps_t7 = snaps_all[snaps_all["horizon_days"] == 7].copy()
    kalshi_mids = set(snaps_t7["movie_id"].unique())

    kalshi_eval = (
        feat_df[feat_df["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )

    records = []
    cached = None

    for idx, row in kalshi_eval.iterrows():
        rel_date = str(row["release_date"])
        actual = float(row["final_rt_score"])

        train_all = feat_df[feat_df["release_date"] < rel_date].dropna(subset=["final_rt_score"])
        train_modern = train_all[train_all["release_date"] >= min_train_year]
        if len(train_modern) < 100:
            train_modern = train_all
        train_ridge = train_all if ridge_min_year is None else train_all[train_all["release_date"] >= ridge_min_year]
        if len(train_ridge) < 100:
            train_ridge = train_all

        if idx % refit_every == 0 or cached is None:
            # Fit Ridge
            m_ridge = _fit_ridge_custom(train_ridge, fcols, r_kw, weight_fn=weight_fn if ridge_min_year else None)
            # Fit CatBoost
            m_cat = _fit_cat_custom(train_modern, fcols, ccols, c_kw, weight_fn=weight_fn)
            m_lgb = _fit_lgb_custom(train_modern, fcols, l_kw, weight_fn=weight_fn) if use_lgb else None
            cached = (m_ridge, m_cat, m_lgb)
        else:
            m_ridge, m_cat, m_lgb = cached

        d_ridge = m_ridge.predict_dist(row)
        d_cat = m_cat.predict_dist(row)
        d_lgb = m_lgb.predict_dist(row) if m_lgb is not None else None

        if dispersion_temp != 1.0:
            d_ridge = beta_from_mean_std(d_ridge.mean_score, d_ridge.std_score * dispersion_temp)
            d_cat = beta_from_mean_std(d_cat.mean_score, d_cat.std_score * dispersion_temp)
            if d_lgb is not None:
                d_lgb = beta_from_mean_std(d_lgb.mean_score, d_lgb.std_score * dispersion_temp)

        if d_lgb is not None:
            w = ens_weights or (0.50, 0.30, 0.20)
            d_ens = combine_beta_mixture([d_cat, d_ridge, d_lgb], weights=w)
        else:
            w = ens_weights or (cat_weight, 1.0 - cat_weight)
            d_ens = combine_beta_mixture([d_cat, d_ridge], weights=w)

        rec = {
            "movie_id": row["movie_id"],
            "title": row["title"],
            "release_date": rel_date,
            "actual_score": actual,
            "cat_mean": d_cat.mean_score,
            "cat_std": d_cat.std_score,
            "cat_crps": d_cat.crps(actual),
            "ridge_mean": d_ridge.mean_score,
            "ridge_std": d_ridge.std_score,
            "ridge_crps": d_ridge.crps(actual),
            "ens_mean": d_ens.mean_score,
            "ens_std": d_ens.std_score,
            "ens_crps": d_ens.crps(actual),
        }
        if d_lgb is not None:
            rec["lgb_mean"] = d_lgb.mean_score
            rec["lgb_std"] = d_lgb.std_score
            rec["lgb_crps"] = d_lgb.crps(actual)
        records.append(rec)

    res_df = pd.DataFrame(records)
    summary = {
        "ensemble": summarize_predictions(res_df, "ens_mean", "ens_crps"),
        "catboost": summarize_predictions(res_df, "cat_mean", "cat_crps"),
        "ridge": summarize_predictions(res_df, "ridge_mean", "ridge_crps"),
    }
    if use_lgb:
        summary["lightgbm"] = summarize_predictions(res_df, "lgb_mean", "lgb_crps")
    return summary, res_df


def _fit_ridge_custom(
    train_df: pd.DataFrame,
    fcols: list[str],
    r_kw: dict[str, Any],
    weight_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
) -> RegimeADistributionalPrior:
    """Fit RegimeADistributionalPrior with custom feature_cols and optional sample weights."""
    m = RegimeADistributionalPrior(feature_cols=fcols, **r_kw)
    if weight_fn is None:
        return m.fit(train_df)

    df = train_df.dropna(subset=["final_rt_score"]).copy()
    w = weight_fn(df)
    X_raw = np.nan_to_num(df[fcols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y = df["final_rt_score"].to_numpy(dtype=float)
    p = np.clip(y / 100.0, 0.03, 0.97)
    z = np.log(p / (1.0 - p))

    X_s = np.clip(m.scaler.fit_transform(X_raw), -4.0, 4.0)
    m.mean_model.fit(X_s, z, sample_weight=w)

    z_hat = m.mean_model.predict(X_s)
    y_hat = 100.0 / (1.0 + np.exp(-np.clip(z_hat, -6.0, 6.0)))
    abs_resid = np.abs(y - y_hat)
    df_inflate = float(math.sqrt(len(y) / max(1.0, len(y) - len(fcols) - 1.0)))
    m.base_std_score_ = float(np.clip(np.std(y - y_hat) * df_inflate, 11.0, 26.0))
    sigma_target = np.clip(abs_resid * 1.2533 * df_inflate, 6.0, 32.0)

    m.scale_model.fit(X_s, np.log(sigma_target), sample_weight=w)
    m.is_fitted_ = True
    return m


def _fit_cat_custom(
    train_df: pd.DataFrame,
    fcols: list[str],
    ccols: list[str],
    c_kw: dict[str, Any],
    weight_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
) -> CatBoostDistributionalPrior:
    """Fit CatBoostDistributionalPrior with custom features and optional custom weights."""
    m = CatBoostDistributionalPrior(feature_cols=fcols, cat_cols=ccols, **c_kw)
    if weight_fn is None:
        return m.fit(train_df)
    from catboost import Pool

    df = train_df.dropna(subset=["final_rt_score"]).copy()
    X_df = m._build_frame(df)
    y = df["final_rt_score"].to_numpy(dtype=float)
    w = weight_fn(df)
    pool = Pool(X_df, y, cat_features=m.cat_cols, weight=w)
    m.model.fit(pool)
    m.is_fitted_ = True
    return m


def _fit_lgb_custom(
    train_df: pd.DataFrame,
    fcols: list[str],
    l_kw: dict[str, Any],
    weight_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
) -> LightGBMDistributionalPrior:
    m = LightGBMDistributionalPrior(feature_cols=fcols, **l_kw)
    if weight_fn is None:
        return m.fit(train_df)

    df = train_df.dropna(subset=["final_rt_score"]).copy()
    X = np.nan_to_num(df[fcols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y = df["final_rt_score"].to_numpy(dtype=float)
    w = weight_fn(df)
    m.q10_model.fit(X, y, sample_weight=w)
    m.q50_model.fit(X, y, sample_weight=w)
    m.q90_model.fit(X, y, sample_weight=w)
    m.is_fitted_ = True
    return m


if __name__ == "__main__":
    wh = load_base_warehouse()
    feat_df = build_pit_features(wh["movies"], wh["pageviews"])
    summary, res_df = eval_base_rate_v1_compatible(feat_df, wh["snaps"])
    print("=== v1 Zero-Market Base-Rate Benchmark Reproduction (83 Kalshi OOS) ===")
    for k, v in summary.items():
        print(f"  {k:10s}: r={v['corr']:+.4f} | MAE={v['mae']:.2f} | RMSE={v['rmse']:.2f} | CRPS={v['crps']:.2f} | Bias={v['bias']:+.2f}")
