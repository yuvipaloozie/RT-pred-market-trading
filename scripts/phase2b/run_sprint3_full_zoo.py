"""Phase 2b — Sprint 3: Cinephile vs. Mainstream Spread, Full 12-Model Tabular Zoo,
Training/Learning Curves, Classification Metrics, OOF Beta Dispersion Calibration,
and Final Head-to-Head Regime A (S3-Pure) Downstream Impact Check vs. v1.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "phase2b"))

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy import stats
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from eval_harness import (
    DATA_P2B,
    DATA_PIT,
    load_base_warehouse,
    read_parquet_duckdb,
    save_parquet_duckdb,
)
from rt_quant.backtest import (
    brier_score,
    logit,
    movie_clustered_bss,
    movie_clustered_crps_skill,
    run_fractional_kelly_backtest,
    sigmoid,
)
from rt_quant.features import FEATURE_COLUMNS
from rt_quant.models import (
    BetaScoreDist,
    CatBoostDistributionalPrior,
    ExtraTreesDistributionalPrior,
    HierarchicalEBBetaPrior,
    HistGBDTDistributionalPrior,
    LightGBMDistributionalPrior,
    MLPDistributionalPrior,
    QuantileGBDTDistributionalPrior,
    RegimeADistributionalPrior,
    XGBoostDistributionalPrior,
    beta_from_mean_std,
    calibrated_market_cdf_crps,
    combine_beta_mixture,
    fit_market_anchored_logit,
    market_ladder_crps,
    market_ladder_to_beta,
)
from rt_quant.models.distributional_gbdt import compute_cohort_weights
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS
from run_sprint1_ablation import CRAFT_NUM_COLS, WIKI_T14_NUM_COLS
from run_sprint2_ablation import REDDIT_STRUCT_COLS, SVD_COLS, YT_STRUCT_COLS

S2_WIN_COLS = list(FEATURE_COLUMNS) + CRAFT_NUM_COLS + WIKI_T14_NUM_COLS + REDDIT_STRUCT_COLS + YT_STRUCT_COLS + SVD_COLS

CINEPHILE_COLS = [
    "is_prestige_distributor",
    "trailer_lead_days_pit",
    "trailer_duration_sec_pit",
    "cinephile_index_pit",
    "mainstream_hype_index_pit",
    "cinephile_mainstream_spread_pit",
    "reddit_vs_wiki_attention_pit",
]

PRESTIGE_STUDIOS = (
    "a24",
    "neon",
    "searchlight",
    "focus features",
    "sony pictures classics",
    "mubi",
    "ifc",
    "bleecker street",
    "janus",
    "sideshow",
    "annapurna",
    "amazon mgm",
    "apple",
)


def _expanding_zscore(series: pd.Series, dates: pd.Series) -> np.ndarray:
    """Strictly chronological expanding-window z-score (same-day isolated)."""
    vals = series.fillna(0.0).to_numpy(dtype=float)
    out = np.zeros(len(vals), dtype=float)
    s1, s2, n = 0.0, 0.0, 0
    df_tmp = pd.DataFrame({"d": dates.astype(str).to_numpy(), "i": np.arange(len(vals))})
    for _, grp in df_tmp.groupby("d", sort=True):
        idxs = grp["i"].to_numpy()
        if n >= 20:
            mu = s1 / n
            sd = math.sqrt(max(s2 / n - mu * mu, 1e-6))
            out[idxs] = np.clip((vals[idxs] - mu) / sd, -4.0, 4.0)
        for i in idxs:
            v = vals[i]
            s1 += v
            s2 += v * v
            n += 1
    return out


def build_sprint3_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    df = read_parquet_duckdb(DATA_P2B / "sprint2_features.parquet")
    yt_meta = read_parquet_duckdb(DATA_PIT / "youtube_trailers.parquet")

    # Strictly PIT YouTube trailer launch metadata ONLY (publish_date <= release_date - 7d; NO ex-post views/likes/RYD!)
    yt_meta = yt_meta.copy()
    yt_cut = (pd.to_datetime(yt_meta["release_date"]) - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    yt_pit = yt_meta[
        yt_meta["publish_date"].notna()
        & (yt_meta["publish_date"].astype(str).str.slice(0, 10) <= yt_cut)
    ][["movie_id", "trailer_lead_days", "duration_sec"]].drop_duplicates("movie_id")

    df = df.merge(yt_pit, on="movie_id", how="left")
    df = df.sort_values(["release_date", "movie_id"]).reset_index(drop=True)

    # Neutral expanding-window imputation for trailer lead days & duration
    for raw_c, pit_c, fb in [
        ("trailer_lead_days", "trailer_lead_days_pit", 90.0),
        ("duration_sec", "trailer_duration_sec_pit", 145.0),
    ]:
        vals = df[raw_c].to_numpy(dtype=float)
        out = np.empty(len(df), dtype=float)
        rs, rc = 0.0, 0
        for _, grp in df.groupby("release_date", sort=True):
            idxs = grp.index.to_numpy()
            m_so_far = (rs / rc) if rc >= 5 else fb
            for i in idxs:
                out[i] = vals[i] if np.isfinite(vals[i]) else m_so_far
            for i in idxs:
                if np.isfinite(vals[i]):
                    rs += vals[i]
                    rc += 1
        df[pit_c] = out

    # Prestige distributor flag (strictly pre-release)
    studio_l = df["studio"].fillna("").astype(str).str.lower()
    prod_l = df["prod_co_final"].fillna("").astype(str).str.lower()
    df["is_prestige_distributor"] = [
        1.0 if any(p in s or p in pr for p in PRESTIGE_STUDIOS) else 0.0
        for s, pr in zip(studio_l, prod_l)
    ]

    # Strictly expanding-window z-scores for Cinephile vs. Mainstream Spread
    d = df["release_date"]
    z_fest = _expanding_zscore(df["is_festival_premiere"], d)
    z_prest_dist = _expanding_zscore(df["is_prestige_distributor"], d)
    z_t14_ped = _expanding_zscore(df["t14_has_prestige_pedigree"], d)
    z_t14_src = _expanding_zscore(df["t14_source_prestige_score"], d)
    z_dir = _expanding_zscore(df["director_eb_score"], d)
    z_craft = _expanding_zscore(df["craft_team_eb_score"], d)
    z_rd_up = _expanding_zscore(df["reddit_upvote_ratio_pit"], d)

    df["cinephile_index_pit"] = (z_fest + z_prest_dist + z_t14_ped + z_t14_src + z_dir + z_craft + z_rd_up) / 7.0

    z_wk_v = _expanding_zscore(df["log_wiki_views_7d"], d)
    z_wk_m = _expanding_zscore(df["wiki_momentum"], d)
    z_bud = _expanding_zscore(df["log_budget"], d)
    z_fran = _expanding_zscore(df["is_franchise"], d)
    z_seq = _expanding_zscore(df["is_sequel"], d)
    z_ip = _expanding_zscore(df["t14_is_comic_game_ip"], d)

    df["mainstream_hype_index_pit"] = (z_wk_v + z_wk_m + z_bud + z_fran + z_seq + z_ip) / 6.0
    df["cinephile_mainstream_spread_pit"] = df["cinephile_index_pit"] - df["mainstream_hype_index_pit"]

    z_rd_sc = _expanding_zscore(df["reddit_log_score_pit"], d)
    df["reddit_vs_wiki_attention_pit"] = z_rd_sc - z_wk_v

    # Univariate check on OOS
    wh = load_base_warehouse()
    oos_ids = set(wh["oos_v1"]["movie_id"])
    oos_sub = df[df["movie_id"].isin(oos_ids)].dropna(subset=["final_rt_score"])
    univ = {}
    for c in CINEPHILE_COLS:
        r_all, p_all = stats.pearsonr(df[c].fillna(0.0), df["final_rt_score"].fillna(60.0))
        r_oos, p_oos = stats.pearsonr(oos_sub[c].fillna(0.0), oos_sub["final_rt_score"])
        univ[c] = {"r_all": round(float(r_all), 4), "p_all": round(float(p_all), 4), "r_oos": round(float(r_oos), 4), "p_oos": round(float(p_oos), 4)}

    return df, {"cinephile_univariate": univ}


class SklearnLogitDistWrapper:
    """Generic wrapper turning any sklearn regressor (RF, ElasticNet, Huber) into a BetaScoreDist model."""

    def __init__(self, estimator, feature_cols: list[str], use_scaler: bool = True, use_weights: bool = True):
        self.estimator = estimator
        self.feature_cols = list(feature_cols)
        self.use_scaler = use_scaler
        self.use_weights = use_weights
        self.scaler = StandardScaler()
        self.std_score_ = 19.0

    def fit(self, train_df: pd.DataFrame) -> "SklearnLogitDistWrapper":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = np.nan_to_num(valid[self.feature_cols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if self.use_scaler:
            X = np.clip(self.scaler.fit_transform(X), -4.0, 4.0)
        y = valid["final_rt_score"].to_numpy(dtype=float)
        p = np.clip(y / 100.0, 0.03, 0.97)
        z = np.log(p / (1.0 - p))
        sw = compute_cohort_weights(valid) if self.use_weights else None
        try:
            self.estimator.fit(X, z, sample_weight=sw)
        except TypeError:
            self.estimator.fit(X, z)
        pred_s = 100.0 / (1.0 + np.exp(-np.clip(self.estimator.predict(X), -6.0, 6.0)))
        df_inf = math.sqrt(len(y) / max(1.0, len(y) - len(self.feature_cols) - 1.0))
        self.std_score_ = float(np.clip(np.std(y - pred_s) * df_inf, 12.0, 26.0))
        return self

    def predict_dist(self, row: pd.Series) -> BetaScoreDist:
        x = np.array([[float(row.get(c, 0.0)) if pd.notna(row.get(c, 0.0)) else 0.0 for c in self.feature_cols]], dtype=float)
        if self.use_scaler:
            x = np.clip(self.scaler.transform(x), -4.0, 4.0)
        mu = float(100.0 / (1.0 + np.exp(-np.clip(self.estimator.predict(x)[0], -6.0, 6.0))))
        return beta_from_mean_std(mu, self.std_score_, min_conc=2.5, max_conc=25.0)


def compute_full_metrics(
    actual: np.ndarray,
    mean_pred: np.ndarray,
    std_pred: np.ndarray,
    crps_arr: np.ndarray,
    p_fresh60: np.ndarray,
    p_fresh75: np.ndarray,
    v1_ae: np.ndarray,
    v1_crps: np.ndarray,
) -> dict[str, float]:
    ae = np.abs(mean_pred - actual)
    rmse = float(np.sqrt(np.mean((mean_pred - actual) ** 2)))
    mae = float(np.mean(ae))
    r_p = float(np.corrcoef(mean_pred, actual)[0, 1])
    r_s = float(stats.spearmanr(mean_pred, actual).statistic)
    ss_res = float(np.sum((actual - mean_pred) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)

    t_mae, p_mae = stats.ttest_rel(ae, v1_ae)
    t_crps, p_crps = stats.ttest_rel(crps_arr, v1_crps)

    # Classification metrics: Fresh (>= 60) and High-Fresh (>= 75)
    y60 = (actual >= 60.0).astype(int)
    p60 = np.clip(p_fresh60, 1e-4, 1.0 - 1e-4)
    yhat60 = (p60 >= 0.5).astype(int)

    y75 = (actual >= 75.0).astype(int)
    p75 = np.clip(p_fresh75, 1e-4, 1.0 - 1e-4)
    yhat75 = (p75 >= 0.5).astype(int)

    return {
        "r_pearson": round(r_p, 4),
        "r_spearman": round(r_s, 4),
        "r2": round(r2, 4),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "crps": round(float(np.mean(crps_arr)), 3),
        "bias": round(float(np.mean(mean_pred - actual)), 3),
        "mean_std": round(float(np.mean(std_pred)), 3),
        "delta_mae_vs_v1": round(float(np.mean(ae - v1_ae)), 3),
        "t_mae_vs_v1": round(float(t_mae), 3),
        "p_mae_vs_v1": round(float(p_mae), 4),
        "delta_crps_vs_v1": round(float(np.mean(crps_arr - v1_crps)), 3),
        "t_crps_vs_v1": round(float(t_crps), 3),
        "p_crps_vs_v1": round(float(p_crps), 4),
        # Fresh >= 60
        "auc_60": round(float(roc_auc_score(y60, p60)), 4),
        "pr_auc_60": round(float(average_precision_score(y60, p60)), 4),
        "brier_60": round(float(brier_score_loss(y60, p60)), 4),
        "logloss_60": round(float(log_loss(y60, p60)), 4),
        "acc_60": round(float(accuracy_score(y60, yhat60)), 4),
        "prec_60": round(float(precision_score(y60, yhat60, zero_division=0)), 4),
        "rec_60": round(float(recall_score(y60, yhat60, zero_division=0)), 4),
        "f1_60": round(float(f1_score(y60, yhat60, zero_division=0)), 4),
        # High-Fresh >= 75
        "auc_75": round(float(roc_auc_score(y75, p75)), 4),
        "pr_auc_75": round(float(average_precision_score(y75, p75)), 4),
        "brier_75": round(float(brier_score_loss(y75, p75)), 4),
        "f1_75": round(float(f1_score(y75, yhat75, zero_division=0)), 4),
    }


def compute_learning_curves(df: pd.DataFrame, fcols: list[str], oos_ids: set[str]) -> dict[str, Any]:
    """Compute proper boosting-iteration curves and sample-size learning curves (train vs chronological OOS)."""
    # Strict chronological split: train = >=2016 non-OOS (< 2024-04-08), val = 83 Kalshi OOS
    oos_min_date = df[df["movie_id"].isin(oos_ids)]["release_date"].min()
    tr_all = df[(df["release_date"] < oos_min_date) & (df["release_date"] >= "2016-01-01")].dropna(subset=["final_rt_score"]).copy()
    te = df[df["movie_id"].isin(oos_ids)].dropna(subset=["final_rt_score"]).copy()

    X_tr = np.nan_to_num(tr_all[fcols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = tr_all["final_rt_score"].to_numpy(dtype=float)
    w_tr = compute_cohort_weights(tr_all)
    X_te = np.nan_to_num(te[fcols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_te = te["final_rt_score"].to_numpy(dtype=float)

    # 1. Boosting iteration curves (10..350 rounds)
    iters = [10, 25, 50, 80, 110, 150, 200, 250, 320]
    curves: dict[str, Any] = {"iterations": iters, "catboost": {"train_mae": [], "oos_mae": [], "oos_r": []}, "lightgbm": {"train_mae": [], "oos_mae": [], "oos_r": []}, "xgboost": {"train_mae": [], "oos_mae": [], "oos_r": []}}

    # CatBoost staged predictions via single fit up to 320
    cb_tr_df = pd.DataFrame(X_tr, columns=fcols)
    cb_te_df = pd.DataFrame(X_te, columns=fcols)
    for c in CAT_COLUMNS:
        cb_tr_df[c] = tr_all[c].fillna("Unknown").astype(str).to_numpy()
        cb_te_df[c] = te[c].fillna("Unknown").astype(str).to_numpy()
    cb_mdl = CatBoostRegressor(
        loss_function="RMSEWithUncertainty",
        iterations=320,
        depth=5,
        learning_rate=0.045,
        l2_leaf_reg=8.0,
        max_ctr_complexity=2,
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )
    cb_mdl.fit(Pool(cb_tr_df, y_tr, cat_features=list(CAT_COLUMNS), weight=w_tr))
    for n_it in iters:
        p_tr = np.clip(cb_mdl.predict(cb_tr_df, ntree_end=n_it)[:, 0], 4.0, 96.0)
        p_te = np.clip(cb_mdl.predict(cb_te_df, ntree_end=n_it)[:, 0], 4.0, 96.0)
        curves["catboost"]["train_mae"].append(round(float(np.mean(np.abs(p_tr - y_tr))), 3))
        curves["catboost"]["oos_mae"].append(round(float(np.mean(np.abs(p_te - y_te))), 3))
        curves["catboost"]["oos_r"].append(round(float(np.corrcoef(p_te, y_te)[0, 1]), 4))

    # LightGBM staged predictions
    lgb_mdl = lgb.LGBMRegressor(
        n_estimators=320, learning_rate=0.04, max_depth=4, num_leaves=15,
        min_child_samples=20, reg_lambda=6.0, subsample=0.85, colsample_bytree=0.85,
        random_state=42, verbose=-1,
    )
    lgb_mdl.fit(X_tr, y_tr, sample_weight=w_tr)
    for n_it in iters:
        p_tr = lgb_mdl.predict(X_tr, num_iteration=n_it)
        p_te = lgb_mdl.predict(X_te, num_iteration=n_it)
        curves["lightgbm"]["train_mae"].append(round(float(np.mean(np.abs(p_tr - y_tr))), 3))
        curves["lightgbm"]["oos_mae"].append(round(float(np.mean(np.abs(p_te - y_te))), 3))
        curves["lightgbm"]["oos_r"].append(round(float(np.corrcoef(p_te, y_te)[0, 1]), 4))

    # XGBoost staged predictions
    xgb_mdl = xgb.XGBRegressor(
        n_estimators=320, learning_rate=0.04, max_depth=3, reg_lambda=8.0,
        subsample=0.85, colsample_bytree=0.85, random_state=42, verbosity=0,
    )
    xgb_mdl.fit(X_tr, y_tr, sample_weight=w_tr)
    for n_it in iters:
        p_tr = xgb_mdl.predict(X_tr, iteration_range=(0, n_it))
        p_te = xgb_mdl.predict(X_te, iteration_range=(0, n_it))
        curves["xgboost"]["train_mae"].append(round(float(np.mean(np.abs(p_tr - y_tr))), 3))
        curves["xgboost"]["oos_mae"].append(round(float(np.mean(np.abs(p_te - y_te))), 3))
        curves["xgboost"]["oos_r"].append(round(float(np.corrcoef(p_te, y_te)[0, 1]), 4))

    # 2. Sample-size learning curves (chronological suffix of training data)
    fracs = [0.20, 0.40, 0.60, 0.80, 1.00]
    sample_lc = {"fracs": fracs, "n_train": [], "ridge_oos_mae": [], "lgb_oos_mae": [], "ridge_oos_r": [], "lgb_oos_r": []}
    for f in fracs:
        n_sub = max(120, int(len(tr_all) * f))
        sub = tr_all.tail(n_sub)
        sample_lc["n_train"].append(int(len(sub)))
        m_r = RegimeADistributionalPrior(feature_cols=fcols, ridge_alpha=30.0, scale_alpha=50.0).fit(sub)
        p_r = np.array([m_r.predict_dist(row).mean_score for _, row in te.iterrows()])
        sample_lc["ridge_oos_mae"].append(round(float(np.mean(np.abs(p_r - y_te))), 3))
        sample_lc["ridge_oos_r"].append(round(float(np.corrcoef(p_r, y_te)[0, 1]), 4))

        m_l = LightGBMDistributionalPrior(feature_cols=fcols, n_estimators=110, max_depth=4, num_leaves=15, cohort_weighting=True).fit(sub)
        p_l = np.array([m_l.predict_dist(row).mean_score for _, row in te.iterrows()])
        sample_lc["lgb_oos_mae"].append(round(float(np.mean(np.abs(p_l - y_te))), 3))
        sample_lc["lgb_oos_r"].append(round(float(np.corrcoef(p_l, y_te)[0, 1]), 4))

    curves["sample_size_curve"] = sample_lc
    return curves


def eval_downstream_regime_a(
    oos_df: pd.DataFrame,
    snaps_all: pd.DataFrame,
    mean_col: str,
    label: str,
) -> dict[str, Any]:
    """Run exact Regime A (S3-Pure) market-anchored logit & clean-sleeve (35-92c) Kelly backtest."""
    snaps_t7 = snaps_all[snaps_all["horizon_days"] == 7].copy()
    snaps_t14 = snaps_all[snaps_all["horizon_days"] == 14].copy()
    t14_map = dict(zip(snaps_t14["ticker"], snaps_t14["mid_price"].astype(float)))
    snaps_t7["p_t14"] = snaps_t7["ticker"].map(t14_map)
    snaps_t7["pre_drift_14_7"] = (snaps_t7["mid_price"] - snaps_t7["p_t14"]).fillna(0.0)

    ladders_t7: dict[str, list[tuple[float, float]]] = {}
    for mid, grp in snaps_t7.groupby("movie_id"):
        ladders_t7[mid] = list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))

    past_X: list[list[float]] = []
    past_y: list[int] = []
    c_rows = []
    crps_reg_a_list = []
    crps_mkt_list = []

    for _, row in oos_df.sort_values(["release_date", "movie_id"]).iterrows():
        mid = row["movie_id"]
        actual = float(row["actual_score"])
        ladder = ladders_t7[mid]
        mkt_dist = market_ladder_to_beta(ladder)
        crps_mkt_list.append(market_ladder_crps(ladder, actual))

        ens_diff_z = (float(row[mean_col]) - mkt_dist.mean_score) / 25.0
        hype_div = float(np.clip(row.get("hype_base_divergence", 0.0), -3.0, 3.0))

        if len(past_y) >= 25 and len(set(past_y)) == 2:
            theta = fit_market_anchored_logit(
                np.asarray(past_X, dtype=float),
                np.asarray(past_y, dtype=float),
                lam_intercept=2.0,
                lam_slope=4.0,
                lam_feats=14.0,
            )
            a_cal, b_cal, c_ens, c_hype, c_drift = float(theta[0]), float(np.clip(theta[1], 0.85, 1.90)), float(theta[2]), float(theta[3]), float(theta[4])
        else:
            a_cal, b_cal, c_ens, c_hype, c_drift = 0.0, 1.0, 0.0, 0.0, 0.0

        m_snaps = snaps_t7[snaps_t7["movie_id"] == mid]
        avg_drift = float(m_snaps["pre_drift_14_7"].mean()) if not m_snaps.empty else 0.0
        extra_shift = c_ens * ens_diff_z + c_hype * hype_div + c_drift * avg_drift
        crps_reg_a_list.append(calibrated_market_cdf_crps(ladder, actual, alpha=a_cal, beta=b_cal, extra_logit_shift=extra_shift))

        for _, cr in m_snaps.iterrows():
            st_k = float(cr["strike"])
            p_m = float(cr["mid_price"])
            c_dr_k = float(cr["pre_drift_14_7"])
            p_cal_k = float(np.clip(sigmoid(a_cal + b_cal * logit(p_m) + c_ens * ens_diff_z + c_hype * hype_div + c_drift * c_dr_k), 0.005, 0.995))
            y_k = int(actual > st_k)
            c_rows.append({
                "movie_id": mid,
                "event_id": mid.split(":", 1)[1],
                "title": row["title"],
                "release_date": row["release_date"],
                "close_ts": cr["close_ts"],
                "ticker": cr["ticker"],
                "strike": st_k,
                "mid_price": p_m,
                "yes_bid": float(cr["yes_bid"]),
                "yes_ask": float(cr["yes_ask"]),
                "spread": float(cr["spread"]),
                "p_regime_a": p_cal_k,
                "outcome": y_k,
            })
            past_X.append([logit(p_m), ens_diff_z, hype_div, c_dr_k])
            past_y.append(y_k)

    cdf = pd.DataFrame(c_rows)
    bss = movie_clustered_bss(
        cdf["outcome"].to_numpy(),
        cdf["p_regime_a"].to_numpy(),
        cdf["mid_price"].to_numpy(),
        cdf["movie_id"].to_numpy(),
        n_boot=2000,
    )
    crps_skill = movie_clustered_crps_skill(
        np.asarray(crps_reg_a_list),
        np.asarray(crps_mkt_list),
        n_boot=2000,
    )
    # Full Kelly taker backtest + Clean-sleeve (35-92c) Kelly taker backtest
    k_all, _ = run_fractional_kelly_backtest(
        cdf,
        prob_col="p_regime_a",
        kelly_fraction=0.25,
        min_edge=0.04,
        max_bet_frac=0.05,
        execution_mode="taker",
        initial_bankroll=1000.0,
    )
    clean_df = cdf[(cdf["mid_price"] >= 0.35) & (cdf["mid_price"] <= 0.92)].copy()
    k_clean, _ = run_fractional_kelly_backtest(
        clean_df,
        prob_col="p_regime_a",
        kelly_fraction=0.25,
        min_edge=0.04,
        max_bet_frac=0.05,
        execution_mode="taker",
        initial_bankroll=1000.0,
    )
    return {
        "label": label,
        "brier_market": round(float(brier_score(cdf["outcome"], cdf["mid_price"])), 5),
        "brier_regime_a": round(float(brier_score(cdf["outcome"], cdf["p_regime_a"])), 5),
        "bss_point": round(float(bss["point"]), 4),
        "bss_ci95": [round(float(bss["ci_low"]), 4), round(float(bss["ci_high"]), 4)],
        "bss_p_gt0": round(float(bss["p_gt_zero"]), 4),
        "crps_market": round(float(np.mean(crps_mkt_list)), 3),
        "crps_regime_a": round(float(np.mean(crps_reg_a_list)), 3),
        "crps_skill_point": round(float(crps_skill["point"]), 4),
        "kelly_all": k_all,
        "kelly_clean_35_92": k_clean,
    }


def main() -> None:
    df, c_audit = build_sprint3_dataset()
    save_parquet_duckdb(df, DATA_P2B / "sprint3_features.parquet")
    print("=== SPRINT 3 CINEPHILE VS. MAINSTREAM SPREAD UNIVARIATE CHECK ===")
    for k, v in c_audit["cinephile_univariate"].items():
        print(f"  {k:34s} | All r={v['r_all']:+.4f} (p={v['p_all']:.3f}) | OOS r={v['r_oos']:+.4f} (p={v['p_oos']:.3f})")

    wh = load_base_warehouse()
    snaps_t7 = wh["snaps"][wh["snaps"]["horizon_days"] == 7].copy()
    kalshi_mids = set(snaps_t7["movie_id"].unique())
    v1_oos = wh["oos_v1"].sort_values(["release_date", "movie_id"]).reset_index(drop=True)
    v1_ae = np.abs(v1_oos["ens_prior_mean"].to_numpy(dtype=float) - v1_oos["actual_score"].to_numpy(dtype=float))
    v1_crps = v1_oos["crps_ensemble"].to_numpy(dtype=float)

    fcols_v2 = S2_WIN_COLS + CINEPHILE_COLS
    kalshi_eval = (
        df[df["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )

    model_names = [
        "catboost",
        "lightgbm",
        "xgboost",
        "histgbdt",
        "qgbdt",
        "extratrees",
        "randomforest",
        "logit_ridge",
        "elasticnet",
        "huber",
        "mlp",
        "hier_eb",
    ]
    preds_store: dict[str, dict[str, list[float]]] = {
        m: {"mean": [], "std": [], "crps": [], "p60": [], "p75": []} for m in model_names
    }
    cached = None
    actuals = []
    meta_rows = []

    print(f"\nRunning 12-model chronological expanding-window OOS Zoo on {len(kalshi_eval)} Kalshi movies ({len(fcols_v2)} numeric + {len(CAT_COLUMNS)} cat features)...", flush=True)
    for idx, row in kalshi_eval.iterrows():
        rel_date = str(row["release_date"])
        actual = float(row["final_rt_score"])
        actuals.append(actual)
        meta_rows.append({
            "movie_id": row["movie_id"],
            "title": row["title"],
            "release_date": rel_date,
            "actual_score": actual,
            "hype_base_divergence": float(row.get("hype_base_divergence", 0.0)),
        })

        train_all = df[df["release_date"] < rel_date].dropna(subset=["final_rt_score"])
        train_mod = train_all[train_all["release_date"] >= "2016-01-01"]
        if len(train_mod) < 100:
            train_mod = train_all

        if idx % 6 == 0 or cached is None:
            cached = {
                "catboost": CatBoostDistributionalPrior(feature_cols=fcols_v2, cat_cols=CAT_COLUMNS, iterations=220, depth=5, cohort_weighting=True).fit(train_mod),
                "lightgbm": LightGBMDistributionalPrior(feature_cols=fcols_v2, n_estimators=110, max_depth=4, num_leaves=15, cohort_weighting=True).fit(train_mod),
                "xgboost": XGBoostDistributionalPrior(feature_cols=fcols_v2, n_estimators=110, max_depth=3, cohort_weighting=True).fit(train_mod),
                "histgbdt": HistGBDTDistributionalPrior(feature_cols=fcols_v2, max_depth=3, l2_regularization=6.0, min_samples_leaf=20, max_iter=80, cohort_weighting=True).fit(train_mod),
                "qgbdt": QuantileGBDTDistributionalPrior(feature_cols=fcols_v2, max_depth=3, l2_regularization=6.0, min_samples_leaf=20, max_iter=80, cohort_weighting=True).fit(train_mod),
                "extratrees": ExtraTreesDistributionalPrior(feature_cols=fcols_v2, n_estimators=140, max_depth=9, min_samples_leaf=8, cohort_weighting=True).fit(train_mod),
                "randomforest": SklearnLogitDistWrapper(RandomForestRegressor(n_estimators=140, max_depth=9, min_samples_leaf=8, random_state=42, n_jobs=-1), fcols_v2, use_scaler=False).fit(train_mod),
                "logit_ridge": RegimeADistributionalPrior(feature_cols=fcols_v2, ridge_alpha=30.0, scale_alpha=50.0).fit(train_all),
                "elasticnet": SklearnLogitDistWrapper(ElasticNet(alpha=0.05, l1_ratio=0.3, max_iter=2000, random_state=42), fcols_v2, use_scaler=True, use_weights=False).fit(train_all),
                "huber": SklearnLogitDistWrapper(HuberRegressor(alpha=30.0, max_iter=500), fcols_v2, use_scaler=True, use_weights=False).fit(train_all),
                "mlp": MLPDistributionalPrior(feature_cols=fcols_v2, hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=180).fit(train_mod),
                "hier_eb": HierarchicalEBBetaPrior(meta_alpha=30.0, scale_alpha=45.0, cohort_weighting=True).fit(train_mod),
            }

        for m in model_names:
            d_m = cached[m].predict_dist(row)
            preds_store[m]["mean"].append(d_m.mean_score)
            preds_store[m]["std"].append(d_m.std_score)
            preds_store[m]["crps"].append(d_m.crps(actual))
            preds_store[m]["p60"].append(d_m.survival(60.0))
            preds_store[m]["p75"].append(d_m.survival(75.0))

    actual_arr = np.asarray(actuals, dtype=float)
    zoo_metrics: dict[str, dict[str, float]] = {}

    # v1 baseline metrics for full apples-to-apples table
    v1_dists = [beta_from_mean_std(float(m), float(s)) for m, s in zip(v1_oos["ens_prior_mean"], v1_oos["ens_prior_std"])]
    zoo_metrics["v1_baseline_cat_ridge"] = compute_full_metrics(
        actual_arr,
        v1_oos["ens_prior_mean"].to_numpy(dtype=float),
        v1_oos["ens_prior_std"].to_numpy(dtype=float),
        v1_crps,
        np.array([d.survival(60.0) for d in v1_dists]),
        np.array([d.survival(75.0) for d in v1_dists]),
        v1_ae,
        v1_crps,
    )

    for m in model_names:
        ps = preds_store[m]
        zoo_metrics[m] = compute_full_metrics(
            actual_arr,
            np.asarray(ps["mean"]),
            np.asarray(ps["std"]),
            np.asarray(ps["crps"]),
            np.asarray(ps["p60"]),
            np.asarray(ps["p75"]),
            v1_ae,
            v1_crps,
        )

    # Construct heteroscedastic v2 Ensembles + strictly chronological OOF Beta Dispersion Calibration
    ens_specs = {
        "v2_ens_cat_ridge_60_40": [("catboost", 0.60), ("logit_ridge", 0.40)],
        "v2_ens_cat_lgb_ridge_50_25_25": [("catboost", 0.50), ("lightgbm", 0.25), ("logit_ridge", 0.25)],
        "v2_ens_cat_lgb_ridge_45_20_35": [("catboost", 0.45), ("lightgbm", 0.20), ("logit_ridge", 0.35)],
        "v2_ens_top4_cat_lgb_xgb_ridge": [("catboost", 0.40), ("lightgbm", 0.20), ("xgboost", 0.15), ("logit_ridge", 0.25)],
    }

    ens_preds_raw: dict[str, dict[str, np.ndarray]] = {}
    for ename, spec in ens_specs.items():
        means, stds, crpss, p60s, p75s = [], [], [], [], []
        ws = tuple(w for _, w in spec)
        for i in range(len(actual_arr)):
            ds = [beta_from_mean_std(preds_store[m]["mean"][i], preds_store[m]["std"][i]) for m, _ in spec]
            dm = combine_beta_mixture(ds, weights=ws)
            means.append(dm.mean_score)
            stds.append(dm.std_score)
            crpss.append(dm.crps(actual_arr[i]))
            p60s.append(dm.survival(60.0))
            p75s.append(dm.survival(75.0))
        ens_preds_raw[ename] = {
            "mean": np.asarray(means),
            "std": np.asarray(stds),
            "crps": np.asarray(crpss),
            "p60": np.asarray(p60s),
            "p75": np.asarray(p75s),
        }
        zoo_metrics[ename] = compute_full_metrics(
            actual_arr,
            ens_preds_raw[ename]["mean"],
            ens_preds_raw[ename]["std"],
            ens_preds_raw[ename]["crps"],
            ens_preds_raw[ename]["p60"],
            ens_preds_raw[ename]["p75"],
            v1_ae,
            v1_crps,
        )

    # Strictly expanding-window OOF Beta dispersion calibration on best v2 ensemble
    best_ens_name = min(ens_specs.keys(), key=lambda k: zoo_metrics[k]["crps"])
    be = ens_preds_raw[best_ens_name]
    cal_stds, cal_crps, cal_p60, cal_p75, taus = [], [], [], [], []
    for i in range(len(actual_arr)):
        if i >= 12:
            # Estimate empirical residual-to-std ratio strictly on prior OOS movies < i
            past_z = np.abs(actual_arr[:i] - be["mean"][:i]) / np.maximum(be["std"][:i], 5.0)
            # For Normal/Beta, E[|z|] ~ 0.7979 -> optimal scale factor tau = mean(|z|) / 0.7979 shrunk toward 1.0
            raw_tau = float(np.mean(past_z) / 0.7979)
            shrink = i / (i + 20.0)
            tau = float(np.clip(1.0 + shrink * (raw_tau - 1.0), 0.75, 1.40))
        else:
            tau = 1.0
        taus.append(tau)
        d_cal = beta_from_mean_std(float(be["mean"][i]), float(be["std"][i] * tau))
        cal_stds.append(d_cal.std_score)
        cal_crps.append(d_cal.crps(actual_arr[i]))
        cal_p60.append(d_cal.survival(60.0))
        cal_p75.append(d_cal.survival(75.0))

    zoo_metrics["v2_final_calibrated"] = compute_full_metrics(
        actual_arr,
        be["mean"],
        np.asarray(cal_stds),
        np.asarray(cal_crps),
        np.asarray(cal_p60),
        np.asarray(cal_p75),
        v1_ae,
        v1_crps,
    )

    print("\n=== FULL 12-MODEL TABULAR ZOO + v2 ENSEMBLES (83 Kalshi OOS, Zero Market Prices) ===")
    for k, v in sorted(zoo_metrics.items(), key=lambda kv: kv[1]["crps"]):
        print(
            f"  {k:32s} | r={v['r_pearson']:+.4f} | MAE={v['mae']:.2f} (t={v['t_mae_vs_v1']:+.2f}) "
            f"| RMSE={v['rmse']:.2f} | CRPS={v['crps']:.2f} | AUC60={v['auc_60']:.3f} | F1_60={v['f1_60']:.3f} | AUC75={v['auc_75']:.3f}"
        )

    # Save full OOS predictions table for notebook plotting
    oos_out = pd.DataFrame(meta_rows)
    oos_out["v1_mean"] = v1_oos["ens_prior_mean"].to_numpy(dtype=float)
    oos_out["v1_std"] = v1_oos["ens_prior_std"].to_numpy(dtype=float)
    oos_out["v1_crps"] = v1_crps
    for m in model_names:
        oos_out[f"{m}_mean"] = preds_store[m]["mean"]
        oos_out[f"{m}_std"] = preds_store[m]["std"]
        oos_out[f"{m}_crps"] = preds_store[m]["crps"]
        oos_out[f"{m}_p60"] = preds_store[m]["p60"]
        oos_out[f"{m}_p75"] = preds_store[m]["p75"]
    oos_out["v2_mean"] = be["mean"]
    oos_out["v2_std"] = cal_stds
    oos_out["v2_crps"] = cal_crps
    oos_out["v2_p60"] = cal_p60
    oos_out["v2_p75"] = cal_p75
    oos_out["v2_tau"] = taus
    save_parquet_duckdb(oos_out, DATA_P2B / "sprint3_zoo_oos.parquet")

    # Compute proper boosting & sample-size learning curves
    print("\nComputing boosting iteration & sample-size learning curves...", flush=True)
    lcurves = compute_learning_curves(df, fcols_v2, kalshi_mids)

    # Final Head-to-Head Downstream Regime A (S3-Pure) Impact Check vs v1
    print("Running head-to-head Regime A (S3-Pure) downstream impact check vs v1...", flush=True)
    reg_a_v1 = eval_downstream_regime_a(oos_out, wh["snaps"], "v1_mean", "Regime A (v1 Base-Rate)")
    reg_a_v2 = eval_downstream_regime_a(oos_out, wh["snaps"], "v2_mean", "Regime A (v2 Base-Rate)")

    print("\n=== DOWNSTREAM REGIME A (S3-PURE) IMPACT CHECK (v1 vs v2) ===")
    for ra in (reg_a_v1, reg_a_v2):
        kc = ra["kelly_clean_35_92"]
        print(
            f"  {ra['label']:26s} | Brier={ra['brier_regime_a']:.5f} (BSS={ra['bss_point']:+.4f}, p={ra['bss_p_gt0']:.3f}) "
            f"| CRPS={ra['crps_regime_a']:.3f} (Skill={ra['crps_skill_point']:+.4f}) "
            f"| Clean 35-92c: n={kc['n_trades']}, WR={kc['win_rate']:.1%}, NetPnL=${kc['net_pnl']:+.1f}, ROI={kc['roi_on_staked']:+.1%}"
        )

    final_payload = {
        "cinephile_audit": c_audit,
        "best_v2_ensemble": best_ens_name,
        "n_features_v2_num": len(fcols_v2),
        "n_features_v2_cat": len(CAT_COLUMNS),
        "zoo_metrics": zoo_metrics,
        "learning_curves": lcurves,
        "regime_a_v1": reg_a_v1,
        "regime_a_v2": reg_a_v2,
    }
    (DATA_P2B / "sprint3_final_results.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print("\nSaved data/phase2b/sprint3_final_results.json and sprint3_zoo_oos.parquet")


if __name__ == "__main__":
    main()
