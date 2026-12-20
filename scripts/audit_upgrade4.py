r"""Upgrade 4 Statistical Audit: Corpus Scale-Up (2011-2026) & Historical Wikimedia Pre-Release Pageviews.

Evaluates:
1. Before (1,574 films, 84 PV movies) vs. After Upgrade 4 (2,300+ films, 700+ PV movies)
   strictly expanding-window OOS performance across all 83 OOS Kalshi movies for:
   - CatBoost (`RMSEWithUncertainty`)
   - LightGBM (`Quantile`)
   - Ridge Beta (`RegimeADistributionalPrior`)
   - Super-Ensemble (`Ridge + ET + QGBDT + LGB + XGB + CatBoost`)
   Metrics: MAE, RMSE, Pearson r, CRPS, Fresh-60 AUC, Contract AUC,
   and paired movie-clustered bootstrap ΔCRPS (Before - After) + 95% CI + p-value.
2. Historical Wikimedia pre-release hype EDA (`log_wiki_views_7d`, `wiki_momentum`,
   and `hype_base_divergence` vs. `final_rt_score`) across all 700+ PV-enriched films.
3. Saves crisp 140-DPI Robinhood-minimalist 3-panel diagnostic PNG to:
   `C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013\upgrade4_scale_and_wikimedia.png`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from rt_quant.backtest import movie_clustered_bootstrap
from rt_quant.features import FEATURE_COLUMNS, build_pit_features
from rt_quant.models import (
    CatBoostDistributionalPrior,
    ExtraTreesDistributionalPrior,
    LightGBMDistributionalPrior,
    QuantileGBDTDistributionalPrior,
    RegimeADistributionalPrior,
    XGBoostDistributionalPrior,
    combine_beta_mixture,
)
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS
from rt_quant.store import PITStore

INK, MUTED, GRID, GREEN, RED, BLUE, AMBER = (
    "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000", "#2563EB", "#D97706"
)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 9.8, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})


def run_oos_suite(
    feat_df: pd.DataFrame,
    kalshi_eval: pd.DataFrame,
    snaps_t7: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    label: str,
) -> dict[str, pd.DataFrame]:
    """Run strictly expanding-window OOS evaluation for CatBoost, LightGBM, Ridge Beta, and Super-Ensemble."""
    t0 = time.time()
    keys = ("cat", "lgb", "ridge", "ens")
    recs: dict[str, list[dict]] = {k: [] for k in keys}
    contract_recs: dict[str, list[dict]] = {k: [] for k in keys}

    snaps_by_mid = {mid: grp for mid, grp in snaps_t7.groupby("movie_id")}
    cached_models = None

    for idx, row in kalshi_eval.iterrows():
        mid = row["movie_id"]
        rel_date = str(row["release_date"])
        actual = float(row["final_rt_score"])

        train_movies = feat_df[feat_df["release_date"] < rel_date].dropna(subset=["final_rt_score"])

        if idx % 6 == 0 or cached_models is None:
            m_ridge = RegimeADistributionalPrior(
                feature_cols=feature_cols, ridge_alpha=30.0, scale_alpha=50.0
            ).fit(train_movies)
            m_et = ExtraTreesDistributionalPrior(
                feature_cols=feature_cols, n_estimators=140, max_depth=9, min_samples_leaf=8, cohort_weighting=True
            ).fit(train_movies)
            m_qgbdt = QuantileGBDTDistributionalPrior(
                feature_cols=feature_cols, max_depth=3, l2_regularization=6.0, min_samples_leaf=20, max_iter=80, cohort_weighting=True
            ).fit(train_movies)
            m_lgb = LightGBMDistributionalPrior(
                feature_cols=feature_cols, n_estimators=110, max_depth=4, num_leaves=15, cohort_weighting=True
            ).fit(train_movies)
            m_xgb = XGBoostDistributionalPrior(
                feature_cols=feature_cols, n_estimators=110, max_depth=3, cohort_weighting=True
            ).fit(train_movies)
            m_cat = CatBoostDistributionalPrior(
                feature_cols=feature_cols, cat_cols=cat_cols, iterations=220, depth=5, cohort_weighting=True
            ).fit(train_movies)
            cached_models = (m_ridge, m_et, m_qgbdt, m_lgb, m_xgb, m_cat)
        else:
            m_ridge, m_et, m_qgbdt, m_lgb, m_xgb, m_cat = cached_models

        d_ridge = m_ridge.predict_dist(row)
        d_et = m_et.predict_dist(row)
        d_qgbdt = m_qgbdt.predict_dist(row)
        d_lgb = m_lgb.predict_dist(row)
        d_xgb = m_xgb.predict_dist(row)
        d_cat = m_cat.predict_dist(row)
        d_ens = combine_beta_mixture(
            [d_ridge, d_et, d_qgbdt, d_lgb, d_xgb, d_cat],
            weights=(0.15, 0.15, 0.15, 0.15, 0.15, 0.25),
        )

        m_snaps = snaps_by_mid.get(mid)
        for key, dist in (("cat", d_cat), ("lgb", d_lgb), ("ridge", d_ridge), ("ens", d_ens)):
            recs[key].append(
                {
                    "movie_id": mid,
                    "title": row["title"],
                    "release_date": rel_date,
                    "actual_score": actual,
                    "pred_mean": dist.mean_score,
                    "pred_std": dist.std_score,
                    "p_fresh_60": dist.survival(60.0),
                    "crps": dist.crps(actual),
                }
            )
            if m_snaps is not None:
                for _, sr in m_snaps.iterrows():
                    k_strike = float(sr["strike"])
                    contract_recs[key].append(
                        {
                            "movie_id": mid,
                            "strike": k_strike,
                            "p_yes": dist.survival(k_strike),
                            "outcome_yes": int(sr["outcome_yes"]),
                        }
                    )

    print(
        f"Completed [{label}] (N_corpus={len(feat_df):,}) "
        f"on {len(kalshi_eval)} OOS movies in {time.time() - t0:.1f}s"
    )
    out = {k: pd.DataFrame(recs[k]) for k in keys}
    for k in keys:
        out[f"{k}_c"] = pd.DataFrame(contract_recs[k])
    return out


def summarize_model(df: pd.DataFrame, c_df: pd.DataFrame) -> dict[str, float]:
    y = df["actual_score"].to_numpy(dtype=float)
    p = df["pred_mean"].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    corr = float(np.corrcoef(p, y)[0, 1])
    crps = float(df["crps"].mean())
    auc_fresh = float(roc_auc_score((y >= 60.0).astype(int), df["p_fresh_60"].to_numpy(dtype=float)))
    auc_contract = float(roc_auc_score(c_df["outcome_yes"].to_numpy(dtype=int), c_df["p_yes"].to_numpy(dtype=float)))
    return {
        "mae": mae,
        "rmse": rmse,
        "corr": corr,
        "crps": crps,
        "auc_fresh": auc_fresh,
        "auc_contract": auc_contract,
    }


def main() -> None:
    store_dir = ROOT / "data" / "pit_store"
    with PITStore(store_dir) as store:
        store.register_existing()
        movies_after = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()
        pv_after = store.con.execute("SELECT * FROM pageviews").df()
        snaps_all = store.query_market_snapshots(venue="kalshi")
        pit_checks = store.assert_no_lookahead()

    print(f"PITStore checks: {pit_checks}")
    assert all(pit_checks.values()), f"PITStore lookahead check failed: {pit_checks}"

    snaps_t7 = snaps_all[snaps_all["horizon_days"] == 7].copy()
    kalshi_mids = set(snaps_t7["movie_id"].unique())

    # Exact Before Upgrade 4 slice (1,574 films, 84 Kalshi PV movies)
    movies_before = movies_after[movies_after["source"] != "wiki_rt_2011_2015"].copy().reset_index(drop=True)
    pv_before = pv_after[pv_after["movie_id"].str.startswith("kalshi:")].copy().reset_index(drop=True)

    # Exact Baseline (~250f: curated aux + Kalshi only, no wiki_rt_2016_2024 or wiki_rt_2011_2015)
    movies_base250 = movies_after[
        ~movies_after["source"].isin(["wiki_rt_2016_2024", "wiki_rt_2011_2015"])
    ].copy().reset_index(drop=True)

    n_before_movies = len(movies_before)
    n_after_movies = len(movies_after)
    n_before_pv_movies = int(pv_before["movie_id"].nunique())
    n_after_pv_movies = int(pv_after["movie_id"].nunique())
    n_base250 = len(movies_base250)

    print(
        f"Corpus sizes: Baseline={n_base250:,} | Before Upgrade 4={n_before_movies:,} ({n_before_pv_movies} PV movies) | "
        f"After Upgrade 4={n_after_movies:,} ({n_after_pv_movies} PV movies, {len(pv_after):,} PV rows)"
    )

    # Build strictly chronological PIT features
    feat_before = build_pit_features(movies_before, pv_before)
    feat_after = build_pit_features(movies_after, pv_after)
    feat_base250 = build_pit_features(movies_base250, pv_before)

    kalshi_before = (
        feat_before[feat_before["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )
    kalshi_after = (
        feat_after[feat_after["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )
    kalshi_base250 = (
        feat_base250[feat_base250["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # 1. Historical Wikimedia Pre-Release Hype EDA (across all PV-enriched films)
    # ------------------------------------------------------------------
    pv_mids_all = set(pv_after["movie_id"].unique())
    pv_enriched = (
        feat_after[feat_after["movie_id"].isin(pv_mids_all)]
        .dropna(subset=["final_rt_score"])
        .copy()
    )
    pv_hist_only = pv_enriched[~pv_enriched["movie_id"].str.startswith("kalshi:")].copy()
    pv_kalshi_only = pv_enriched[pv_enriched["movie_id"].str.startswith("kalshi:")].copy()

    r_views_all, p_views_all = stats.pearsonr(pv_enriched["log_wiki_views_7d"], pv_enriched["final_rt_score"])
    rho_views_all, _ = stats.spearmanr(pv_enriched["log_wiki_views_7d"], pv_enriched["final_rt_score"])
    r_mom_all, p_mom_all = stats.pearsonr(pv_enriched["wiki_momentum"], pv_enriched["final_rt_score"])
    r_div_all, p_div_all = stats.pearsonr(pv_enriched["hype_base_divergence"], pv_enriched["final_rt_score"])
    rho_div_all, _ = stats.spearmanr(pv_enriched["hype_base_divergence"], pv_enriched["final_rt_score"])

    r_views_hist, p_views_hist = stats.pearsonr(pv_hist_only["log_wiki_views_7d"], pv_hist_only["final_rt_score"])
    r_div_hist, p_div_hist = stats.pearsonr(pv_hist_only["hype_base_divergence"], pv_hist_only["final_rt_score"])
    r_views_k, p_views_k = stats.pearsonr(pv_kalshi_only["log_wiki_views_7d"], pv_kalshi_only["final_rt_score"])
    r_div_k, p_div_k = stats.pearsonr(pv_kalshi_only["hype_base_divergence"], pv_kalshi_only["final_rt_score"])

    # History coverage boost on Kalshi OOS from 2011-2015 expansion
    hist_cols = [
        "director_has_history",
        "writer_has_history",
        "lead_actor_has_history",
        "producer_has_history",
        "has_prev_installment",
    ]
    cov_before = {c: int((kalshi_before[c] == 1.0).sum()) for c in hist_cols}
    cov_after = {c: int((kalshi_after[c] == 1.0).sum()) for c in hist_cols}

    print("\n=== UPGRADE 4 WIKIMEDIA PRE-RELEASE HYPE EDA & HISTORY COVERAGE ===")
    print(f"  PV-enriched films total : {len(pv_enriched):,} (Historical={len(pv_hist_only):,}, Kalshi={len(pv_kalshi_only)})")
    print(f"  All PV films (N={len(pv_enriched):,}):")
    print(f"    log_wiki_views_7d    vs RT : Pearson r={r_views_all:+.4f} (p={p_views_all:.4g}) | Spearman rho={rho_views_all:+.4f}")
    print(f"    wiki_momentum        vs RT : Pearson r={r_mom_all:+.4f} (p={p_mom_all:.4g})")
    print(f"    hype_base_divergence vs RT : Pearson r={r_div_all:+.4f} (p={p_div_all:.4g}) | Spearman rho={rho_div_all:+.4f}")
    print(f"  Historical 2016-2024 PV subset (n={len(pv_hist_only):,}):")
    print(f"    log_wiki_views_7d    vs RT : r={r_views_hist:+.4f} (p={p_views_hist:.4g})")
    print(f"    hype_base_divergence vs RT : r={r_div_hist:+.4f} (p={p_div_hist:.4g})")
    print(f"  Kalshi OOS PV subset (n={len(pv_kalshi_only)}):")
    print(f"    log_wiki_views_7d    vs RT : r={r_views_k:+.4f} (p={p_views_k:.4g})")
    print(f"    hype_base_divergence vs RT : r={r_div_k:+.4f} (p={p_div_k:.4g})")
    print("  Kalshi OOS Prior-History Coverage (Before 1,574f -> After 2011-2026):")
    for c in hist_cols:
        print(f"    {c:24s}: {cov_before[c]:2d}/{len(kalshi_after)} ({100*cov_before[c]/len(kalshi_after):4.1f}%) -> "
              f"{cov_after[c]:2d}/{len(kalshi_after)} ({100*cov_after[c]/len(kalshi_after):4.1f}%) "
              f"({cov_after[c]-cov_before[c]:+d})")

    # ------------------------------------------------------------------
    # 2. Expanding-Window OOS Evaluation: Baseline(250f), Before, After
    # ------------------------------------------------------------------
    print(f"\nRunning Expanding-Window OOS Audit on {len(kalshi_after)} Kalshi movies...")
    base_24_cols = [
        c for c in FEATURE_COLUMNS
        if c not in (
            "log_wiki_edits_30d", "log_wiki_bytes_pre", "has_trouble_nlp", "trouble_nlp_count",
            "lead_actor_eb_score", "lead_actor_has_history", "producer_eb_score", "producer_has_history",
        )
    ]
    base_5_cats = ["director", "writer", "studio", "primary_genre", "release_window"]

    res_base250 = run_oos_suite(
        feat_base250, kalshi_base250, snaps_t7, base_24_cols, base_5_cats,
        label=f"Baseline ({n_base250}f, 24f + 5 cats)",
    )
    res_before = run_oos_suite(
        feat_before, kalshi_before, snaps_t7, list(FEATURE_COLUMNS), list(CAT_COLUMNS),
        label=f"Before Upgrade 4 ({n_before_movies:,}f, {n_before_pv_movies} PV)",
    )
    res_after = run_oos_suite(
        feat_after, kalshi_after, snaps_t7, list(FEATURE_COLUMNS), list(CAT_COLUMNS),
        label=f"After Upgrade 4 ({n_after_movies:,}f, {n_after_pv_movies} PV)",
    )

    print("\n=== BEFORE vs. AFTER UPGRADE 4 STATISTICAL AUDIT (83 OOS KALSHI MOVIES) ===")
    summary_table = {}
    for key, name in (
        ("cat", "CatBoost (RMSEWithUncertainty)"),
        ("lgb", "LightGBM (Quantile)"),
        ("ridge", "Ridge Beta"),
        ("ens", "Super-Ensemble"),
    ):
        sb = summarize_model(res_before[key], res_before[f"{key}_c"])
        sa = summarize_model(res_after[key], res_after[f"{key}_c"])
        c_b = res_before[key]["crps"].to_numpy(dtype=float)
        c_a = res_after[key]["crps"].to_numpy(dtype=float)
        mids = res_before[key]["movie_id"].tolist()
        groups = {m: [float(c_b[i] - c_a[i])] for i, m in enumerate(mids)}
        boot = movie_clustered_bootstrap(
            groups,
            lambda g: float(np.mean([v[0] for v in g.values()])),
            n_boot=2000,
            seed=42,
        )
        summary_table[key] = {"name": name, "before": sb, "after": sa, "boot_dcrps": boot}
        print(f"\n  [{name}]")
        print(
            f"    Before: MAE={sb['mae']:.3f} | RMSE={sb['rmse']:.3f} | r={sb['corr']:+.4f} | "
            f"CRPS={sb['crps']:.3f} | AUC(Fresh60)={sb['auc_fresh']:.4f} | AUC(Contract)={sb['auc_contract']:.4f}"
        )
        print(
            f"    After : MAE={sa['mae']:.3f} | RMSE={sa['rmse']:.3f} | r={sa['corr']:+.4f} | "
            f"CRPS={sa['crps']:.3f} | AUC(Fresh60)={sa['auc_fresh']:.4f} | AUC(Contract)={sa['auc_contract']:.4f}"
        )
        print(
            f"    Delta : dMAE={sa['mae']-sb['mae']:+.3f} | dRMSE={sa['rmse']-sb['rmse']:+.3f} | "
            f"dr={sa['corr']-sb['corr']:+.4f} | dCRPS(B-A)={boot['point']:+.3f} "
            f"[95% CI {boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}], p={boot['p_val']:.4f} | "
            f"dAUC(Fresh60)={sa['auc_fresh']-sb['auc_fresh']:+.4f} | dAUC(Contract)={sa['auc_contract']-sb['auc_contract']:+.4f}"
        )

    # Load prior audit JSONs for exact cumulative progression in Panel (c)
    u2_json = json.loads((store_dir / "upgrade2_audit_summary.json").read_text(encoding="utf-8"))
    u3_json = json.loads((store_dir / "upgrade3_audit_summary.json").read_text(encoding="utf-8"))
    base250_cat = summarize_model(res_base250["cat"], res_base250["cat_c"])
    base250_ens = summarize_model(res_base250["ens"], res_base250["ens_c"])

    progression = {
        "stages": [
            f"Baseline\n({n_base250}f)",
            "Scaled\n(1,574f)",
            "Upgrade 2\n(+WikiRev)",
            "Upgrade 3\n(+Cast/Prod)",
            f"Upgrade 4\n({n_after_movies:,}f+PV)",
        ],
        "cat_crps": [
            base250_cat["crps"],
            u2_json["oos_models"]["cat"]["before"]["crps"],
            u2_json["oos_models"]["cat"]["after"]["crps"],
            u3_json["oos_models"]["cat"]["after"]["crps"],
            summary_table["cat"]["after"]["crps"],
        ],
        "cat_r": [
            base250_cat["corr"],
            u2_json["oos_models"]["cat"]["before"]["corr"],
            u2_json["oos_models"]["cat"]["after"]["corr"],
            u3_json["oos_models"]["cat"]["after"]["corr"],
            summary_table["cat"]["after"]["corr"],
        ],
        "ens_crps": [
            base250_ens["crps"],
            u2_json["oos_models"]["ens"]["before"]["crps"],
            u2_json["oos_models"]["ens"]["after"]["crps"],
            u3_json["oos_models"]["ens"]["after"]["crps"],
            summary_table["ens"]["after"]["crps"],
        ],
        "ens_r": [
            base250_ens["corr"],
            u2_json["oos_models"]["ens"]["before"]["corr"],
            u2_json["oos_models"]["ens"]["after"]["corr"],
            u3_json["oos_models"]["ens"]["after"]["corr"],
            summary_table["ens"]["after"]["corr"],
        ],
    }

    # ------------------------------------------------------------------
    # 3. Crisp 140-DPI Robinhood-Minimalist 3-Panel Diagnostic Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), gridspec_kw={"wspace": 0.30})

    # Panel (a): Expanded Corpus Growth (2011-2026, n = 2,300+ films)
    ax0 = axes[0]
    m_yr = movies_after.copy()
    m_yr["year"] = m_yr["release_date"].str.slice(0, 4).astype(int)
    years = list(range(2011, 2027))
    c_new = [
        int(((m_yr["year"] == y) & (m_yr["source"] == "wiki_rt_2011_2015")).sum())
        for y in years
    ]
    c_hist = [
        int(((m_yr["year"] == y) & (m_yr["source"] != "wiki_rt_2011_2015") & (~m_yr["movie_id"].str.startswith("kalshi:"))).sum())
        for y in years
    ]
    c_kal = [
        int(((m_yr["year"] == y) & (m_yr["movie_id"].str.startswith("kalshi:"))).sum())
        for y in years
    ]
    x_yr = np.arange(len(years))
    ax0.bar(x_yr, c_new, color=GREEN, alpha=0.88, label=f"Upgrade 4: 2011-2015 (+{sum(c_new):,})")
    ax0.bar(x_yr, c_hist, bottom=c_new, color=BLUE, alpha=0.78, label=f"Prior Historical ({sum(c_hist):,})")
    ax0.bar(x_yr, c_kal, bottom=np.array(c_new) + np.array(c_hist), color=AMBER, alpha=0.92, label=f"Kalshi OOS ({sum(c_kal)})")
    ax0.set_xticks(x_yr[::2])
    ax0.set_xticklabels([str(y) for y in years[::2]], fontsize=8.0)
    ax0.set_ylabel("Theatrical Films with RT Score")
    ax0.set_xlabel("Release Year")
    ax0.set_title(f"(a) Expanded PIT Corpus (2011-2026)\nN = {n_after_movies:,} Films (+{n_after_movies - n_before_movies:,} vs. Prior)")
    ax0.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax0.grid(axis="y")

    # Panel (b): Historical Wikimedia Pre-Release Hype vs. Final RT Score across 700+ films
    ax1 = axes[1]
    ax1.scatter(
        pv_hist_only["log_wiki_views_7d"],
        pv_hist_only["final_rt_score"],
        color=BLUE, alpha=0.26, s=16, edgecolors="none",
        label=f"Historical 2016-2024 (n={len(pv_hist_only):,})",
    )
    ax1.scatter(
        pv_kalshi_only["log_wiki_views_7d"],
        pv_kalshi_only["final_rt_score"],
        color=AMBER, alpha=0.72, s=24, edgecolors="none",
        label=f"Kalshi OOS 2024-2026 (n={len(pv_kalshi_only)})",
    )
    if len(pv_enriched) >= 30:
        tmp = pv_enriched.copy()
        tmp["bin"] = pd.qcut(tmp["log_wiki_views_7d"], q=6, duplicates="drop")
        tr = tmp.groupby("bin", observed=True).agg(
            x=("log_wiki_views_7d", "mean"), y=("final_rt_score", "mean")
        )
        ax1.plot(
            tr["x"], tr["y"], color=INK, linewidth=2.3, marker="o", markersize=5.0,
            label="6-Bin Mean Trend",
        )
    ax1.axhline(60.0, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.set_ylim(0, 104)
    ax1.set_xlabel("PIT Pre-Release log(1 + 7d Wiki Views) [T-14d..T-7d]")
    ax1.set_ylabel("Final Rotten Tomatoes Score (%)")
    ax1.set_title(
        f"(b) Wikimedia Pre-Release Hype vs. RT (N={len(pv_enriched):,})\n"
        f"Views r={r_views_all:+.2f} (p={p_views_all:.2g}) | HypeDiv r={r_div_all:+.2f} (p={p_div_all:.2g})"
    )
    ax1.legend(frameon=False, fontsize=7.3, loc="lower right")
    ax1.grid(True)

    # Panel (c): Cumulative Progression of CatBoost & Super-Ensemble OOS CRPS & Pearson r
    ax2 = axes[2]
    xs = np.arange(len(progression["stages"]))
    w = 0.34
    ax2.bar(xs - w / 2, progression["cat_crps"], width=w, color=GREEN, alpha=0.86, label="CatBoost CRPS")
    ax2.bar(xs + w / 2, progression["ens_crps"], width=w, color=BLUE, alpha=0.78, label="Super-Ens CRPS")
    for i in xs:
        ax2.text(
            i - w / 2, progression["cat_crps"][i] + 0.08,
            f"{progression['cat_crps'][i]:.2f}", ha="center", fontsize=6.9, color=INK, fontweight="semibold"
        )
        ax2.text(
            i + w / 2, progression["ens_crps"][i] + 0.08,
            f"{progression['ens_crps'][i]:.2f}", ha="center", fontsize=6.9, color=BLUE, fontweight="semibold"
        )

    all_crps = progression["cat_crps"] + progression["ens_crps"]
    ax2.set_ylim(max(0.0, min(all_crps) - 1.5), max(all_crps) + 1.3)
    ax2.set_ylabel("OOS CRPS (RT pts, lower = better)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(progression["stages"], fontsize=7.2)
    ax2.grid(axis="y")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(GRID)
    ax2_r.plot(xs, progression["cat_r"], color=INK, linewidth=2.0, marker="o", markersize=4.8, label="CatBoost r")
    ax2_r.plot(xs, progression["ens_r"], color=RED, linewidth=1.8, linestyle="--", marker="s", markersize=4.2, label="Super-Ens r")
    all_r = progression["cat_r"] + progression["ens_r"]
    ax2_r.set_ylim(min(all_r) - 0.14, max(all_r) + 0.08)
    ax2_r.set_ylabel("OOS Pearson r (higher = better)", color=INK)
    ax2_r.tick_params(axis="y", colors=INK)

    ax2.set_title("(c) Cumulative OOS Progression (83 Kalshi)\nBaseline (250f) -> Upgrade 4")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.6, loc="lower left", ncol=2)

    art_dir = Path(r"C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013")
    art_dir.mkdir(parents=True, exist_ok=True)
    out_png = art_dir / "upgrade4_scale_and_wikimedia.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved Upgrade 4 diagnostic PNG to {out_png}")

    out_json = store_dir / "upgrade4_audit_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "corpus_counts": {
                    "baseline_250f": n_base250,
                    "before_movies": n_before_movies,
                    "after_movies": n_after_movies,
                    "added_2011_2015": n_after_movies - n_before_movies,
                    "before_pv_movies": n_before_pv_movies,
                    "after_pv_movies": n_after_pv_movies,
                    "after_pv_rows": int(len(pv_after)),
                },
                "wikimedia_eda": {
                    "n_pv_all": int(len(pv_enriched)),
                    "n_pv_hist": int(len(pv_hist_only)),
                    "n_pv_kalshi": int(len(pv_kalshi_only)),
                    "r_views_all": float(r_views_all),
                    "p_views_all": float(p_views_all),
                    "rho_views_all": float(rho_views_all),
                    "r_momentum_all": float(r_mom_all),
                    "p_momentum_all": float(p_mom_all),
                    "r_hype_div_all": float(r_div_all),
                    "p_hype_div_all": float(p_div_all),
                    "rho_hype_div_all": float(rho_div_all),
                    "r_views_hist": float(r_views_hist),
                    "p_views_hist": float(p_views_hist),
                    "r_hype_div_hist": float(r_div_hist),
                    "p_hype_div_hist": float(p_div_hist),
                    "r_views_kalshi": float(r_views_k),
                    "p_views_kalshi": float(p_views_k),
                    "r_hype_div_kalshi": float(r_div_k),
                    "p_hype_div_kalshi": float(p_div_k),
                },
                "kalshi_history_coverage": {"before": cov_before, "after": cov_after},
                "oos_models": summary_table,
                "cumulative_progression": progression,
            },
            f,
            indent=2,
        )
    print(f"Saved Upgrade 4 audit JSON to {out_json}")


if __name__ == "__main__":
    main()
