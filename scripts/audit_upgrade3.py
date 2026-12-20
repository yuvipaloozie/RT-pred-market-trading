r"""Upgrade 3 Statistical Audit: Lead Cast & Producer Empirical-Bayes Priors + Native CatBoost Categoricals.

Evaluates:
1. Coverage & EDA across all 1,574 films and the 83 OOS Kalshi movies:
   - `lead_actor` and `producer` % populated across 1,574 films
   - % of Kalshi movies with `lead_actor_has_history == 1` and `producer_has_history == 1`
   - Pearson r & Spearman rho of strictly PIT `lead_actor_eb_score` and `producer_eb_score`
     with actual `final_rt_score` (full corpus, history-only subset, and Kalshi OOS subset)
   - Top & Bottom Producer / Lead-Actor Career Base Rates (min >= 4 films)
2. Rigorous expanding-window OOS Before (28f + 5 cats) vs. After (32f + 7 cats) comparison
   across all 83 OOS Kalshi movies:
   - CatBoost (`RMSEWithUncertainty`)
   - LightGBM (`Quantile`)
   - Super-Ensemble (`Ridge + ET + QGBDT + LGB + XGB + CatBoost`)
   Metrics: MAE, RMSE, Pearson r, CRPS, Fresh-60 AUC, Contract AUC,
   and paired movie-clustered bootstrap ΔCRPS + 95% CI + p-value.
3. Saves crisp 140-DPI Robinhood-minimalist 3-panel diagnostic PNG to:
   `C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013\upgrade3_cast_producer_eb.png`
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
    "axes.titlesize": 10.0, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})

UPGRADE3_NEW_COLS = [
    "lead_actor_eb_score",
    "lead_actor_has_history",
    "producer_eb_score",
    "producer_has_history",
]
BEFORE_CAT_COLS = ["director", "writer", "studio", "primary_genre", "release_window"]
AFTER_CAT_COLS = list(CAT_COLUMNS)


def run_oos_suite(
    feat_df: pd.DataFrame,
    kalshi_eval: pd.DataFrame,
    snaps_t7: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    label: str,
) -> dict[str, pd.DataFrame]:
    """Run strictly expanding-window OOS evaluation for CatBoost, LightGBM, and Super-Ensemble."""
    t0 = time.time()
    recs: dict[str, list[dict]] = {"cat": [], "lgb": [], "ens": []}
    contract_recs: dict[str, list[dict]] = {"cat": [], "lgb": [], "ens": []}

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
        for key, dist in (("cat", d_cat), ("lgb", d_lgb), ("ens", d_ens)):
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
        f"Completed [{label}] ({len(feature_cols)} features, {len(cat_cols)} cats) "
        f"on {len(kalshi_eval)} OOS movies in {time.time() - t0:.1f}s"
    )
    return {
        "cat": pd.DataFrame(recs["cat"]),
        "lgb": pd.DataFrame(recs["lgb"]),
        "ens": pd.DataFrame(recs["ens"]),
        "cat_c": pd.DataFrame(contract_recs["cat"]),
        "lgb_c": pd.DataFrame(contract_recs["lgb"]),
        "ens_c": pd.DataFrame(contract_recs["ens"]),
    }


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
        movies_df = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()
        pageviews_df = store.con.execute("SELECT * FROM pageviews").df()
        snaps_all = store.query_market_snapshots(venue="kalshi")
        pit_checks = store.assert_no_lookahead()

    print(f"PITStore checks: {pit_checks}")
    snaps_t7 = snaps_all[snaps_all["horizon_days"] == 7].copy()
    kalshi_mids = set(snaps_t7["movie_id"].unique())

    # Build strictly chronological PIT features
    feat_df = build_pit_features(movies_df, pageviews_df)
    kalshi_eval = (
        feat_df[feat_df["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # 1. Coverage & EDA: Lead Cast & Producer Empirical-Bayes Priors
    # ------------------------------------------------------------------
    n_total = len(movies_df)
    n_actor_pop = int((movies_df["lead_actor"].fillna("Unknown") != "Unknown").sum())
    n_prod_pop = int((movies_df["producer"].fillna("Unknown") != "Unknown").sum())
    pct_actor_pop = 100.0 * n_actor_pop / n_total
    pct_prod_pop = 100.0 * n_prod_pop / n_total

    n_k_eval = len(kalshi_eval)
    n_k_actor_hist = int((kalshi_eval["lead_actor_has_history"] == 1.0).sum())
    n_k_prod_hist = int((kalshi_eval["producer_has_history"] == 1.0).sum())
    pct_k_actor_hist = 100.0 * n_k_actor_hist / n_k_eval
    pct_k_prod_hist = 100.0 * n_k_prod_hist / n_k_eval

    valid_all = feat_df.dropna(subset=["final_rt_score"]).copy()
    valid_actor_h = valid_all[valid_all["lead_actor_has_history"] == 1.0]
    valid_prod_h = valid_all[valid_all["producer_has_history"] == 1.0]

    r_act_all, p_act_all = stats.pearsonr(valid_all["lead_actor_eb_score"], valid_all["final_rt_score"])
    rho_act_all, _ = stats.spearmanr(valid_all["lead_actor_eb_score"], valid_all["final_rt_score"])
    r_prd_all, p_prd_all = stats.pearsonr(valid_all["producer_eb_score"], valid_all["final_rt_score"])
    rho_prd_all, _ = stats.spearmanr(valid_all["producer_eb_score"], valid_all["final_rt_score"])

    r_act_h, p_act_h = stats.pearsonr(valid_actor_h["lead_actor_eb_score"], valid_actor_h["final_rt_score"])
    r_prd_h, p_prd_h = stats.pearsonr(valid_prod_h["producer_eb_score"], valid_prod_h["final_rt_score"])

    r_act_k, p_act_k = stats.pearsonr(kalshi_eval["lead_actor_eb_score"], kalshi_eval["final_rt_score"])
    r_prd_k, p_prd_k = stats.pearsonr(kalshi_eval["producer_eb_score"], kalshi_eval["final_rt_score"])

    print("\n=== UPGRADE 3 COVERAGE & EDA: LEAD CAST & PRODUCER EB PRIORS ===")
    print(f"  Corpus lead_actor populated   : {n_actor_pop:,} / {n_total:,} ({pct_actor_pop:.1f}%)")
    print(f"  Corpus producer populated     : {n_prod_pop:,} / {n_total:,} ({pct_prod_pop:.1f}%)")
    print(f"  Kalshi OOS lead_actor history : {n_k_actor_hist} / {n_k_eval} ({pct_k_actor_hist:.1f}%)")
    print(f"  Kalshi OOS producer history   : {n_k_prod_hist} / {n_k_eval} ({pct_k_prod_hist:.1f}%)")
    print(f"  Full corpus (N={len(valid_all):,}):")
    print(f"    lead_actor_eb_score vs RT   : Pearson r={r_act_all:+.4f} (p={p_act_all:.4g}) | Spearman rho={rho_act_all:+.4f}")
    print(f"    producer_eb_score   vs RT   : Pearson r={r_prd_all:+.4f} (p={p_prd_all:.4g}) | Spearman rho={rho_prd_all:+.4f}")
    print(f"  History-only subsets:")
    print(f"    lead_actor_has_history==1 (n={len(valid_actor_h):3d}): r={r_act_h:+.4f} (p={p_act_h:.4g})")
    print(f"    producer_has_history==1   (n={len(valid_prod_h):3d}): r={r_prd_h:+.4f} (p={p_prd_h:.4g})")
    print(f"  Kalshi OOS (N={n_k_eval}):")
    print(f"    lead_actor_eb_score vs RT   : r={r_act_k:+.4f} (p={p_act_k:.4g})")
    print(f"    producer_eb_score   vs RT   : r={r_prd_k:+.4f} (p={p_prd_k:.4g})")

    # Top & Bottom Producer / Lead-Actor Career Base Rates (min >= 4 films)
    actor_rates = (
        valid_all[valid_all["lead_actor"] != "Unknown"]
        .groupby("lead_actor")["final_rt_score"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"lead_actor": "name"})
    )
    actor_rates["role"] = "Actor"
    actor_rates = actor_rates[actor_rates["count"] >= 4]

    prod_rates = (
        valid_all[valid_all["producer"] != "Unknown"]
        .groupby("producer")["final_rt_score"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"producer": "name"})
    )
    prod_rates["role"] = "Producer"
    prod_rates = prod_rates[prod_rates["count"] >= 4]

    combined_rates = pd.concat([actor_rates, prod_rates], ignore_index=True)
    combined_rates = combined_rates.sort_values("mean", ascending=False).reset_index(drop=True)
    print(f"\n  Entities with >= 4 films: {len(actor_rates)} actors, {len(prod_rates)} producers")
    print("  Top 6 Career Base Rates (>=4 films):")
    print(combined_rates.head(6).to_string(index=False))
    print("  Bottom 6 Career Base Rates (>=4 films):")
    print(combined_rates.tail(6).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Before vs. After Upgrade 3 Expanding-Window OOS Evaluation
    # ------------------------------------------------------------------
    print(f"\nRunning Expanding-Window OOS Audit on {len(kalshi_eval)} Kalshi movies...")
    before_cols = [c for c in FEATURE_COLUMNS if c not in UPGRADE3_NEW_COLS]
    after_cols = list(FEATURE_COLUMNS)

    res_before = run_oos_suite(
        feat_df, kalshi_eval, snaps_t7, before_cols, BEFORE_CAT_COLS, label="Before Upgrade 3 (28f + 5 cats)"
    )
    res_after = run_oos_suite(
        feat_df, kalshi_eval, snaps_t7, after_cols, AFTER_CAT_COLS, label="After Upgrade 3 (32f + 7 cats)"
    )

    print("\n=== BEFORE vs. AFTER UPGRADE 3 STATISTICAL AUDIT (83 OOS KALSHI MOVIES) ===")
    summary_table = {}
    for key, name in (
        ("cat", "CatBoost (RMSEWithUncertainty)"),
        ("lgb", "LightGBM (Quantile)"),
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

    # ------------------------------------------------------------------
    # 3. Crisp 140-DPI Robinhood-Minimalist 3-Panel Diagnostic Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), gridspec_kw={"wspace": 0.30})

    # Panel (a): Top & Bottom Producer / Lead-Actor Career Base Rates (min >= 4 films)
    ax0 = axes[0]
    top_k = combined_rates.head(6)
    bot_k = combined_rates.tail(6)
    plot_rates = pd.concat([top_k, bot_k], ignore_index=True).sort_values("mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(plot_rates))
    corp_mean = float(valid_all["final_rt_score"].mean())
    colors = [GREEN if m >= corp_mean else RED for m in plot_rates["mean"]]

    ax0.barh(y_pos, plot_rates["mean"], height=0.66, color=colors, alpha=0.84)
    ax0.axvline(corp_mean, color=INK, linestyle="--", linewidth=1.1, alpha=0.75, label=f"Corpus Mean ({corp_mean:.1f}%)")
    labels_a = [
        f"{r['name'][:19]} [{'P' if r['role'] == 'Producer' else 'A'}] (n={int(r['count'])})"
        for _, r in plot_rates.iterrows()
    ]
    for i, m in enumerate(plot_rates["mean"]):
        ax0.text(min(m + 1.5, 96.5), i, f"{m:.0f}%", va="center", ha="left", fontsize=7.5, color=INK, fontweight="semibold")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels_a, fontsize=7.5, color=INK)
    ax0.set_xlim(0, 108)
    ax0.set_xlabel("Career Mean RT Score (%)")
    ax0.set_title("(a) Top & Bottom Producer [P] / Actor [A]\nCareer Base Rates (min >= 4 films)")
    ax0.legend(frameon=False, fontsize=7.4, loc="lower right")
    ax0.grid(axis="x")

    # Panel (b): Strictly PIT producer_eb_score & lead_actor_eb_score vs. Final RT Score
    ax1 = axes[1]
    # Scatter history-bearing points lightly, plus crisp binned mean trend lines
    ax1.scatter(
        valid_prod_h["producer_eb_score"],
        valid_prod_h["final_rt_score"],
        color=GREEN, alpha=0.22, s=16, edgecolors="none",
    )
    ax1.scatter(
        valid_actor_h["lead_actor_eb_score"],
        valid_actor_h["final_rt_score"],
        color=BLUE, alpha=0.20, s=16, edgecolors="none",
    )
    if len(valid_prod_h) >= 24:
        vp = valid_prod_h.copy()
        vp["bin"] = pd.qcut(vp["producer_eb_score"], q=6, duplicates="drop")
        tr_p = vp.groupby("bin", observed=True).agg(x=("producer_eb_score", "mean"), y=("final_rt_score", "mean"))
        ax1.plot(
            tr_p["x"], tr_p["y"], color=GREEN, linewidth=2.3, marker="o", markersize=5.0,
            label=f"Producer EB (r={r_prd_h:+.2f}, n={len(valid_prod_h)})",
        )
    if len(valid_actor_h) >= 24:
        va = valid_actor_h.copy()
        va["bin"] = pd.qcut(va["lead_actor_eb_score"], q=6, duplicates="drop")
        tr_a = va.groupby("bin", observed=True).agg(x=("lead_actor_eb_score", "mean"), y=("final_rt_score", "mean"))
        ax1.plot(
            tr_a["x"], tr_a["y"], color=BLUE, linewidth=2.3, marker="s", markersize=4.8,
            label=f"Lead-Actor EB (r={r_act_h:+.2f}, n={len(valid_actor_h)})",
        )
    ax1.plot([35, 90], [35, 90], color=MUTED, linestyle=":", linewidth=1.1, alpha=0.75, label="45° Calibration")
    ax1.set_xlim(35, 90)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Strictly PIT Empirical-Bayes Prior Score (%)")
    ax1.set_ylabel("Final Rotten Tomatoes Score (%)")
    ax1.set_title(f"(b) PIT Producer & Lead-Actor EB vs. RT\n(All N={len(valid_all):,}: Prod r={r_prd_all:+.2f}, Act r={r_act_all:+.2f})")
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax1.grid(True)

    # Panel (c): Before vs. After Upgrade 3 OOS CRPS, Pearson r, and ROC-AUC
    ax2 = axes[2]
    m_keys = ["cat", "lgb", "ens"]
    m_labels = ["CatBoost\n(RMSEwUnc)", "LightGBM\n(Quantile)", "Super-\nEnsemble"]
    x = np.arange(len(m_keys))
    w = 0.34

    crps_b = [summary_table[k]["before"]["crps"] for k in m_keys]
    crps_a = [summary_table[k]["after"]["crps"] for k in m_keys]
    r_b = [summary_table[k]["before"]["corr"] for k in m_keys]
    r_a = [summary_table[k]["after"]["corr"] for k in m_keys]
    auc_b = [summary_table[k]["before"]["auc_fresh"] for k in m_keys]
    auc_a = [summary_table[k]["after"]["auc_fresh"] for k in m_keys]

    ax2.bar(x - w / 2, crps_b, width=w, color=MUTED, alpha=0.76, label="Before (28f + 5 cats)")
    ax2.bar(x + w / 2, crps_a, width=w, color=GREEN, alpha=0.88, label="After (32f + 7 cats)")
    for i, k in enumerate(m_keys):
        dcrps = summary_table[k]["boot_dcrps"]["point"]
        pval = summary_table[k]["boot_dcrps"]["p_val"]
        ax2.text(x[i] - w / 2, crps_b[i] + 0.08, f"{crps_b[i]:.2f}", ha="center", fontsize=7.5, color=MUTED, fontweight="semibold")
        ax2.text(x[i] + w / 2, crps_a[i] + 0.08, f"{crps_a[i]:.2f}", ha="center", fontsize=7.7, color=INK, fontweight="semibold")
        ax2.text(
            x[i], max(crps_b[i], crps_a[i]) + 0.42,
            f"r: {r_b[i]:.2f}->{r_a[i]:.2f} | AUC: {auc_b[i]:.2f}->{auc_a[i]:.2f}\nΔCRPS {dcrps:+.2f} (p={pval:.2f})",
            ha="center", fontsize=6.9, color=BLUE if dcrps > 0 else RED, fontweight="semibold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.3)
    ymin = min(crps_b + crps_a) - 1.2
    ymax = max(crps_b + crps_a) + 1.85
    ax2.set_ylim(max(0.0, ymin), ymax)
    ax2.set_ylabel("OOS CRPS (RT pts, lower = better)")
    ax2.set_title("(c) OOS CRPS, Pearson r & Fresh-60 AUC\n(83 Kalshi Movies, Before vs. After)")
    ax2.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax2.grid(axis="y")

    art_dir = Path(r"C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013")
    art_dir.mkdir(parents=True, exist_ok=True)
    out_png = art_dir / "upgrade3_cast_producer_eb.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved Upgrade 3 diagnostic PNG to {out_png}")

    out_json = store_dir / "upgrade3_audit_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "coverage_eda": {
                    "n_total": n_total,
                    "n_actor_pop": n_actor_pop,
                    "pct_actor_pop": pct_actor_pop,
                    "n_prod_pop": n_prod_pop,
                    "pct_prod_pop": pct_prod_pop,
                    "n_kalshi_eval": n_k_eval,
                    "n_kalshi_actor_hist": n_k_actor_hist,
                    "pct_kalshi_actor_hist": pct_k_actor_hist,
                    "n_kalshi_prod_hist": n_k_prod_hist,
                    "pct_kalshi_prod_hist": pct_k_prod_hist,
                    "r_actor_eb_all": float(r_act_all),
                    "p_actor_eb_all": float(p_act_all),
                    "rho_actor_eb_all": float(rho_act_all),
                    "r_producer_eb_all": float(r_prd_all),
                    "p_producer_eb_all": float(p_prd_all),
                    "rho_producer_eb_all": float(rho_prd_all),
                    "n_actor_hist_all": int(len(valid_actor_h)),
                    "r_actor_eb_hist": float(r_act_h),
                    "p_actor_eb_hist": float(p_act_h),
                    "n_producer_hist_all": int(len(valid_prod_h)),
                    "r_producer_eb_hist": float(r_prd_h),
                    "p_producer_eb_hist": float(p_prd_h),
                    "r_actor_eb_kalshi": float(r_act_k),
                    "p_actor_eb_kalshi": float(p_act_k),
                    "r_producer_eb_kalshi": float(r_prd_k),
                    "p_producer_eb_kalshi": float(p_prd_k),
                },
                "oos_models": summary_table,
            },
            f,
            indent=2,
        )
    print(f"Saved Upgrade 3 audit JSON to {out_json}")


if __name__ == "__main__":
    main()
