r"""Upgrade 2 Statistical Audit: Strictly PIT Wikipedia Edit Velocity & Production-Trouble NLP.

Evaluates:
1. EDA on strictly PIT pre-release Wikipedia revision stats & production-trouble NLP:
   - Mean RT score of `has_trouble_nlp == 1` vs `has_trouble_nlp == 0` (Welch t-test & Mann-Whitney U)
   - Pearson & Spearman correlations of `log_wiki_bytes_pre` and `log_wiki_edits_30d` with RT score
2. Rigorous expanding-window OOS Before vs. After Upgrade 2 comparison across all 83 OOS Kalshi movies:
   - CatBoost (`RMSEWithUncertainty`)
   - LightGBM (`Quantile`)
   - Super-Ensemble (`Ridge + ET + QGBDT + LGB + XGB + CatBoost`)
   Metrics: MAE, RMSE, Pearson r, CRPS, ROC-AUC (movie Fresh>=60 & contract-level),
   and paired movie-clustered bootstrap ΔCRPS + p-value.
3. Saves crisp 140-DPI Robinhood-minimalist 3-panel diagnostic PNG to:
   `C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013\upgrade2_wiki_revisions_nlp.png`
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
from rt_quant.store import PITStore

INK, MUTED, GRID, GREEN, RED, BLUE, AMBER = (
    "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000", "#2563EB", "#D97706"
)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 10.2, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})

UPGRADE2_NEW_COLS = [
    "log_wiki_edits_30d",
    "log_wiki_bytes_pre",
    "has_trouble_nlp",
    "trouble_nlp_count",
]


def run_oos_suite(
    feat_df: pd.DataFrame,
    kalshi_eval: pd.DataFrame,
    snaps_t7: pd.DataFrame,
    feature_cols: list[str],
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
                feature_cols=feature_cols, iterations=220, depth=5, cohort_weighting=True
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

    print(f"Completed [{label}] ({len(feature_cols)} features) on {len(kalshi_eval)} OOS movies in {time.time() - t0:.1f}s")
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

    # ------------------------------------------------------------------
    # 1. EDA: Strictly PIT Production-Trouble NLP & Revision Velocity
    # ------------------------------------------------------------------
    eda_df = movies_df[movies_df["wiki_bytes_pre"].notna() & movies_df["final_rt_score"].notna()].copy()
    eda_df["log_wiki_bytes_pre"] = np.log1p(eda_df["wiki_bytes_pre"].astype(float))
    eda_df["log_wiki_edits_30d"] = np.log1p(eda_df["wiki_edits_30d"].astype(float))
    eda_df["has_trouble_nlp"] = (eda_df["has_trouble_nlp"].astype(float) >= 1.0).astype(int)

    t1 = eda_df[eda_df["has_trouble_nlp"] == 1]["final_rt_score"].astype(float)
    t0 = eda_df[eda_df["has_trouble_nlp"] == 0]["final_rt_score"].astype(float)
    t_stat, t_pval = stats.ttest_ind(t1, t0, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(t1, t0, alternative="two-sided")

    r_bytes, p_bytes = stats.pearsonr(eda_df["log_wiki_bytes_pre"], eda_df["final_rt_score"])
    rho_bytes, sp_bytes = stats.spearmanr(eda_df["log_wiki_bytes_pre"], eda_df["final_rt_score"])
    r_edits, p_edits = stats.pearsonr(eda_df["log_wiki_edits_30d"], eda_df["final_rt_score"])
    rho_edits, sp_edits = stats.spearmanr(eda_df["log_wiki_edits_30d"], eda_df["final_rt_score"])

    # Also check Kalshi-only EDA
    k_eda = eda_df[eda_df["movie_id"].isin(kalshi_mids)]
    kt1 = k_eda[k_eda["has_trouble_nlp"] == 1]["final_rt_score"].astype(float)
    kt0 = k_eda[k_eda["has_trouble_nlp"] == 0]["final_rt_score"].astype(float)
    kt_stat, kt_pval = stats.ttest_ind(kt1, kt0, equal_var=False) if len(kt1) >= 2 and len(kt0) >= 2 else (np.nan, np.nan)

    print("\n=== UPGRADE 2 EDA: STRICTLY PIT WIKIPEDIA REVISIONS & PRODUCTION-TROUBLE NLP ===")
    print(f"  Queried corpus with RT score (N={len(eda_df)}):")
    print(f"    has_trouble_nlp == 1 (n={len(t1):3d}): Mean RT = {t1.mean():.2f}% (SD={t1.std():.2f}, SE={t1.sem():.2f})")
    print(f"    has_trouble_nlp == 0 (n={len(t0):3d}): Mean RT = {t0.mean():.2f}% (SD={t0.std():.2f}, SE={t0.sem():.2f})")
    print(f"    Gap (Trouble - Clean)      : {t1.mean() - t0.mean():+.2f} RT pts | Welch t={t_stat:.2f} (p={t_pval:.4g}) | Mann-Whitney p={u_pval:.4g}")
    print(f"    log_wiki_bytes_pre vs RT   : Pearson r={r_bytes:+.3f} (p={p_bytes:.4g}) | Spearman rho={rho_bytes:+.3f} (p={sp_bytes:.4g})")
    print(f"    log_wiki_edits_30d vs RT   : Pearson r={r_edits:+.3f} (p={p_edits:.4g}) | Spearman rho={rho_edits:+.3f} (p={sp_edits:.4g})")
    print(f"  OOS Kalshi subset (N={len(k_eda)}):")
    print(f"    has_trouble_nlp == 1 (n={len(kt1):2d}): Mean RT = {kt1.mean():.2f}% vs == 0 (n={len(kt0):2d}): Mean RT = {kt0.mean():.2f}% (Gap={kt1.mean()-kt0.mean():+.2f} pts, Welch p={kt_pval:.4g})")

    # ------------------------------------------------------------------
    # 2. Before vs. After Upgrade 2 Expanding-Window OOS Evaluation
    # ------------------------------------------------------------------
    feat_df = build_pit_features(movies_df, pageviews_df)
    kalshi_eval = (
        feat_df[feat_df["movie_id"].isin(kalshi_mids)]
        .dropna(subset=["final_rt_score"])
        .sort_values(["release_date", "movie_id"])
        .reset_index(drop=True)
    )
    print(f"\nRunning Expanding-Window OOS Audit on {len(kalshi_eval)} Kalshi movies...")

    before_cols = [c for c in FEATURE_COLUMNS if c not in UPGRADE2_NEW_COLS]
    after_cols = list(FEATURE_COLUMNS)

    res_before = run_oos_suite(feat_df, kalshi_eval, snaps_t7, before_cols, label="Before Upgrade 2")
    res_after = run_oos_suite(feat_df, kalshi_eval, snaps_t7, after_cols, label="After Upgrade 2")

    print("\n=== BEFORE vs. AFTER UPGRADE 2 STATISTICAL AUDIT (83 OOS KALSHI MOVIES) ===")
    summary_table = {}
    for key, name in (
        ("cat", "CatBoost (RMSEWithUncertainty)"),
        ("lgb", "LightGBM (Quantile)"),
        ("ens", "Super-Ensemble"),
    ):
        sb = summarize_model(res_before[key], res_before[f"{key}_c"])
        sa = summarize_model(res_after[key], res_after[f"{key}_c"])
        # Paired movie-clustered bootstrap ΔCRPS = CRPS_before - CRPS_after (>0 means improvement)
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
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), gridspec_kw={"wspace": 0.28})

    # Panel (a): Production-Trouble NLP Score Gap (Bar + 95% CI + Jittered distribution)
    ax0 = axes[0]
    means = [t0.mean(), t1.mean()]
    ci95 = [1.96 * t0.sem(), 1.96 * t1.sem()]
    bars = ax0.bar(
        [0, 1], means, yerr=ci95, capsize=5, width=0.50,
        color=[BLUE, RED], alpha=0.86, error_kw={"ecolor": INK, "elinewidth": 1.4}
    )
    for i, (m, c_val, n_cnt) in enumerate(zip(means, ci95, [len(t0), len(t1)])):
        ax0.text(i, m + c_val + 1.8, f"{m:.1f}%\n(n={n_cnt})", ha="center", va="bottom",
                 fontsize=8.4, color=INK, fontweight="semibold")
    gap = t1.mean() - t0.mean()
    ax0.set_xticks([0, 1])
    ax0.set_xticklabels(["No Trouble Signals\n(has_trouble_nlp=0)", "Pre-Release Trouble\n(has_trouble_nlp=1)"], fontsize=8.3)
    ax0.set_ylim(0, max(means) + 18)
    ax0.set_ylabel("Final Rotten Tomatoes Score (%)")
    ax0.set_title(f"(a) PIT Production-Trouble NLP Gap\n({gap:+.1f} pts, Welch p={t_pval:.3g})")
    ax0.grid(axis="y")

    # Panel (b): Pre-release Wikipedia Article Bytes & Edit Velocity vs. Final RT Score
    ax1 = axes[1]
    sc = ax1.scatter(
        eda_df["log_wiki_bytes_pre"],
        eda_df["final_rt_score"],
        c=eda_df["log_wiki_edits_30d"],
        cmap="viridis",
        s=22,
        alpha=0.72,
        edgecolors="none",
    )
    # Binned mean trend line for log_wiki_bytes_pre
    valid_b = eda_df[eda_df["log_wiki_bytes_pre"] > 0].copy()
    if len(valid_b) >= 20:
        valid_b["bin"] = pd.qcut(valid_b["log_wiki_bytes_pre"], q=6, duplicates="drop")
        trend = valid_b.groupby("bin", observed=True).agg(
            x=("log_wiki_bytes_pre", "mean"), y=("final_rt_score", "mean")
        )
        ax1.plot(trend["x"], trend["y"], color=INK, linewidth=2.0, marker="o", markersize=4.5, label="Binned Mean RT")
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.046)
    cbar.set_label("log(1 + Edits 30d)", fontsize=7.8, color=MUTED)
    cbar.ax.tick_params(labelsize=7.5, colors=MUTED)
    ax1.set_xlabel("log(1 + Pre-Release Wiki Bytes) [T-7d]")
    ax1.set_ylabel("Final Rotten Tomatoes Score (%)")
    ax1.set_title(f"(b) Wiki Size & Edit Velocity vs. RT\n(Bytes r={r_bytes:+.2f}, Edits30d r={r_edits:+.2f})")
    ax1.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax1.grid(True)

    # Panel (c): Paired OOS CRPS & Pearson r Lift (Before vs. After Upgrade 2)
    ax2 = axes[2]
    m_keys = ["cat", "lgb", "ens"]
    m_labels = ["CatBoost\n(RMSEwUnc)", "LightGBM\n(Quantile)", "Super-\nEnsemble"]
    x = np.arange(len(m_keys))
    w = 0.34

    crps_b = [summary_table[k]["before"]["crps"] for k in m_keys]
    crps_a = [summary_table[k]["after"]["crps"] for k in m_keys]
    r_b = [summary_table[k]["before"]["corr"] for k in m_keys]
    r_a = [summary_table[k]["after"]["corr"] for k in m_keys]

    ax2.bar(x - w / 2, crps_b, width=w, color=MUTED, alpha=0.78, label="Before Upgrade 2 (CRPS)")
    ax2.bar(x + w / 2, crps_a, width=w, color=GREEN, alpha=0.88, label="After Upgrade 2 (CRPS)")
    for i, k in enumerate(m_keys):
        dcrps = summary_table[k]["boot_dcrps"]["point"]
        pval = summary_table[k]["boot_dcrps"]["p_val"]
        ax2.text(x[i] - w / 2, crps_b[i] + 0.08, f"{crps_b[i]:.2f}", ha="center", fontsize=7.6, color=MUTED, fontweight="semibold")
        ax2.text(x[i] + w / 2, crps_a[i] + 0.08, f"{crps_a[i]:.2f}", ha="center", fontsize=7.8, color=INK, fontweight="semibold")
        ax2.text(
            x[i], max(crps_b[i], crps_a[i]) + 0.45,
            f"r: {r_b[i]:.2f}->{r_a[i]:.2f}\nΔCRPS {dcrps:+.2f} (p={pval:.2f})",
            ha="center", fontsize=7.1, color=BLUE if dcrps > 0 else RED, fontweight="semibold"
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.3)
    ymin = min(crps_b + crps_a) - 1.2
    ymax = max(crps_b + crps_a) + 1.65
    ax2.set_ylim(max(0.0, ymin), ymax)
    ax2.set_ylabel("OOS CRPS (RT pts, lower = better)")
    ax2.set_title("(c) OOS CRPS & Pearson r Lift\n(83 Kalshi Movies, Before vs. After)")
    ax2.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax2.grid(axis="y")

    art_dir = Path(r"C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013")
    art_dir.mkdir(parents=True, exist_ok=True)
    out_png = art_dir / "upgrade2_wiki_revisions_nlp.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved Upgrade 2 diagnostic PNG to {out_png}")

    # Save audit JSON summary for reference
    out_json = store_dir / "upgrade2_audit_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "eda": {
                    "n_queried_with_rt": int(len(eda_df)),
                    "n_trouble_1": int(len(t1)),
                    "n_trouble_0": int(len(t0)),
                    "mean_rt_trouble_1": float(t1.mean()),
                    "mean_rt_trouble_0": float(t0.mean()),
                    "gap_pts": float(t1.mean() - t0.mean()),
                    "welch_t": float(t_stat),
                    "welch_p": float(t_pval),
                    "mannwhitney_p": float(u_pval),
                    "pearson_r_bytes": float(r_bytes),
                    "pearson_p_bytes": float(p_bytes),
                    "spearman_rho_bytes": float(rho_bytes),
                    "pearson_r_edits_30d": float(r_edits),
                    "pearson_p_edits_30d": float(p_edits),
                    "spearman_rho_edits_30d": float(rho_edits),
                },
                "oos_models": summary_table,
            },
            f,
            indent=2,
        )
    print(f"Saved Upgrade 2 audit JSON to {out_json}")


if __name__ == "__main__":
    main()
