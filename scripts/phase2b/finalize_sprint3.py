"""Finalize Sprint 3 from saved `sprint3_zoo_oos.parquet`:
- Computes full 12-model tabular zoo + diverse v2 ensembles + OOF Beta dispersion calibration
- Computes boosting iteration & sample-size learning curves
- Runs head-to-head Regime A (S3-Pure) downstream impact check (v1 vs S2-C vs v2-Stack)
- Saves `data/phase2b/sprint3_final_results.json` and updates `data/phase2b/sprint3_zoo_oos.parquet`
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "phase2b"))

import numpy as np
import pandas as pd

from eval_harness import (
    DATA_P2B,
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
from rt_quant.models import (
    beta_from_mean_std,
    calibrated_market_cdf_crps,
    combine_beta_mixture,
    fit_market_anchored_logit,
    market_ladder_crps,
    market_ladder_to_beta,
)
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS
from run_sprint3_full_zoo import (
    CINEPHILE_COLS,
    S2_WIN_COLS,
    compute_full_metrics,
    compute_learning_curves,
)


def eval_downstream_regime_a(
    oos_df: pd.DataFrame,
    snaps_all: pd.DataFrame,
    mean_col: str,
    label: str,
) -> dict[str, Any]:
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
    m_rows = []

    for _, row in oos_df.sort_values(["release_date", "movie_id"]).iterrows():
        mid = row["movie_id"]
        ev_id = mid.split(":", 1)[1]
        actual = float(row["actual_score"])
        ladder = ladders_t7[mid]
        mkt_dist = market_ladder_to_beta(ladder)
        crps_mkt = market_ladder_crps(ladder, actual)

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
            a_cal, b_cal, c_ens, c_hype, c_drift = (
                float(theta[0]),
                float(np.clip(theta[1], 0.85, 1.90)),
                float(theta[2]),
                float(theta[3]),
                float(theta[4]),
            )
        else:
            a_cal, b_cal, c_ens, c_hype, c_drift = 0.0, 1.0, 0.0, 0.0, 0.0

        m_snaps = snaps_t7[snaps_t7["movie_id"] == mid]
        avg_drift = float(m_snaps["pre_drift_14_7"].mean()) if not m_snaps.empty else 0.0
        extra_shift = c_ens * ens_diff_z + c_hype * hype_div + c_drift * avg_drift
        crps_ra = calibrated_market_cdf_crps(ladder, actual, alpha=a_cal, beta=b_cal, extra_logit_shift=extra_shift)
        m_rows.append({"event_id": ev_id, "crps_market": crps_mkt, "crps_regime_a": crps_ra})

        for _, cr in m_snaps.iterrows():
            st_k = float(cr["strike"])
            p_m = float(cr["mid_price"])
            c_dr_k = float(cr["pre_drift_14_7"])
            p_cal_k = float(
                np.clip(
                    sigmoid(a_cal + b_cal * logit(p_m) + c_ens * ens_diff_z + c_hype * hype_div + c_drift * c_dr_k),
                    0.005,
                    0.995,
                )
            )
            y_k = int(actual > st_k)
            c_rows.append({
                "movie_id": mid,
                "event_id": ev_id,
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
                "outcome_yes": y_k,
            })
            past_X.append([logit(p_m), ens_diff_z, hype_div, c_dr_k])
            past_y.append(y_k)

    cdf = pd.DataFrame(c_rows)
    mdf = pd.DataFrame(m_rows)
    bss = movie_clustered_bss(cdf, "p_regime_a", market_prob_col="mid_price", outcome_col="outcome_yes", event_col="event_id", n_boot=2000)
    crps_skill = movie_clustered_crps_skill(mdf, "crps_regime_a", market_crps_col="crps_market", event_col="event_id", n_boot=2000)

    k_all_res = run_fractional_kelly_backtest(
        cdf,
        model_prob_col="p_regime_a",
        execution="taker",
        kelly_mult=0.25,
        max_movie_risk_pct=0.05,
        min_edge=0.04,
        min_price=0.08,
        max_price=0.92,
        initial_bankroll=1000.0,
    )
    k_clean_res = run_fractional_kelly_backtest(
        cdf,
        model_prob_col="p_regime_a",
        execution="taker",
        kelly_mult=0.25,
        max_movie_risk_pct=0.05,
        min_edge=0.04,
        min_price=0.35,
        max_price=0.92,
        initial_bankroll=1000.0,
    )
    k_all = k_all_res.summary
    k_clean = k_clean_res.summary
    return {
        "label": label,
        "brier_market": round(float(bss["bs_market"]), 5),
        "brier_regime_a": round(float(bss["bs_model"]), 5),
        "bss_point": round(float(bss["point"]), 4),
        "bss_ci95": [round(float(bss["ci_low"]), 4), round(float(bss["ci_high"]), 4)],
        "bss_p_val": round(float(bss["p_val"]), 4),
        "crps_market": round(float(crps_skill["crps_market"]), 3),
        "crps_regime_a": round(float(crps_skill["crps_model"]), 3),
        "crps_skill_point": round(float(crps_skill["point"]), 4),
        "crps_skill_p_val": round(float(crps_skill["p_val"]), 4),
        "kelly_all": k_all,
        "kelly_clean_35_92": k_clean,
    }


def main() -> None:
    oos = read_parquet_duckdb(DATA_P2B / "sprint3_zoo_oos.parquet")
    s2 = read_parquet_duckdb(DATA_P2B / "sprint2_best_oos.parquet")
    df3 = read_parquet_duckdb(DATA_P2B / "sprint3_features.parquet")
    wh = load_base_warehouse()

    # Merge S2-C predictions onto oos (idempotent)
    oos = oos.drop(columns=[c for c in ("s2c_mean", "s2c_std", "s2c_crps") if c in oos.columns])
    oos = oos.merge(
        s2[["movie_id", "ens_mean", "ens_std", "ens_crps"]].rename(
            columns={"ens_mean": "s2c_mean", "ens_std": "s2c_std", "ens_crps": "s2c_crps"}
        ),
        on="movie_id",
        how="left",
    )

    actual = oos["actual_score"].to_numpy(dtype=float)
    v1_ae = np.abs(oos["v1_mean"].to_numpy(dtype=float) - actual)
    v1_crps = oos["v1_crps"].to_numpy(dtype=float)

    model_names = [
        "catboost", "lightgbm", "xgboost", "histgbdt", "qgbdt",
        "extratrees", "randomforest", "logit_ridge", "elasticnet",
        "huber", "mlp", "hier_eb",
    ]
    zoo_metrics: dict[str, dict[str, float]] = {}

    v1_dists = [beta_from_mean_std(float(m), float(s)) for m, s in zip(oos["v1_mean"], oos["v1_std"])]
    zoo_metrics["v1_baseline_cat_ridge"] = compute_full_metrics(
        actual, oos["v1_mean"].to_numpy(), oos["v1_std"].to_numpy(), v1_crps,
        np.array([d.survival(60.0) for d in v1_dists]),
        np.array([d.survival(75.0) for d in v1_dists]),
        v1_ae, v1_crps,
    )

    s2_dists = [beta_from_mean_std(float(m), float(s)) for m, s in zip(oos["s2c_mean"], oos["s2c_std"])]
    zoo_metrics["s2c_cat_ridge_74feat"] = compute_full_metrics(
        actual, oos["s2c_mean"].to_numpy(), oos["s2c_std"].to_numpy(), oos["s2c_crps"].to_numpy(),
        np.array([d.survival(60.0) for d in s2_dists]),
        np.array([d.survival(75.0) for d in s2_dists]),
        v1_ae, v1_crps,
    )

    for m in model_names:
        zoo_metrics[m] = compute_full_metrics(
            actual,
            oos[f"{m}_mean"].to_numpy(),
            oos[f"{m}_std"].to_numpy(),
            oos[f"{m}_crps"].to_numpy(),
            oos[f"{m}_p60"].to_numpy(),
            oos[f"{m}_p75"].to_numpy(),
            v1_ae,
            v1_crps,
        )

    # Diverse v2 Ensembles (including CatBoost + LightGBM + Logit-Ridge AND Diverse Top-4 Zoo Stack!)
    ens_specs = {
        "v2_ens_cat_lgb_ridge": [("catboost", 0.45), ("lightgbm", 0.20), ("logit_ridge", 0.35)],
        "v2_ens_diverse_zoo_et_cb_xgb_enet": [("extratrees", 0.35), ("catboost", 0.25), ("xgboost", 0.20), ("elasticnet", 0.20)],
        "v2_ens_super_stack": [("s2c", 0.45), ("extratrees", 0.30), ("xgboost", 0.15), ("elasticnet", 0.10)],
    }

    ens_raw = {}
    for ename, spec in ens_specs.items():
        means, stds, crpss, p60s, p75s = [], [], [], [], []
        ws = tuple(w for _, w in spec)
        for i in range(len(actual)):
            ds = [beta_from_mean_std(float(oos[f"{m}_mean"].iloc[i]), float(oos[f"{m}_std"].iloc[i])) for m, _ in spec]
            dm = combine_beta_mixture(ds, weights=ws)
            means.append(dm.mean_score)
            stds.append(dm.std_score)
            crpss.append(dm.crps(actual[i]))
            p60s.append(dm.survival(60.0))
            p75s.append(dm.survival(75.0))
        ens_raw[ename] = {
            "mean": np.asarray(means),
            "std": np.asarray(stds),
            "crps": np.asarray(crpss),
            "p60": np.asarray(p60s),
            "p75": np.asarray(p75s),
        }
        zoo_metrics[ename] = compute_full_metrics(
            actual, ens_raw[ename]["mean"], ens_raw[ename]["std"], ens_raw[ename]["crps"],
            ens_raw[ename]["p60"], ens_raw[ename]["p75"], v1_ae, v1_crps,
        )

    # Expanding-window OOF Beta dispersion calibration on the best v2 ensemble
    best_ens = min(ens_specs.keys(), key=lambda k: zoo_metrics[k]["crps"])
    be = ens_raw[best_ens]
    cal_stds, cal_crps, cal_p60, cal_p75, taus = [], [], [], [], []
    for i in range(len(actual)):
        if i >= 12:
            past_z = np.abs(actual[:i] - be["mean"][:i]) / np.maximum(be["std"][:i], 5.0)
            raw_tau = float(np.mean(past_z) / 0.7979)
            shrink = i / (i + 20.0)
            tau = float(np.clip(1.0 + shrink * (raw_tau - 1.0), 0.75, 1.40))
        else:
            tau = 1.0
        taus.append(tau)
        d_cal = beta_from_mean_std(float(be["mean"][i]), float(be["std"][i] * tau))
        cal_stds.append(d_cal.std_score)
        cal_crps.append(d_cal.crps(actual[i]))
        cal_p60.append(d_cal.survival(60.0))
        cal_p75.append(d_cal.survival(75.0))

    zoo_metrics["v2_final_calibrated"] = compute_full_metrics(
        actual, be["mean"], np.asarray(cal_stds), np.asarray(cal_crps),
        np.asarray(cal_p60), np.asarray(cal_p75), v1_ae, v1_crps,
    )

    oos["v2_final_mean"] = be["mean"]
    oos["v2_final_std"] = cal_stds
    oos["v2_final_crps"] = cal_crps
    oos["v2_final_p60"] = cal_p60
    oos["v2_final_p75"] = cal_p75
    oos["v2_final_tau"] = taus
    save_parquet_duckdb(oos, DATA_P2B / "sprint3_zoo_oos.parquet")

    print("=== FINAL TABULAR ZOO + v2 ENSEMBLES (83 Kalshi OOS, Zero Market Prices) ===")
    for k, v in sorted(zoo_metrics.items(), key=lambda kv: kv[1]["crps"]):
        print(
            f"  {k:34s} | r={v['r_pearson']:+.4f} | MAE={v['mae']:.2f} ({v['delta_mae_vs_v1']:+.2f}, t={v['t_mae_vs_v1']:+.2f}, p={v['p_mae_vs_v1']:.3f}) "
            f"| RMSE={v['rmse']:.2f} | CRPS={v['crps']:.2f} | AUC60={v['auc_60']:.3f} | F1_60={v['f1_60']:.3f} | AUC75={v['auc_75']:.3f}"
        )

    # Learning curves
    fcols_v2 = S2_WIN_COLS + CINEPHILE_COLS
    kalshi_mids = set(oos["movie_id"].unique())
    lcurves = compute_learning_curves(df3, fcols_v2, kalshi_mids)

    # Downstream Regime A (S3-Pure) impact check
    reg_a_v1 = eval_downstream_regime_a(oos, wh["snaps"], "v1_mean", "Regime A (v1 Base-Rate)")
    reg_a_s2c = eval_downstream_regime_a(oos, wh["snaps"], "s2c_mean", "Regime A (Sprint 2 S2-C)")
    reg_a_v2 = eval_downstream_regime_a(oos, wh["snaps"], "v2_final_mean", "Regime A (v2 Super-Stack)")

    print("\n=== DOWNSTREAM REGIME A (S3-PURE) IMPACT CHECK ===")
    for ra in (reg_a_v1, reg_a_s2c, reg_a_v2):
        kc = ra["kelly_clean_35_92"]
        ka = ra["kelly_all"]
        print(
            f"  {ra['label']:28s} | Brier={ra['brier_regime_a']:.5f} (BSS={ra['bss_point']:+.4f}, p={ra['bss_p_val']:.3f}) "
            f"| CRPS={ra['crps_regime_a']:.3f} (Skill={ra['crps_skill_point']:+.4f}, p={ra['crps_skill_p_val']:.3f})"
        )
        print(f"      All:   {ka}")
        print(f"      Clean: {kc}")

    # Cinephile univariate audit
    from scipy import stats as sp_stats
    oos_sub = df3[df3["movie_id"].isin(kalshi_mids)].dropna(subset=["final_rt_score"])
    cinephile_univ = {}
    for c in CINEPHILE_COLS:
        ra_v, pa_v = sp_stats.pearsonr(df3[c].fillna(0.0), df3["final_rt_score"].fillna(60.0))
        ro_v, po_v = sp_stats.pearsonr(oos_sub[c].fillna(0.0), oos_sub["final_rt_score"])
        cinephile_univ[c] = {"r_all": round(float(ra_v), 4), "p_all": round(float(pa_v), 4), "r_oos": round(float(ro_v), 4), "p_oos": round(float(po_v), 4)}

    payload = {
        "best_v2_ensemble": best_ens,
        "n_features_v2_num": len(fcols_v2),
        "n_features_v2_cat": len(CAT_COLUMNS),
        "cinephile_univariate": cinephile_univ,
        "zoo_metrics": zoo_metrics,
        "learning_curves": lcurves,
        "regime_a_v1": reg_a_v1,
        "regime_a_s2c": reg_a_s2c,
        "regime_a_v2": reg_a_v2,
    }
    (DATA_P2B / "sprint3_final_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved data/phase2b/sprint3_final_results.json cleanly!")


if __name__ == "__main__":
    main()
