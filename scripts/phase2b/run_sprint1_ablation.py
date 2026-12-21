"""Phase 2b — Sprint 1 Chronological OOS Ablation.

Tests strictly PIT Sprint 1 feature families and cohort weighting against
the v1 Zero-Market Base-Rate Benchmark (83 Kalshi OOS movies):
  - S1-0: v1 Baseline (32 num + 7 cat)
  - S1-A: v1 + Craft EB (DP, Editor, Composer, ProdCo, Craft Team EB)
  - S1-B: v1 + Frozen T-14d Wiki Production (delays, trouble, source prestige)
  - S1-C: v1 + Craft EB + Frozen T-14d Wiki Production
  - S1-D1..D3: Cohort Weighting & Recency Decay sweeps on S1-C (also weighting Ridge >=2016)
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "phase2b"))

import numpy as np
import pandas as pd
from scipy import stats

from eval_harness import (
    DATA_P2B,
    compute_eb_column_pit,
    eval_base_rate_v1_compatible,
    load_base_warehouse,
    read_parquet_duckdb,
    save_parquet_duckdb,
)
from rt_quant.features import FEATURE_COLUMNS, build_pit_features
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS

CRAFT_NUM_COLS = [
    "dp_eb_score",
    "dp_has_history",
    "editor_eb_score",
    "editor_has_history",
    "composer_eb_score",
    "composer_has_history",
    "prod_co_eb_score",
    "craft_team_eb_score",
    "craft_known_count",
]

WIKI_T14_NUM_COLS = [
    "t14_delay_count",
    "t14_was_delayed",
    "t14_moved_up",
    "t14_has_reshoots",
    "t14_has_churn",
    "t14_has_strike_impact",
    "t14_prod_trouble_score",
    "t14_is_literary_adapt",
    "t14_is_stage_adapt",
    "t14_is_biopic_true",
    "t14_is_comic_game_ip",
    "t14_has_prestige_pedigree",
    "t14_source_prestige_score",
    "t14_log_prod_bytes",
    "wd_has_based_on",
]


def build_sprint1_dataset() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly PIT Sprint 1 feature table + PIT audit stats."""
    wh = load_base_warehouse()
    feat_df = build_pit_features(wh["movies"], wh["pageviews"])

    wd = read_parquet_duckdb(DATA_P2B / "wikidata_craft.parquet")
    wk = read_parquet_duckdb(DATA_P2B / "wiki_t14_production.parquet")

    # Hard PIT check on wiki_t14_production
    ok_wk = wk[wk["t14_rev_ts"].notna()].copy()
    cutoff_str = ok_wk["cutoff_t14"].astype(str).str.slice(0, 10) + "T23:59:59Z"
    n_violations = int((ok_wk["t14_rev_ts"].astype(str) > cutoff_str).sum())
    assert n_violations == 0, f"PIT VIOLATION in wiki_t14_production: {n_violations} rows!"

    # Merge Wikidata craft
    wd_cols = [
        "movie_id",
        "cinematographer",
        "editor",
        "composer",
        "prod_company_wd",
        "wd_has_based_on",
    ]
    df = feat_df.merge(wd[wd_cols], on="movie_id", how="left")

    # Merge Frozen T-14d Wiki Production
    wk_cols = [
        "movie_id",
        "t14_wiki_bytes",
        "t14_prod_section_bytes",
        "t14_delay_count",
        "t14_was_delayed",
        "t14_moved_up",
        "t14_has_reshoots",
        "t14_has_churn",
        "t14_has_strike_impact",
        "t14_prod_trouble_score",
        "t14_is_literary_adapt",
        "t14_is_stage_adapt",
        "t14_is_biopic_true",
        "t14_is_comic_game_ip",
        "t14_has_prestige_pedigree",
        "t14_source_prestige_score",
        "t14_cinematographer",
        "t14_editor",
        "t14_composer",
    ]
    df = df.merge(wk[wk_cols], on="movie_id", how="left")

    # Prefer frozen T-14d infobox credits where non-Unknown, fallback to Wikidata
    def _coalesce_person(t14_col: str, wd_col: str) -> pd.Series:
        a = df[t14_col].fillna("Unknown").astype(str).str.strip()
        b = df[wd_col].fillna("Unknown").astype(str).str.strip()
        use_a = (a != "") & (a.str.lower() != "unknown") & (a.str.lower() != "nan")
        return pd.Series(np.where(use_a, a, b), index=df.index)

    df["dp_final"] = _coalesce_person("t14_cinematographer", "cinematographer")
    df["editor_final"] = _coalesce_person("t14_editor", "editor")
    df["composer_final"] = _coalesce_person("t14_composer", "composer")
    df["prod_co_final"] = df["prod_company_wd"].fillna("Unknown").astype(str).str.strip()

    # Strictly PIT expanding-window EB scores (same-day isolated)
    dp_eb = compute_eb_column_pit(df, "dp_final", m_strength=3.0, prefix="dp")
    ed_eb = compute_eb_column_pit(df, "editor_final", m_strength=3.0, prefix="editor")
    co_eb = compute_eb_column_pit(df, "composer_final", m_strength=3.0, prefix="composer")
    pc_eb = compute_eb_column_pit(df, "prod_co_final", m_strength=4.0, prefix="prod_co")

    df = df.merge(dp_eb, on="movie_id", how="left")
    df = df.merge(ed_eb, on="movie_id", how="left")
    df = df.merge(co_eb, on="movie_id", how="left")
    df = df.merge(pc_eb, on="movie_id", how="left")

    df["craft_team_eb_score"] = (df["dp_eb_score"] + df["editor_eb_score"] + df["composer_eb_score"]) / 3.0
    df["craft_known_count"] = df["dp_has_history"] + df["editor_has_history"] + df["composer_has_history"]

    # Clean numeric T-14d Wiki features (fill missing with 0 / log1p)
    df["t14_log_prod_bytes"] = np.log1p(df["t14_prod_section_bytes"].fillna(0.0).clip(lower=0.0))
    for c in WIKI_T14_NUM_COLS:
        if c != "t14_log_prod_bytes":
            df[c] = df[c].fillna(0.0).astype(float)

    audit = {
        "n_movies": int(len(df)),
        "t14_pit_violations": n_violations,
        "dp_known_pct": float((df["dp_final"] != "Unknown").mean()),
        "editor_known_pct": float((df["editor_final"] != "Unknown").mean()),
        "composer_known_pct": float((df["composer_final"] != "Unknown").mean()),
    }
    return df, wh["snaps"], audit


def make_weight_fn(halflife: float = 1095.0, kalshi_boost: float = 2.5, theatrical_boost: float = 1.6, floor: float = 0.20):
    """Strictly PIT exponential recency + theatrical importance weighting."""
    def _w(df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        w = np.ones(n, dtype=float)
        if "release_date" in df.columns:
            dts = pd.to_datetime(df["release_date"], errors="coerce")
            if dts.notna().any():
                days_ago = (dts.max() - dts).dt.days.fillna(halflife).clip(lower=0.0).to_numpy(dtype=float)
                decay = np.exp(-math.log(2.0) * days_ago / max(halflife, 30.0))
                w *= floor + (1.0 - floor) * decay
        src = df["source"].fillna("").astype(str).str.lower().to_numpy() if "source" in df.columns else np.full(n, "")
        is_kalshi = np.array(["kalshi" in s for s in src], dtype=bool)
        w[is_kalshi] *= kalshi_boost

        # Theatrical importance proxy using strictly pre-release observables:
        # budget known, strong pre-release wiki footprint, franchise/studio presence
        has_bud = df["has_budget"].fillna(0.0).to_numpy(dtype=float) if "has_budget" in df.columns else np.zeros(n)
        wk_bytes = df["log_wiki_bytes_pre"].fillna(0.0).to_numpy(dtype=float) if "log_wiki_bytes_pre" in df.columns else np.zeros(n)
        wk_views = df["log_wiki_views_7d"].fillna(0.0).to_numpy(dtype=float) if "log_wiki_views_7d" in df.columns else np.zeros(n)
        is_theatrical = (has_bud > 0.5) | (wk_bytes > 9.0) | (wk_views > 7.5)
        w[is_theatrical & (~is_kalshi)] *= theatrical_boost
        return w / np.mean(w)
    return _w


def _run_one_config(cfg: dict[str, Any]) -> tuple[str, dict[str, Any], pd.DataFrame]:
    df = read_parquet_duckdb(DATA_P2B / "sprint1_features.parquet")
    wh = load_base_warehouse()
    wfn = make_weight_fn(**cfg["weight_params"]) if cfg.get("weight_params") else None
    summary, res_df = eval_base_rate_v1_compatible(
        df,
        wh["snaps"],
        feature_cols=cfg["feature_cols"],
        cat_cols=cfg.get("cat_cols", CAT_COLUMNS),
        weight_fn=wfn,
        min_train_year=cfg.get("min_train_year", "2016-01-01"),
        ridge_min_year=cfg.get("ridge_min_year", None),
        cat_weight=cfg.get("cat_weight", 0.60),
    )
    return cfg["name"], summary, res_df


def paired_t_vs_v1(res_df: pd.DataFrame, v1_df: pd.DataFrame) -> dict[str, float]:
    m = res_df.merge(v1_df[["movie_id", "ens_mean", "ens_crps"]], on="movie_id", suffixes=("", "_v1"))
    ae_new = np.abs(m["ens_mean"] - m["actual_score"])
    ae_v1 = np.abs(m["ens_mean_v1"] - m["actual_score"])
    diff_ae = ae_new - ae_v1  # negative = improvement
    t_ae, p_ae = stats.ttest_rel(ae_new, ae_v1)

    diff_crps = m["ens_crps"] - m["ens_crps_v1"]
    t_crps, p_crps = stats.ttest_rel(m["ens_crps"], m["ens_crps_v1"])
    return {
        "delta_mae": float(diff_ae.mean()),
        "t_mae": float(t_ae),
        "p_mae": float(p_ae),
        "delta_crps": float(diff_crps.mean()),
        "t_crps": float(t_crps),
        "p_crps": float(p_crps),
    }


def main() -> None:
    df, snaps, audit = build_sprint1_dataset()
    save_parquet_duckdb(df, DATA_P2B / "sprint1_features.parquet")
    print("Sprint 1 PIT audit:", json.dumps(audit, indent=2))

    configs = [
        {
            "name": "S1-0_v1_baseline",
            "feature_cols": list(FEATURE_COLUMNS),
            "cat_cols": list(CAT_COLUMNS),
        },
        {
            "name": "S1-A_craft_eb",
            "feature_cols": list(FEATURE_COLUMNS) + CRAFT_NUM_COLS,
            "cat_cols": list(CAT_COLUMNS),
        },
        {
            "name": "S1-B_wiki_t14",
            "feature_cols": list(FEATURE_COLUMNS) + WIKI_T14_NUM_COLS,
            "cat_cols": list(CAT_COLUMNS),
        },
        {
            "name": "S1-C_craft_plus_wiki_t14",
            "feature_cols": list(FEATURE_COLUMNS) + CRAFT_NUM_COLS + WIKI_T14_NUM_COLS,
            "cat_cols": list(CAT_COLUMNS),
        },
        {
            "name": "S1-D1_weighted_hl1095_ridge2016",
            "feature_cols": list(FEATURE_COLUMNS) + CRAFT_NUM_COLS + WIKI_T14_NUM_COLS,
            "cat_cols": list(CAT_COLUMNS),
            "ridge_min_year": "2016-01-01",
            "weight_params": {"halflife": 1095.0, "kalshi_boost": 2.5, "theatrical_boost": 1.6, "floor": 0.20},
        },
        {
            "name": "S1-D2_weighted_hl730_ridge2016",
            "feature_cols": list(FEATURE_COLUMNS) + CRAFT_NUM_COLS + WIKI_T14_NUM_COLS,
            "cat_cols": list(CAT_COLUMNS),
            "ridge_min_year": "2016-01-01",
            "weight_params": {"halflife": 730.0, "kalshi_boost": 3.0, "theatrical_boost": 1.8, "floor": 0.15},
        },
    ]

    results: dict[str, dict[str, Any]] = {}
    dfs: dict[str, pd.DataFrame] = {}

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_one_config, c): c["name"] for c in configs}
        for fut in as_completed(futs):
            name, summary, res_df = fut.result()
            results[name] = summary
            dfs[name] = res_df
            e = summary["ensemble"]
            print(f"[DONE] {name:32s} | r={e['corr']:+.4f} | MAE={e['mae']:.2f} | RMSE={e['rmse']:.2f} | CRPS={e['crps']:.2f} | Bias={e['bias']:+.2f}")

    v1_df = dfs["S1-0_v1_baseline"]
    print("\n=== SPRINT 1 CHRONOLOGICAL OOS ABLATION TABLE (83 Kalshi OOS) ===")
    out_summary = {"audit": audit, "configs": {}}
    for c in configs:
        name = c["name"]
        s = results[name]
        e = s["ensemble"]
        pt = paired_t_vs_v1(dfs[name], v1_df) if name != "S1-0_v1_baseline" else {"delta_mae": 0.0, "t_mae": 0.0, "p_mae": 1.0, "delta_crps": 0.0, "t_crps": 0.0, "p_crps": 1.0}
        out_summary["configs"][name] = {"summary": s, "paired_vs_v1": pt}
        print(
            f"{name:32s} | r={e['corr']:+.4f} | MAE={e['mae']:.2f} ({pt['delta_mae']:+.2f}, t={pt['t_mae']:+.2f}) "
            f"| RMSE={e['rmse']:.2f} | CRPS={e['crps']:.2f} ({pt['delta_crps']:+.2f}, t={pt['t_crps']:+.2f}) | Bias={e['bias']:+.2f}"
        )

    (DATA_P2B / "sprint1_ablation_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    # Save best Sprint 1 OOS predictions for downstream tracking
    best_name = min(out_summary["configs"].keys(), key=lambda k: out_summary["configs"][k]["summary"]["ensemble"]["crps"])
    save_parquet_duckdb(dfs[best_name], DATA_P2B / "sprint1_best_oos.parquet")
    print(f"\nBest Sprint 1 config by CRPS: {best_name}")


if __name__ == "__main__":
    main()
