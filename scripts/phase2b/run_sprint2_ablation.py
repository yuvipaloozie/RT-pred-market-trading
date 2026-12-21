"""Phase 2b — Sprint 2 Chronological OOS Ablation (PIT Reddit r/movies + YouTube Trailer NLP).

Strictly builds on Sprint 1 winner (`S1-C`: Craft EB + Frozen T-14d Wiki Production)
and evaluates Sprint 2 crowd/trailer NLP features with:
  - Hard PIT timestamp verification on both Reddit (`created_utc < release_date - 7d`)
    and YouTube (`publish_date <= release_date - 7d`)
  - Neutral PIT mean imputation (preventing missingness-era selection bias)
  - Strictly chronological expanding-window TF-IDF + TruncatedSVD (6 components)
    fit ONLY on `release_date < rel_date` inside each fold!
  - Compact shrunk Crowd-NLP residual overlay test (`S2-D`).
"""

from __future__ import annotations

import json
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
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from eval_harness import (
    DATA_P2B,
    eval_base_rate_v1_compatible,
    load_base_warehouse,
    read_parquet_duckdb,
    save_parquet_duckdb,
    summarize_predictions,
)
from rt_quant.features import FEATURE_COLUMNS
from rt_quant.models import beta_from_mean_std
from rt_quant.models.gradient_boosted_priors import CAT_COLUMNS
from run_sprint1_ablation import CRAFT_NUM_COLS, WIKI_T14_NUM_COLS, paired_t_vs_v1

S1_WIN_COLS = list(FEATURE_COLUMNS) + CRAFT_NUM_COLS + WIKI_T14_NUM_COLS

REDDIT_STRUCT_COLS = [
    "reddit_upvote_ratio_pit",
    "reddit_log_score_pit",
    "reddit_log_comments_pit",
    "reddit_net_sentiment_pit",
    "reddit_cgi_skepticism_pit",
    "reddit_writing_skepticism_pit",
    "reddit_director_hype_pit",
]

YT_STRUCT_COLS = [
    "yt_cliche_rate_pit",
    "yt_unique_word_ratio_pit",
    "yt_words_per_sec_pit",
    "yt_exclaim_rate_pit",
    "yt_question_rate_pit",
]

SVD_COLS = [f"crowd_svd_{i}" for i in range(6)]


def build_sprint2_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    df = read_parquet_duckdb(DATA_P2B / "sprint1_features.parquet")
    rd = read_parquet_duckdb(DATA_P2B / "reddit_trailers_pit.parquet")
    yt = read_parquet_duckdb(DATA_P2B / "youtube_transcripts_pit.parquet")

    # Hard PIT verification
    rd_valid = rd[rd["reddit_created_utc"].notna()].copy()
    rd_viol = int((rd_valid["reddit_created_utc"] >= rd_valid["cutoff_t7_utc"]).sum())
    assert rd_viol == 0, f"Reddit PIT violation: {rd_viol}"

    yt_valid = yt[yt["publish_date"].notna()].copy()
    yt_cut = (pd.to_datetime(yt_valid["release_date"]) - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    yt_viol = int((yt_valid["publish_date"].astype(str).str.slice(0, 10) > yt_cut).sum())
    assert yt_viol == 0, f"YouTube PIT violation: {yt_viol}"

    # Merge Reddit
    rd_keep = [
        "movie_id",
        "reddit_score",
        "reddit_upvote_ratio",
        "reddit_num_comments",
        "reddit_n_pit_comments",
        "reddit_comments_text",
        "reddit_sent_pos_rate",
        "reddit_sent_neg_rate",
        "reddit_net_sentiment",
        "reddit_cgi_skepticism",
        "reddit_writing_skepticism",
        "reddit_director_hype",
        "reddit_lead_days",
    ]
    df = df.merge(rd[rd_keep], on="movie_id", how="left")

    # Merge YouTube transcripts
    yt_keep = [
        "movie_id",
        "yt_transcript_text",
        "yt_word_count",
        "yt_words_per_sec",
        "yt_cliche_count",
        "yt_cliche_rate",
        "yt_exclaim_rate",
        "yt_question_rate",
        "yt_unique_word_ratio",
    ]
    df = df.merge(yt[yt_keep], on="movie_id", how="left")

    # Construct raw derived columns BEFORE neutral PIT imputation
    df["reddit_log_score_raw"] = np.where(df["reddit_score"].notna(), np.log1p(df["reddit_score"].fillna(0.0).clip(lower=0.0)), np.nan)
    df["reddit_log_comments_raw"] = np.where(df["reddit_num_comments"].notna(), np.log1p(df["reddit_num_comments"].fillna(0.0).clip(lower=0.0)), np.nan)

    # Strictly chronological expanding-window neutral imputation (missing rows get running mean strictly < rel_date)
    df = df.sort_values(["release_date", "movie_id"]).reset_index(drop=True)
    raw_to_pit = {
        "reddit_upvote_ratio": ("reddit_upvote_ratio_pit", 0.78),
        "reddit_log_score_raw": ("reddit_log_score_pit", 5.5),
        "reddit_log_comments_raw": ("reddit_log_comments_pit", 4.5),
        "reddit_net_sentiment": ("reddit_net_sentiment_pit", 0.03),
        "reddit_cgi_skepticism": ("reddit_cgi_skepticism_pit", 0.01),
        "reddit_writing_skepticism": ("reddit_writing_skepticism_pit", 0.025),
        "reddit_director_hype": ("reddit_director_hype_pit", 0.04),
        "yt_cliche_rate": ("yt_cliche_rate_pit", 0.10),
        "yt_unique_word_ratio": ("yt_unique_word_ratio_pit", 0.62),
        "yt_words_per_sec": ("yt_words_per_sec_pit", 1.48),
        "yt_exclaim_rate": ("yt_exclaim_rate_pit", 1.70),
        "yt_question_rate": ("yt_question_rate_pit", 2.60),
    }
    for raw_c, (pit_c, fallback) in raw_to_pit.items():
        vals = df[raw_c].to_numpy(dtype=float)
        out = np.empty(len(df), dtype=float)
        run_sum, run_cnt = 0.0, 0
        for _, grp in df.groupby("release_date", sort=True):
            idxs = grp.index.to_numpy()
            mean_so_far = (run_sum / run_cnt) if run_cnt >= 5 else fallback
            for i in idxs:
                out[i] = vals[i] if np.isfinite(vals[i]) else mean_so_far
            for i in idxs:
                if np.isfinite(vals[i]):
                    run_sum += vals[i]
                    run_cnt += 1
        df[pit_c] = out

    # Compute strictly expanding-window PIT SVD (6 components) on combined Reddit comments + YT transcript
    combined_text = (
        df["reddit_comments_text"].fillna("").astype(str)
        + " "
        + df["yt_transcript_text"].fillna("").astype(str)
    ).str.strip()
    df["crowd_combined_text"] = combined_text

    # Pre-compute PIT SVD strictly for each unique release_date >= 2023-01-01 using only docs with release_date < d
    svd_mat = np.zeros((len(df), 6), dtype=float)
    has_text = (combined_text.str.len() >= 40).to_numpy()
    dates = df["release_date"].astype(str).to_numpy()
    unique_dates = sorted(set(dates))

    # Fit SVD periodically (every 15 days) strictly on historical text < date for speed & stability
    last_fit_n = -1
    vec = None
    svd = None
    for d in unique_dates:
        row_mask = dates == d
        hist_mask = (dates < d) & has_text
        n_hist = int(hist_mask.sum())
        if n_hist >= 25 and (vec is None or n_hist - last_fit_n >= 10):
            vec = TfidfVectorizer(max_features=1200, stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            X_hist = vec.fit_transform(combined_text[hist_mask])
            n_comp = min(6, X_hist.shape[1] - 1, X_hist.shape[0] - 1)
            if n_comp >= 2:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                svd.fit(X_hist)
                last_fit_n = n_hist
        if vec is not None and svd is not None:
            cur_idxs = np.where(row_mask & has_text)[0]
            if len(cur_idxs) > 0:
                X_cur = vec.transform(combined_text.iloc[cur_idxs])
                Z = svd.transform(X_cur)
                svd_mat[cur_idxs, : Z.shape[1]] = Z

    for i in range(6):
        df[f"crowd_svd_{i}"] = svd_mat[:, i]

    # Univariate signal audit on covered movies & Kalshi OOS
    wh = load_base_warehouse()
    oos_ids = set(wh["oos_v1"]["movie_id"])
    oos_df = df[df["movie_id"].isin(oos_ids)].copy()

    univariate = {}
    for raw_c in list(raw_to_pit.keys()):
        sub_all = df[[raw_c, "final_rt_score"]].dropna()
        sub_oos = oos_df[[raw_c, "final_rt_score"]].dropna()
        r_all, p_all = stats.pearsonr(sub_all[raw_c], sub_all["final_rt_score"]) if len(sub_all) >= 10 else (0.0, 1.0)
        r_oos, p_oos = stats.pearsonr(sub_oos[raw_c], sub_oos["final_rt_score"]) if len(sub_oos) >= 10 else (0.0, 1.0)
        univariate[raw_c] = {
            "n_all": int(len(sub_all)),
            "r_all": round(float(r_all), 4),
            "p_all": round(float(p_all), 4),
            "n_oos": int(len(sub_oos)),
            "r_oos": round(float(r_oos), 4),
            "p_oos": round(float(p_oos), 4),
        }

    audit = {
        "reddit_pit_violations": rd_viol,
        "yt_pit_violations": yt_viol,
        "reddit_oos_matched": int(oos_df["reddit_score"].notna().sum()),
        "yt_oos_matched": int(oos_df["yt_word_count"].notna().sum()),
        "univariate_signals": univariate,
    }
    return df, audit


def _run_cfg(cfg: dict[str, Any]) -> tuple[str, dict[str, Any], pd.DataFrame]:
    df = read_parquet_duckdb(DATA_P2B / "sprint2_features.parquet")
    wh = load_base_warehouse()
    summary, res_df = eval_base_rate_v1_compatible(
        df,
        wh["snaps"],
        feature_cols=cfg["feature_cols"],
        cat_cols=list(CAT_COLUMNS),
    )
    return cfg["name"], summary, res_df


def run_shrunk_crowd_residual_overlay(df: pd.DataFrame, s1_oos: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Strictly PIT shrunk residual overlay: learns how Reddit upvote_ratio / sentiment /
    skepticism & YT lexical diversity move RT residuals strictly on covered prior films."""
    crowd_cols = [
        "reddit_upvote_ratio_pit",
        "reddit_net_sentiment_pit",
        "reddit_cgi_skepticism_pit",
        "reddit_writing_skepticism_pit",
        "reddit_director_hype_pit",
        "yt_cliche_rate_pit",
        "yt_unique_word_ratio_pit",
    ]
    # Merge S1 predictions onto df for OOS rows, and use historical covered rows for training
    covered = df[(df["reddit_score"].notna() | df["yt_word_count"].notna()) & df["final_rt_score"].notna()].copy()
    # Simple baseline proxy for non-OOS covered movies: average of director/studio/genre/craft EB
    covered["base_proxy"] = (
        0.35 * covered["director_eb_score"]
        + 0.25 * covered["studio_eb_score"]
        + 0.20 * covered["craft_team_eb_score"]
        + 0.20 * covered["genre_eb_score"]
    )
    covered["resid_proxy"] = covered["final_rt_score"] - covered["base_proxy"]

    out = s1_oos.copy().merge(df[["movie_id", "reddit_score", "yt_word_count"] + crowd_cols], on="movie_id", how="left")
    new_means = []
    new_crps = []
    for _, row in out.iterrows():
        rel_date = str(row["release_date"])
        has_crowd = pd.notna(row["reddit_score"]) or pd.notna(row["yt_word_count"])
        hist = covered[covered["release_date"] < rel_date]
        delta = 0.0
        if has_crowd and len(hist) >= 30:
            X_tr = hist[crowd_cols].to_numpy(dtype=float)
            y_tr = hist["resid_proxy"].to_numpy(dtype=float)
            sc = StandardScaler()
            X_tr_s = np.clip(sc.fit_transform(X_tr), -3.0, 3.0)
            mdl = Ridge(alpha=150.0)  # strong shrinkage to prevent overfitting
            mdl.fit(X_tr_s, y_tr)
            x_te = np.clip(sc.transform(row[crowd_cols].to_numpy(dtype=float).reshape(1, -1)), -3.0, 3.0)
            raw_delta = float(mdl.predict(x_te)[0])
            shrink = len(hist) / (len(hist) + 80.0)
            delta = float(np.clip(raw_delta * shrink, -8.0, 8.0))
        mu = float(np.clip(row["ens_mean"] + delta, 4.0, 96.0))
        dist = beta_from_mean_std(mu, float(row["ens_std"]))
        new_means.append(mu)
        new_crps.append(dist.crps(float(row["actual_score"])))

    out["ens_mean"] = new_means
    out["ens_crps"] = new_crps
    return {"ensemble": summarize_predictions(out, "ens_mean", "ens_crps")}, out


def main() -> None:
    df, audit = build_sprint2_dataset()
    # Drop huge raw text columns when saving modeling parquet (keep clean numeric features)
    save_cols = [c for c in df.columns if c not in ("reddit_comments_text", "yt_transcript_text", "crowd_combined_text")]
    save_parquet_duckdb(df[save_cols], DATA_P2B / "sprint2_features.parquet")

    print("=== SPRINT 2 PIT AUDIT & UNIVARIATE SIGNALS ===")
    print(f"PIT Violations: Reddit={audit['reddit_pit_violations']}, YouTube={audit['yt_pit_violations']}")
    print(f"OOS Coverage: Reddit={audit['reddit_oos_matched']}/83, YouTube={audit['yt_oos_matched']}/83")
    for k, v in audit["univariate_signals"].items():
        print(f"  {k:28s} | All (n={v['n_all']:3d}): r={v['r_all']:+.4f} (p={v['p_all']:.3f}) | OOS (n={v['n_oos']:2d}): r={v['r_oos']:+.4f} (p={v['p_oos']:.3f})")

    configs = [
        {"name": "S2-A_s1_plus_reddit_struct", "feature_cols": S1_WIN_COLS + REDDIT_STRUCT_COLS},
        {"name": "S2-B_s1_plus_yt_struct", "feature_cols": S1_WIN_COLS + YT_STRUCT_COLS},
        {"name": "S2-C_s1_plus_all_crowd_svd", "feature_cols": S1_WIN_COLS + REDDIT_STRUCT_COLS + YT_STRUCT_COLS + SVD_COLS},
    ]

    results: dict[str, dict[str, Any]] = {}
    dfs: dict[str, pd.DataFrame] = {}

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_run_cfg, c): c["name"] for c in configs}
        for fut in as_completed(futs):
            name, summary, res_df = fut.result()
            results[name] = summary
            dfs[name] = res_df
            e = summary["ensemble"]
            print(f"[DONE] {name:30s} | r={e['corr']:+.4f} | MAE={e['mae']:.2f} | RMSE={e['rmse']:.2f} | CRPS={e['crps']:.2f} | Bias={e['bias']:+.2f}", flush=True)

    # Also test S2-D shrunk crowd residual overlay on top of S1-C
    s1_oos = read_parquet_duckdb(DATA_P2B / "sprint1_best_oos.parquet")
    s2d_sum, s2d_df = run_shrunk_crowd_residual_overlay(df, s1_oos)
    results["S2-D_s1_plus_shrunk_crowd_resid"] = s2d_sum
    dfs["S2-D_s1_plus_shrunk_crowd_resid"] = s2d_df

    # Compare all against Sprint 1 winner AND v1 baseline
    wh = load_base_warehouse()
    v1_df = wh["oos_v1"][["movie_id", "actual_score", "ens_prior_mean", "crps_ensemble"]].rename(
        columns={"ens_prior_mean": "ens_mean", "crps_ensemble": "ens_crps"}
    )

    print("\n=== SPRINT 2 CHRONOLOGICAL OOS ABLATION TABLE (83 Kalshi OOS) ===")
    out_summary = {"audit": audit, "configs": {}}
    all_names = [c["name"] for c in configs] + ["S2-D_s1_plus_shrunk_crowd_resid"]
    for name in all_names:
        s = results[name]
        e = s["ensemble"]
        pt_v1 = paired_t_vs_v1(dfs[name], v1_df)
        pt_s1 = paired_t_vs_v1(dfs[name], s1_oos)
        out_summary["configs"][name] = {"summary": s, "paired_vs_v1": pt_v1, "paired_vs_s1": pt_s1}
        print(
            f"{name:32s} | r={e['corr']:+.4f} | MAE={e['mae']:.2f} (vs v1: {pt_v1['delta_mae']:+.2f}, t={pt_v1['t_mae']:+.2f}; vs S1: {pt_s1['delta_mae']:+.2f}) "
            f"| RMSE={e['rmse']:.2f} | CRPS={e['crps']:.2f} (vs S1: {pt_s1['delta_crps']:+.2f}) | Bias={e['bias']:+.2f}"
        )

    (DATA_P2B / "sprint2_ablation_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    best_name = min(all_names, key=lambda k: results[k]["ensemble"]["crps"])
    save_parquet_duckdb(dfs[best_name], DATA_P2B / "sprint2_best_oos.parquet")
    print(f"\nBest Sprint 2 config by CRPS: {best_name}")


if __name__ == "__main__":
    main()
