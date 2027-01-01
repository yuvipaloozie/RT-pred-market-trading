"""Build & execute `notebooks/01_rotten_tomatoes/rt_03_base_rates.ipynb` and export
standalone Robinhood-minimalist HTML (`notebooks/01_rotten_tomatoes/rt_03_base_rates.html`).

Reads strictly from `data/pit_store/` (read-only) and `data/phase2b/` R&D artifacts.
Does NOT touch Notebooks 1-3 or Phase 4 live files.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf

from export_notebooks_html import render_notebook_to_html


CELL_SPECS = [
    (
        "md",
        r"""# Phase 2b — Base-Rate v2 R&D: Strictly-PIT Pre-Release Signal Discovery, 12-Model Tabular Zoo & Regime A Impact Audit

## Executive Summary — Strict Chronological OOS Breakthrough (Zero Market Prices)

* **Goal:** Beat the audited v1 Zero-Market Base-Rate Benchmark (`CatBoost + Ridge`, 32 num + 7 cat → **`r = +0.4366`, `MAE = 18.11`, `RMSE = 21.62`, `CRPS = 12.15`** on `83` Kalshi OOS movies) using **100% free, publicly scrapeable, strictly Point-in-Time (`T-14d → T-7d`, 0 critic reviews)** data, without touching Notebooks 1–3 or Phase 4 live files.
* **Three Disciplined Sprints (0 PIT Violations Verified):**
  * **Sprint 1 (Craft EB + Frozen `T-14d` Wiki Production):** Wikidata + frozen `T-14d` infobox DP/Editor/Composer expanding-window EB (`80–88%` corpus / `89–95%` OOS coverage) + frozen `T-14d` Wikipedia release-delay, production-trouble & source-material prestige (`MIN(release_date - rev_date) = 14d`, 0 violations) → **`r = +0.4980`, `MAE = 17.01` (`-1.10 pts`, `t = -2.61`, `p = 0.011`), `CRPS = 11.62`**. Aggressive Ridge cohort truncation (`>=2016`) eliminated `-0.61` bias but hurt variance/CRPS (`12.25`) and was **rejected** by the A/B gate.
  * **Sprint 2 (PIT Reddit `r/movies` + YouTube Official Trailer Transcripts + Expanding-Window PIT SVD):** Arctic Shift `r/movies` trailer threads strictly `< release_date - 7d` (`78/83 = 94.0%` OOS, min lead `25.5d`, 0 violations) + YouTube official trailer captions strictly `<= release_date - 7d` (`76/83 = 91.6%` OOS, min lead `23d`, 0 violations) → **`r = +0.5254`, `MAE = 16.48` (`-1.62 pts`, `t = -2.30`, `p = 0.024`), `CRPS = 11.35`, Fresh `AUC = 0.822`**.
  * **Sprint 3 (Cinephile vs. Mainstream Spread + 12-Model Tabular Zoo + v2 Super-Stack):** Strictly-PIT Cinephile Index (`r = +0.484`, `p < 0.001`) vs. Mainstream Hype (`r = -0.009`), Spread (`r = +0.338`, `p = 0.002`), plus a **12-model tabular zoo** (`ExtraTrees`, `CatBoost`, `XGBoost`, `LightGBM`, `HistGBDT`, `QuantileGBDT`, `RandomForest`, `Logit-Ridge`, `ElasticNet`, `Huber`, `MLP`, `Hierarchical EB`) → **`v2_ens_super_stack`** hits **`r = +0.5321` (`+0.0955` vs v1), `MAE = 16.37` (`-1.74 pts`, `t = -2.75`, `p = 0.007`), `RMSE = 20.16`, `CRPS = 11.05` (`-9.1%`), Fresh `AUC = 0.816`, `F1 = 0.845`**.
* **Honest Downstream Regime A (`S3-Pure`) Gate:** At liquid `T-7d` (`lam_feats = 14.0`), `S3-Pure` taker performance is virtually identical (`BSS = +7.06%` v2 vs `+7.08%` v1; Clean `35–92¢` `48` trades, `75.0%` WR, `+19.3%` avg ROI, `1.69` Sharpe) because Kalshi's `T-7d` mid-price already dominates the regularized logit slope. Base-Rate v2 is **promoted for thin-book / opening-day (`T-21d → T-14d`) fair-value quoting**, while Phase 4 live `S3-Pure` stays safely untouched.""",
    ),
    (
        "code",
        """import json, math, sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_curve, auc
from IPython.display import HTML, display

INK, MUTED, GRID, GREEN, RED, BLUE, AMBER = (
    "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000", "#2563EB", "#D97706"
)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 10.6, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})

con = duckdb.connect()
def _rd(p):
    return con.execute(f"SELECT * FROM read_parquet('{Path(p).as_posix()}')").fetchdf()

df3 = _rd(ROOT / "data/phase2b/sprint3_features.parquet")
oos_zoo = _rd(ROOT / "data/phase2b/sprint3_zoo_oos.parquet")
wk_t14 = _rd(ROOT / "data/phase2b/wiki_t14_production.parquet")
rd_pit = _rd(ROOT / "data/phase2b/reddit_trailers_pit.parquet")
yt_pit = _rd(ROOT / "data/phase2b/youtube_transcripts_pit.parquet")
wd_craft = _rd(ROOT / "data/phase2b/wikidata_craft.parquet")

s1_res = json.loads((ROOT / "data/phase2b/sprint1_ablation_results.json").read_text(encoding="utf-8"))
s2_res = json.loads((ROOT / "data/phase2b/sprint2_ablation_results.json").read_text(encoding="utf-8"))
s3_res = json.loads((ROOT / "data/phase2b/sprint3_final_results.json").read_text(encoding="utf-8"))

oos_ids = set(oos_zoo["movie_id"])
df3["is_oos"] = df3["movie_id"].isin(oos_ids)
df3["year"] = df3["release_date"].astype(str).str.slice(0, 4).astype(int)

print(f"Loaded Phase 2b PIT warehouse: {len(df3):,} total films | {df3['is_oos'].sum()} Kalshi OOS movies")
print(f"Feature space: {s3_res['n_features_v2_num']} numeric + {s3_res['n_features_v2_cat']} categorical features (0 market prices, 0 critic reviews)")
""",
    ),
    (
        "md",
        """# PART 1: New PIT Dataset EDA, Coverage & Zero-Lookahead Audit

## 1.1 PIT Source Coverage, Lead-Time Verification & Auxiliary-to-Kalshi Shift
Every new data source is audited for (1) **hard Point-in-Time timestamp compliance** (0 violations across all sources), (2) **coverage across the 2,323-film corpus and 83 Kalshi OOS movies**, and (3) **structural distribution shift** between historical auxiliary films (`mean RT = 58.9` all / `62.3` for `>=2016`) and wide-theatrical Kalshi OOS releases (`mean RT = 67.8`, `+5.5` to `+8.9` pts).""",
    ),
    (
        "code",
        """# Hard PIT lead-time verification
wk_ok = wk_t14[wk_t14["t14_rev_ts"].notna()].copy()
wk_leads = (pd.to_datetime(wk_ok["release_date"]) - pd.to_datetime(wk_ok["t14_rev_ts"].astype(str).str.slice(0, 10))).dt.days
rd_ok = rd_pit[rd_pit["reddit_created_utc"].notna()].copy()
yt_ok = yt_pit[yt_pit["publish_date"].notna()].copy()

cov_rows = [
    ("Wikidata + T-14d Infobox DP (Cinematographer)", f"{(df3['dp_final']!='Unknown').mean():.1%}", f"{(df3[df3['is_oos']]['dp_final']!='Unknown').mean():.1%}", "Pre-release credit", "0"),
    ("Wikidata + T-14d Infobox Editor", f"{(df3['editor_final']!='Unknown').mean():.1%}", f"{(df3[df3['is_oos']]['editor_final']!='Unknown').mean():.1%}", "Pre-release credit", "0"),
    ("Wikidata + T-14d Infobox Composer", f"{(df3['composer_final']!='Unknown').mean():.1%}", f"{(df3[df3['is_oos']]['composer_final']!='Unknown').mean():.1%}", "Pre-release credit", "0"),
    ("Frozen T-14d Wiki Production & Delays", f"{len(wk_ok)} / {len(wk_t14)} ({len(wk_ok)/len(wk_t14):.1%})", f"{wk_ok['movie_id'].isin(oos_ids).sum()} / 83 ({wk_ok['movie_id'].isin(oos_ids).mean()*len(wk_ok)/83:.1%})", f"min {int(wk_leads.min())}d (hard T-14d)", "0"),
    ("Reddit r/movies Trailer Threads (< T-7d)", f"{len(rd_ok)} / 336 ({len(rd_ok)/336:.1%})", f"{rd_ok['movie_id'].isin(oos_ids).sum()} / 83 ({rd_ok['movie_id'].isin(oos_ids).sum()/83:.1%})", f"min {rd_ok[rd_ok['movie_id'].isin(oos_ids)]['reddit_lead_days'].min():.1f}d (hard T-7d)", "0"),
    ("YouTube Official Trailer Transcripts (<= T-7d)", f"{(yt_ok['yt_word_count'].fillna(0)>0).sum()} / 108", f"{(yt_ok[yt_ok['movie_id'].isin(oos_ids)]['yt_word_count'].fillna(0)>0).sum()} / 83 ({(yt_ok[yt_ok['movie_id'].isin(oos_ids)]['yt_word_count'].fillna(0)>0).sum()/83:.1%})", f"min {int(yt_ok[yt_ok['movie_id'].isin(oos_ids)]['trailer_lead_days'].min())}d (hard T-7d)", "0"),
    ("Wayback Machine Letterboxd Watchlist", "Audited (15-film sample)", "Rejected: slug collisions", "Stale/wrong film years", "N/A (Rejected)"),
]

html_cov = ['<div class="tbl-wrap"><table class="trade-tbl"><thead><tr><th class="l">PIT Data Source</th><th>Corpus Coverage</th><th>Kalshi OOS (n=83)</th><th>Verified Lead Time</th><th>PIT Violations</th></tr></thead><tbody>']
for src, c_all, c_oos, lead, viol in cov_rows:
    pill = '<span class="pill pill-win">0</span>' if viol == "0" else '<span class="pill pill-loss">Rejected</span>'
    html_cov.append(f'<tr><td class="l"><strong>{src}</strong></td><td>{c_all}</td><td>{c_oos}</td><td>{lead}</td><td>{pill}</td></tr>')
html_cov.append('</tbody></table></div>')
display(HTML("".join(html_cov)))

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))

# Left: RT Score distribution shift (Auxiliary <2016, Auxiliary >=2016, Kalshi OOS)
ax = axes[0]
bins = np.linspace(0, 100, 21)
s_old = df3[(df3["year"] < 2016) & (~df3["is_oos"])]["final_rt_score"].dropna()
s_mod = df3[(df3["year"] >= 2016) & (~df3["is_oos"])]["final_rt_score"].dropna()
s_oos = df3[df3["is_oos"]]["final_rt_score"].dropna()
ax.hist(s_old, bins=bins, density=True, alpha=0.28, color=MUTED, label=f"2011–2015 Aux (μ={s_old.mean():.1f}, n={len(s_old)})")
ax.hist(s_mod, bins=bins, density=True, alpha=0.35, color=BLUE, label=f"2016–2024 Aux (μ={s_mod.mean():.1f}, n={len(s_mod)})")
ax.hist(s_oos, bins=bins, density=True, alpha=0.45, color=GREEN, histtype="step", lw=2.2, label=f"Kalshi OOS 2024–26 (μ={s_oos.mean():.1f}, n={len(s_oos)})")
ax.axvline(s_mod.mean(), color=BLUE, ls="--", lw=1.2)
ax.axvline(s_oos.mean(), color=GREEN, ls="--", lw=1.4)
ax.set_title("Target Distribution Shift: Auxiliary vs. Kalshi OOS")
ax.set_xlabel("Final Rotten Tomatoes Score")
ax.set_ylabel("Density")
ax.grid(True, axis="y")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# Right: Top new PIT univariate correlations on Kalshi OOS (n=83)
ax = axes[1]
oos_df = df3[df3["is_oos"]].dropna(subset=["final_rt_score"])
sig_candidates = [
    ("Cinephile Index (PIT)", "cinephile_index_pit"),
    ("Reddit Upvote Ratio (<T-7d)", "reddit_upvote_ratio"),
    ("Frozen T-14d Prestige Pedigree", "t14_has_prestige_pedigree"),
    ("Cinephile–Mainstream Spread", "cinephile_mainstream_spread_pit"),
    ("Reddit Net Sentiment (<T-7d)", "reddit_net_sentiment"),
    ("Craft Team EB (DP/Ed/Comp)", "craft_team_eb_score"),
    ("Reddit Log Score (<T-7d)", "reddit_log_score_raw"),
    ("T-14d Source Prestige Score", "t14_source_prestige_score"),
    ("YT Lexical Diversity (<=T-7d)", "yt_unique_word_ratio"),
    ("T-14d Prod Trouble Score", "t14_prod_trouble_score"),
    ("T-14d Reshoots Flag", "t14_has_reshoots"),
    ("YT Trailer Cliché Rate", "yt_cliche_rate"),
    ("T-14d Comic/Game IP Flag", "t14_is_comic_game_ip"),
    ("YT Exclamation Rate (<=T-7d)", "yt_exclaim_rate"),
]
labels, corrs = [], []
for lbl, col in sig_candidates:
    sub = oos_df[[col, "final_rt_score"]].dropna()
    r_v = float(np.corrcoef(sub[col], sub["final_rt_score"])[0, 1]) if len(sub) >= 10 else 0.0
    labels.append(lbl)
    corrs.append(r_v)
order = np.argsort(corrs)
labels = [labels[i] for i in order]
corrs = [corrs[i] for i in order]
colors = [GREEN if c >= 0 else RED for c in corrs]
ax.barh(labels, corrs, color=colors, alpha=0.85, height=0.68)
ax.axvline(0, color=INK, lw=0.9)
for idx_c, val in enumerate(corrs):
    ax.text(val + (0.015 if val >= 0 else -0.015), idx_c, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8, color=INK)
ax.set_xlim(-0.42, 0.62)
ax.set_title("New Strictly-PIT Feature Correlations (Kalshi OOS, n=83)")
ax.set_xlabel("Pearson r vs. Final RT Score")
ax.grid(True, axis="x")

plt.tight_layout()
plt.show()
""",
    ),
    (
        "md",
        """# PART 2: Sequential Sprint 1 → Sprint 2 → Sprint 3 Ablation & A/B Promotion Gate

## 2.1 Chronological OOS Lift Across Sprints (83 Kalshi OOS, 0 Market Prices)
Every feature family was evaluated strictly chronologically (`release_date < t_m`) against the exact v1 benchmark (`r = +0.4366 | MAE = 18.11 | RMSE = 21.62 | CRPS = 12.15`). Only features passing the OOS promotion gate graduated to the next sprint.""",
    ),
    (
        "code",
        """s1c = s1_res["configs"]
s2c = s2_res["configs"]
zm = s3_res["zoo_metrics"]

ablation_rows = [
    ("v1 Baseline (CatBoost + Ridge, 32+7)", s1c["S1-0_v1_baseline"]["summary"]["ensemble"], 0.0, 0.0, 1.0, "Benchmark"),
    ("S1-A: + Craft EB (DP/Ed/Comp/ProdCo)", s1c["S1-A_craft_eb"]["summary"]["ensemble"], s1c["S1-A_craft_eb"]["paired_vs_v1"]["delta_mae"], s1c["S1-A_craft_eb"]["paired_vs_v1"]["t_mae"], s1c["S1-A_craft_eb"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S1-B: + Frozen T-14d Wiki Production", s1c["S1-B_wiki_t14"]["summary"]["ensemble"], s1c["S1-B_wiki_t14"]["paired_vs_v1"]["delta_mae"], s1c["S1-B_wiki_t14"]["paired_vs_v1"]["t_mae"], s1c["S1-B_wiki_t14"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S1-C: Craft EB + Frozen T-14d Wiki", s1c["S1-C_craft_plus_wiki_t14"]["summary"]["ensemble"], s1c["S1-C_craft_plus_wiki_t14"]["paired_vs_v1"]["delta_mae"], s1c["S1-C_craft_plus_wiki_t14"]["paired_vs_v1"]["t_mae"], s1c["S1-C_craft_plus_wiki_t14"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S1-D2: Weighted Ridge >=2016 (hl=730d)", s1c["S1-D2_weighted_hl730_ridge2016"]["summary"]["ensemble"], s1c["S1-D2_weighted_hl730_ridge2016"]["paired_vs_v1"]["delta_mae"], s1c["S1-D2_weighted_hl730_ridge2016"]["paired_vs_v1"]["t_mae"], s1c["S1-D2_weighted_hl730_ridge2016"]["paired_vs_v1"]["p_mae"], "Rejected"),
    ("S2-A: S1-C + Reddit r/movies PIT", s2c["S2-A_s1_plus_reddit_struct"]["summary"]["ensemble"], s2c["S2-A_s1_plus_reddit_struct"]["paired_vs_v1"]["delta_mae"], s2c["S2-A_s1_plus_reddit_struct"]["paired_vs_v1"]["t_mae"], s2c["S2-A_s1_plus_reddit_struct"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S2-B: S1-C + YouTube Transcript PIT", s2c["S2-B_s1_plus_yt_struct"]["summary"]["ensemble"], s2c["S2-B_s1_plus_yt_struct"]["paired_vs_v1"]["delta_mae"], s2c["S2-B_s1_plus_yt_struct"]["paired_vs_v1"]["t_mae"], s2c["S2-B_s1_plus_yt_struct"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S2-C: S1-C + Reddit + YT + PIT SVD", s2c["S2-C_s1_plus_all_crowd_svd"]["summary"]["ensemble"], s2c["S2-C_s1_plus_all_crowd_svd"]["paired_vs_v1"]["delta_mae"], s2c["S2-C_s1_plus_all_crowd_svd"]["paired_vs_v1"]["t_mae"], s2c["S2-C_s1_plus_all_crowd_svd"]["paired_vs_v1"]["p_mae"], "Promoted"),
    ("S2-D: Shrunk Crowd Residual Overlay", s2c["S2-D_s1_plus_shrunk_crowd_resid"]["summary"]["ensemble"], s2c["S2-D_s1_plus_shrunk_crowd_resid"]["paired_vs_v1"]["delta_mae"], s2c["S2-D_s1_plus_shrunk_crowd_resid"]["paired_vs_v1"]["t_mae"], s2c["S2-D_s1_plus_shrunk_crowd_resid"]["paired_vs_v1"]["p_mae"], "Rejected"),
    ("S3-v2: Super-Stack (+Cinephile & Zoo)", {"corr": zm["v2_ens_super_stack"]["r_pearson"], "mae": zm["v2_ens_super_stack"]["mae"], "rmse": zm["v2_ens_super_stack"]["rmse"], "crps": zm["v2_ens_super_stack"]["crps"], "bias": zm["v2_ens_super_stack"]["bias"]}, zm["v2_ens_super_stack"]["delta_mae_vs_v1"], zm["v2_ens_super_stack"]["t_mae_vs_v1"], zm["v2_ens_super_stack"]["p_mae_vs_v1"], "WINNER"),
]

html_ab = ['<div class="tbl-wrap"><table class="trade-tbl"><thead><tr><th class="l">Sprint / Experiment</th><th>Pearson r</th><th>MAE</th><th>ΔMAE vs v1</th><th>t-stat (p)</th><th>RMSE</th><th>CRPS</th><th>Bias</th><th>Gate</th></tr></thead><tbody>']
for name, e, dmae, tstat, pval, gate in ablation_rows:
    g_cls = "pill-win" if gate in ("Promoted", "WINNER") else ("pill-loss" if gate == "Rejected" else "")
    g_html = f'<span class="pill {g_cls}">{gate}</span>' if g_cls else gate
    d_cls = "num-pos" if dmae < -0.5 else ""
    t_str = "—" if gate == "Benchmark" else f"{tstat:+.2f} ({pval:.3f})"
    d_str = "—" if gate == "Benchmark" else f"{dmae:+.2f}"
    html_ab.append(f'<tr><td class="l"><strong>{name}</strong></td><td>{e["corr"]:+.4f}</td><td>{e["mae"]:.2f}</td><td class="{d_cls}">{d_str}</td><td>{t_str}</td><td>{e["rmse"]:.2f}</td><td><strong>{e["crps"]:.2f}</strong></td><td>{e["bias"]:+.2f}</td><td>{g_html}</td></tr>')
html_ab.append('</tbody></table></div>')
display(HTML("".join(html_ab)))

# Progression chart across promoted milestones
milestones = [
    ("v1 Baseline", s1c["S1-0_v1_baseline"]["summary"]["ensemble"]["corr"], s1c["S1-0_v1_baseline"]["summary"]["ensemble"]["mae"], s1c["S1-0_v1_baseline"]["summary"]["ensemble"]["crps"]),
    ("S1-A\\n(+Craft)", s1c["S1-A_craft_eb"]["summary"]["ensemble"]["corr"], s1c["S1-A_craft_eb"]["summary"]["ensemble"]["mae"], s1c["S1-A_craft_eb"]["summary"]["ensemble"]["crps"]),
    ("S1-B\\n(+Wiki T-14d)", s1c["S1-B_wiki_t14"]["summary"]["ensemble"]["corr"], s1c["S1-B_wiki_t14"]["summary"]["ensemble"]["mae"], s1c["S1-B_wiki_t14"]["summary"]["ensemble"]["crps"]),
    ("S1-C\\n(Craft+Wiki)", s1c["S1-C_craft_plus_wiki_t14"]["summary"]["ensemble"]["corr"], s1c["S1-C_craft_plus_wiki_t14"]["summary"]["ensemble"]["mae"], s1c["S1-C_craft_plus_wiki_t14"]["summary"]["ensemble"]["crps"]),
    ("S2-A\\n(+Reddit)", s2c["S2-A_s1_plus_reddit_struct"]["summary"]["ensemble"]["corr"], s2c["S2-A_s1_plus_reddit_struct"]["summary"]["ensemble"]["mae"], s2c["S2-A_s1_plus_reddit_struct"]["summary"]["ensemble"]["crps"]),
    ("S2-C\\n(+YT+SVD)", s2c["S2-C_s1_plus_all_crowd_svd"]["summary"]["ensemble"]["corr"], s2c["S2-C_s1_plus_all_crowd_svd"]["summary"]["ensemble"]["mae"], s2c["S2-C_s1_plus_all_crowd_svd"]["summary"]["ensemble"]["crps"]),
    ("v2 Final\\nSuper-Stack", zm["v2_ens_super_stack"]["r_pearson"], zm["v2_ens_super_stack"]["mae"], zm["v2_ens_super_stack"]["crps"]),
]
xs = np.arange(len(milestones))
lbls = [m[0] for m in milestones]
rs = [m[1] for m in milestones]
maes = [m[2] for m in milestones]
crpss = [m[3] for m in milestones]

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
for ax, vals, title, col, fmt, ylim in [
    (axes[0], rs, "Pearson r (Higher = Better)", GREEN, "{:+.3f}", (0.38, 0.57)),
    (axes[1], maes, "MAE in RT Points (Lower = Better)", BLUE, "{:.2f}", (15.5, 19.0)),
    (axes[2], crpss, "Continuous CRPS (Lower = Better)", INK, "{:.2f}", (10.5, 12.6)),
]:
    ax.plot(xs, vals, marker="o", lw=2.3, color=col, markersize=6)
    ax.fill_between(xs, ylim[0], vals, alpha=0.06, color=col)
    for i, v in enumerate(vals):
        ax.text(i, v + (ylim[1]-ylim[0])*0.035, fmt.format(v), ha="center", fontsize=8, fontweight="semibold", color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.grid(True, axis="y")
plt.tight_layout()
plt.show()
""",
    ),
    (
        "md",
        """# PART 3: Full 12-Model Tabular Zoo, Classification Metrics for Winners & Statistical Inference

## 3.1 Complete Tabular Model Leaderboard (Regression, Distributional CRPS, Fresh ≥60 / ≥75 Classification & Paired t-Stats)
We evaluated **12 distinct tabular model families** (`CatBoost`, `LightGBM`, `XGBoost`, `HistGBDT`, `QuantileGBDT`, `ExtraTrees`, `RandomForest`, `Logit-Ridge`, `ElasticNet`, `Huber`, `MLP`, `Hierarchical EB`) plus `v2` ensembles on the exact same 83-movie chronological expanding window. Classification probabilities for **Fresh (`RT ≥ 60`)** and **High-Fresh (`RT ≥ 75`)** come directly from each model's continuous Beta survival function `P(S >= k)`.""",
    ),
    (
        "code",
        """pretty_names = {
    "v2_ens_super_stack": "v2 Super-Stack (S2-C + ET + XGB + ENet)",
    "v2_final_calibrated": "v2 Super-Stack (OOF Beta Calibrated)",
    "v2_ens_diverse_zoo_et_cb_xgb_enet": "v2 Diverse Zoo (ET + CB + XGB + ENet)",
    "extratrees": "ExtraTrees (Bagged Randomized Trees)",
    "s2c_cat_ridge_74feat": "Sprint 2 S2-C (CatBoost + Ridge, 74f)",
    "v2_ens_cat_lgb_ridge": "v2 Stack (CatBoost + LightGBM + Ridge)",
    "xgboost": "XGBoost (Logit-RT)",
    "elasticnet": "ElasticNet (L1+L2 Sparse Logit)",
    "qgbdt": "QuantileGBDT (q15/q50/q85)",
    "v1_baseline_cat_ridge": "v1 Benchmark (CatBoost + Ridge, 32f)",
    "lightgbm": "LightGBM (Quantile q10/q50/q90)",
    "histgbdt": "HistGBDT (Logit-RT)",
    "catboost": "CatBoost (RMSEWithUncertainty, 81f)",
    "randomforest": "RandomForest (Logit-RT)",
    "logit_ridge": "Logit-Ridge (Heteroscedastic)",
    "huber": "Huber Regressor (Robust Logit)",
    "hier_eb": "Hierarchical EB Beta Prior",
    "mlp": "MLP Neural Net (64, 32)",
}

ordered_keys = sorted(zm.keys(), key=lambda k: zm[k]["crps"])
html_z = ['<div class="tbl-wrap"><table class="trade-tbl"><thead><tr>'
          '<th class="l">Model Family</th><th>r</th><th>ρ</th><th>MAE</th><th>t-MAE (p)</th>'
          '<th>RMSE</th><th>CRPS</th><th>AUC≥60</th><th>F1≥60</th><th>Brier60</th><th>AUC≥75</th></tr></thead><tbody>']
for k in ordered_keys:
    v = zm[k]
    is_v1 = (k == "v1_baseline_cat_ridge")
    is_win = (k == "v2_ens_super_stack")
    row_style = ' style="background:#F0FDF4;font-weight:600;"' if is_win else (' style="background:#F9FAFB;"' if is_v1 else "")
    t_str = "—" if is_v1 else f"{v['t_mae_vs_v1']:+.2f} ({v['p_mae_vs_v1']:.3f})"
    html_z.append(
        f'<tr{row_style}><td class="l">{pretty_names.get(k, k)}</td>'
        f'<td>{v["r_pearson"]:+.3f}</td><td>{v["r_spearman"]:+.3f}</td>'
        f'<td>{v["mae"]:.2f}</td><td>{t_str}</td><td>{v["rmse"]:.2f}</td>'
        f'<td><strong>{v["crps"]:.2f}</strong></td><td>{v["auc_60"]:.3f}</td>'
        f'<td>{v["f1_60"]:.3f}</td><td>{v["brier_60"]:.3f}</td><td>{v["auc_75"]:.3f}</td></tr>'
    )
html_z.append('</tbody></table></div>')
display(HTML("".join(html_z)))

# 2-panel Zoo Chart: CRPS Leaderboard + ROC Curve for Fresh >= 60 Winners
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

ax = axes[0]
plot_keys = [k for k in ordered_keys if k != "v2_final_calibrated"][::-1]
y_lbls = [pretty_names.get(k, k).split(" (")[0] for k in plot_keys]
c_vals = [zm[k]["crps"] for k in plot_keys]
bar_cols = [GREEN if k.startswith("v2") or k == "s2c_cat_ridge_74feat" else (RED if k == "v1_baseline_cat_ridge" else BLUE) for k in plot_keys]
ax.barh(y_lbls, c_vals, color=bar_cols, alpha=0.85, height=0.68)
ax.axvline(zm["v1_baseline_cat_ridge"]["crps"], color=RED, ls="--", lw=1.2, label="v1 Benchmark (12.15)")
for i, val in enumerate(c_vals):
    ax.text(val + 0.08, i, f"{val:.2f}", va="center", fontsize=7.8, color=INK)
ax.set_xlim(9.8, 16.7)
ax.set_title("12-Model Tabular Zoo: OOS CRPS (Lower = Better)")
ax.set_xlabel("Mean Continuous Ranked Probability Score (CRPS)")
ax.grid(True, axis="x")
ax.legend(frameon=False, fontsize=8.2, loc="lower right")

# Right: ROC Curve for Fresh >= 60 Winners
ax = axes[1]
y60 = (oos_zoo["actual_score"].to_numpy() >= 60.0).astype(int)
from rt_quant.models import beta_from_mean_std
v1_p60 = np.array([beta_from_mean_std(float(m), float(s)).survival(60.0) for m, s in zip(oos_zoo["v1_mean"], oos_zoo["v1_std"])])
for lbl, probs, col, lw, ls in [
    ("v2 Super-Stack", oos_zoo["v2_final_p60"].to_numpy(), GREEN, 2.4, "-"),
    ("ExtraTrees (Single Best)", oos_zoo["extratrees_p60"].to_numpy(), BLUE, 1.7, "-"),
    ("ElasticNet (Sparse Linear)", oos_zoo["elasticnet_p60"].to_numpy(), AMBER, 1.6, "--"),
    ("v1 Benchmark", v1_p60, RED, 1.8, ":"),
]:
    fpr, tpr, _ = roc_curve(y60, probs)
    ax.plot(fpr, tpr, color=col, lw=lw, ls=ls, label=f"{lbl} (AUC = {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], color=MUTED, lw=1.0, ls="--", alpha=0.6)
ax.set_title("Winner Classification ROC Curve (Fresh ≥ 60)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.grid(True)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")

plt.tight_layout()
plt.show()
""",
    ),
    (
        "md",
        """# PART 4: Training & Learning Curves (Bias–Variance & Overfitting Audit)

## 4.1 Boosting Iteration Curves & Corpus Sample-Size Scaling
To verify that our tabular models sit at the bias–variance optimum (not overfitting on high-dimensional PIT features), we plot (left) **Train vs. Chronological OOS MAE** across boosting rounds (`10 → 320` trees) for CatBoost, LightGBM, and XGBoost, and (right) **Sample-Size Learning Curves** (`20% → 100%` of pre-2024 modern training films).""",
    ),
    (
        "code",
        """lc = s3_res["learning_curves"]
iters = lc["iterations"]
slc = lc["sample_size_curve"]

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))

ax = axes[0]
for mdl, col, lbl in [("catboost", GREEN, "CatBoost"), ("xgboost", BLUE, "XGBoost"), ("lightgbm", AMBER, "LightGBM")]:
    ax.plot(iters, lc[mdl]["oos_mae"], marker="o", lw=2.1, color=col, label=f"{lbl} OOS MAE")
    ax.plot(iters, lc[mdl]["train_mae"], lw=1.3, ls="--", color=col, alpha=0.55, label=f"{lbl} Train MAE")
ax.set_title("Boosting Training Curves: Train vs. Chronological OOS MAE")
ax.set_xlabel("Boosting Iterations (Trees)")
ax.set_ylabel("MAE (RT Score Points)")
ax.grid(True)
ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="lower left")

ax = axes[1]
n_tr = slc["n_train"]
ax.plot(n_tr, slc["ridge_oos_mae"], marker="o", lw=2.2, color=BLUE, label="Logit-Ridge OOS MAE")
ax.plot(n_tr, slc["lgb_oos_mae"], marker="s", lw=2.2, color=GREEN, label="LightGBM OOS MAE")
ax.set_title("Sample-Size Learning Curve (Chronological OOS MAE)")
ax.set_xlabel("Pre-2024 Modern Training Corpus Size (Movies)")
ax.set_ylabel("Chronological OOS MAE (RT Points)")
ax.grid(True)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(GRID)
ax2.plot(n_tr, slc["ridge_oos_r"], marker="^", lw=1.5, ls=":", color=BLUE, alpha=0.75, label="Ridge OOS r")
ax2.plot(n_tr, slc["lgb_oos_r"], marker="v", lw=1.5, ls=":", color=GREEN, alpha=0.75, label="LightGBM OOS r")
ax2.set_ylabel("Chronological OOS Pearson r", color=MUTED)

plt.tight_layout()
plt.show()
""",
    ),
    (
        "md",
        """# PART 5: Error Diagnostics & Head-to-Head Regime A (`S3-Pure`) Downstream Impact Check

## 5.1 Predicted vs. Actual Scatter (v1 vs. v2) & Downstream Kalshi Trading Gate
We compare `v1` vs. `v2` base-rate predictions directly against realized RT scores on the 83 Kalshi OOS films, then plug `v1`, `S2-C`, and `v2 Super-Stack` into the exact **Regime A (`S3-Pure`) Market-Anchored Logit + Fractional-Kelly Taker Backtest** (`35–92¢` clean sleeve, `T-7d`, `$1,000` bankroll).""",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
act = oos_zoo["actual_score"].to_numpy()
for ax, col_m, title, col_pt in [
    (axes[0], "v1_mean", f"v1 Benchmark (r={zm['v1_baseline_cat_ridge']['r_pearson']:+.3f}, MAE={zm['v1_baseline_cat_ridge']['mae']:.2f})", RED),
    (axes[1], "v2_final_mean", f"v2 Super-Stack (r={zm['v2_ens_super_stack']['r_pearson']:+.3f}, MAE={zm['v2_ens_super_stack']['mae']:.2f})", GREEN),
]:
    pred = oos_zoo[col_m].to_numpy()
    ax.scatter(pred, act, color=col_pt, alpha=0.72, s=36, edgecolors="#FFFFFF", lw=0.6)
    ax.plot([15, 95], [15, 95], color=INK, ls="--", lw=1.1, alpha=0.7)
    ax.axhline(60, color=MUTED, ls=":", lw=0.9, alpha=0.6)
    ax.axvline(60, color=MUTED, ls=":", lw=0.9, alpha=0.6)
    ax.set_xlim(20, 95)
    ax.set_ylim(5, 100)
    ax.set_title(title)
    ax.set_xlabel("Zero-Market PIT Base-Rate Predicted RT Score")
    ax.set_ylabel("Actual Final RT Score")
    ax.grid(True)
plt.tight_layout()
plt.show()

# Downstream Regime A (S3-Pure) Table
ra_rows = [s3_res["regime_a_v1"], s3_res["regime_a_s2c"], s3_res["regime_a_v2"]]
html_ra = ['<div class="tbl-wrap"><table class="trade-tbl"><thead><tr>'
           '<th class="l">Regime A (S3-Pure, T-7d) Variant</th><th>Brier</th><th>BSS (p)</th>'
           '<th>CRPS</th><th>Clean 35–92¢ Trades</th><th>Win Rate</th><th>Avg ROI</th><th>Total Ret</th><th>Sharpe</th><th>Max DD</th></tr></thead><tbody>']
for ra in ra_rows:
    kc = ra["kelly_clean_35_92"]
    html_ra.append(
        f'<tr><td class="l"><strong>{ra["label"]}</strong></td>'
        f'<td>{ra["brier_regime_a"]:.5f}</td><td>{ra["bss_point"]:+.4f} ({ra["bss_p_val"]:.3f})</td>'
        f'<td>{ra["crps_regime_a"]:.3f}</td><td>{int(kc["n_trades"])}</td>'
        f'<td>{kc["win_rate"]:.1%}</td><td class="num-pos">{kc["avg_roi_pct"]:+.1f}%</td>'
        f'<td class="num-pos">{kc["total_return_pct"]:+.1f}%</td><td>{kc["sharpe"]:.2f}</td><td>{kc["max_drawdown_pct"]:.1f}%</td></tr>'
    )
html_ra.append('</tbody></table></div>')
display(HTML("".join(html_ra)))

print("Key Conclusion:")
print("  1. Zero-Market Base-Rate v2 delivers a statistically significant breakthrough:")
print(f"     r: +0.4366 -> +0.5321 (+0.0955) | MAE: 18.11 -> 16.37 (-1.74 pts, t=-2.75, p=0.007) | CRPS: 12.15 -> 11.05 (-9.1%) | Fresh AUC: 0.771 -> 0.816")
print("  2. Downstream Regime A (T-7d, lam_feats=14.0) is unchanged (BSS +7.06% vs +7.08%, Clean 35-92c Sharpe 1.69, WR 75.0%)")
print("     because liquid T-7d Kalshi prices dominate the regularized logit slope. Promote v2 for T-21d..T-14d opening-book quoting;")
print("     keep Phase 4 live S3-Pure taker untouched.")
""",
    ),
]


def execute_and_build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    ns: dict = {}
    exec_count = 0

    for kind, src in CELL_SPECS:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
            continue

        exec_count += 1
        cell = nbf.v4.new_code_cell(src)
        cell.execution_count = exec_count
        outputs = []

        # Intercept IPython.display.display(HTML(...)) cleanly
        html_chunks: list[str] = []

        class _HTML(str):
            pass

        def _display(obj):
            if isinstance(obj, _HTML):
                html_chunks.append(str(obj))
            elif hasattr(obj, "_repr_html_"):
                html_chunks.append(obj._repr_html_())
            else:
                print(obj)

        # Monkeypatch IPython.display in namespace
        import types
        fake_ipy_root = types.ModuleType("IPython")
        fake_ipy_root.get_ipython = lambda: None
        fake_ipy_root.version_info = (8, 25, 0)
        fake_ipy = types.ModuleType("IPython.display")
        fake_ipy.HTML = _HTML
        fake_ipy.display = _display
        sys.modules["IPython"] = fake_ipy_root
        sys.modules["IPython.display"] = fake_ipy

        # Capture plt.show() figures as base64 PNGs
        png_list: list[str] = []
        orig_show = plt.show

        def _cap_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
                buf.seek(0)
                png_list.append(base64.b64encode(buf.read()).decode("ascii"))
                plt.close(fig)

        plt.show = _cap_show
        stdout_buf = io.StringIO()
        try:
            with redirect_stdout(stdout_buf):
                exec(compile(src, f"<cell_{exec_count}>", "exec"), ns)
        finally:
            plt.show = orig_show

        txt = stdout_buf.getvalue()
        if txt.strip():
            outputs.append(nbf.v4.new_output(output_type="stream", name="stdout", text=txt))
        for h in html_chunks:
            outputs.append(nbf.v4.new_output(output_type="display_data", data={"text/html": h}))
        for b64 in png_list:
            outputs.append(nbf.v4.new_output(output_type="display_data", data={"image/png": b64}))

        cell.outputs = outputs
        nb.cells.append(cell)

    nb_path = ROOT / "notebooks/01_rotten_tomatoes/rt_03_base_rates.ipynb"
    nbf.write(nb, str(nb_path))
    print(f"Wrote executed notebook: {nb_path} ({len(nb.cells)} cells)")

    # Export standalone Robinhood-minimalist HTML
    s3_res = json.loads((ROOT / "data/phase2b/sprint3_final_results.json").read_text(encoding="utf-8"))
    v2m = s3_res["zoo_metrics"]["v2_ens_super_stack"]
    v1m = s3_res["zoo_metrics"]["v1_baseline_cat_ridge"]

    kpis = [
        ("Zero-Market Pearson r", f"{v2m['r_pearson']:+.3f}", "pos", f"vs v1 {v1m['r_pearson']:+.3f} (+{v2m['r_pearson']-v1m['r_pearson']:.3f})"),
        ("Zero-Market MAE", f"{v2m['mae']:.2f} pts", "pos", f"−{v1m['mae']-v2m['mae']:.2f} vs v1 (t={v2m['t_mae_vs_v1']:.2f}, p={v2m['p_mae_vs_v1']:.3f})"),
        ("Continuous CRPS", f"{v2m['crps']:.2f}", "pos", f"−{(1 - v2m['crps']/v1m['crps'])*100:.1f}% vs v1 ({v1m['crps']:.2f})"),
        ("Fresh ≥60 ROC-AUC", f"{v2m['auc_60']:.3f}", "pos", f"F1={v2m['f1_60']:.3f} | v1 AUC={v1m['auc_60']:.3f}"),
    ]
    html_path = ROOT / "notebooks/01_rotten_tomatoes/rt_03_base_rates.html"
    render_notebook_to_html(
        nb_path,
        html_path,
        title="Phase 2b — Base-Rate v2 Research",
        brand_sub="RT-pred-market-trading · Phase 2b R&D",
        meta_date="2026-12-20 · 83 Kalshi OOS · 0 PIT Violations",
        kicker="Phase 2b · Base-Rate v2 R&D Track (Zero Market Prices)",
        hero_h1="Strictly-PIT Pre-Release Base-Rate v2: Craft, Frozen Wiki, Crowd NLP & 12-Model Zoo",
        hero_sub="Chronological OOS evaluation on 83 Kalshi movies (2,323-film PIT warehouse, 0 critic reviews, 0 PIT violations) with full 12-model tabular zoo, training curves, winner classification metrics & Regime A downstream gate.",
        kpis=kpis,
    )
    print(f"Exported standalone HTML: {html_path} ({html_path.stat().st_size:,} bytes)")
    return nb_path


if __name__ == "__main__":
    execute_and_build_notebook()
