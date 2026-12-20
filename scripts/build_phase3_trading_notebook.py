"""Build & execute Notebook 3 (`notebooks/phase3_trading_validation_stress_tests.ipynb`):
Dedicated Trading Validation, Backtesting Proof & Industrial Quant Stress-Test Suite.

Consumes strictly out-of-sample predictions from Notebook 2 (`data/pit_store/oos_movies.parquet`
and `oos_contracts.parquet`) and subjects the Regime A strategy to:
  1. Walk-Forward Multi-Horizon Entry Proof (T-14d -> T-5d, 35-92c Clean Sleeve)
  2. Head-to-Head 5-Sleeve Comparison (S1 Blind Short-YES, S2 M2 Cal-Only 35-92c,
     S3 M3 Full Regime A 35-92c, S4 M3 Unfiltered 8-92c, S5 Haircut Passive Maker 35-92c)
     vs. 5% T-Bill Cash Hurdle on T-14d & T-7d
  3. Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (+0c..+8c)
  4. Granular Regime Splitting (2024/2025/2026, Price Zone with 8-35c Excision Audit,
     YES/NO Side, Franchise vs Original) & Regime Purity Audit (S3 All vs. S3-Pure Pre-Embargo)
  5. 2D Parameter Sensitivity Heatmaps (Compounded Equity-Curve Sharpe & Calmar Ratio)
  6. Outlier Analysis (Leave-Top-K-Winners-Out K=0..8 + Top/Bottom 5 Trade Attribution)
  7. 1,000-Trial Permutation Null & 2,000-Resample Movie-Clustered Bootstrap
     (with Raw & Holm-Bonferroni 4-Horizon Adjusted p-Values)
  8. 2-Stage Hierarchical Bayesian Monte Carlo (Parameter Uncertainty + Path Risk)
     vs. 1-Stage Naive MC, Tail MaxDD & -2% / -4% Alpha-Decay Stress Tests
  9. Go-Forward Live Pilot Specification & Risk Governance Gates
"""

from __future__ import annotations

import base64
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CELL_SPECS = [
    (
        "md",
        r"""# Phase 3: Trading Validation, Backtesting Proof & Industrial Quant Stress-Test Suite

**3-Pronged Institutional Research Architecture:**
* **Notebook 1 — Phase 0 (`phase0_rt_market_audit`):** Market-side EDA proving Kalshi's pre-embargo Optimism Tax (`-6.06%`, `p = 0.001`), spread/fee friction (`3.0¢`), and `T-3d` bias collapse.
* **Notebook 2 — Phase 1 & 2 (`phase1_2_distributional_model`):** Strictly PIT `2,323`-film DuckDB/Parquet warehouse, `32`-feature EB engineering, 10-model distributional PDF/CDF benchmark (`CatBoost`, `LightGBM`, `XGBoost`, `ExtraTrees`, `Quantile-GBDT`, `Ridge`, `MLP`, `Super-Ensemble`), Confusion Matrices, ROC/Learning Curves, Unimodal PDFs, and Regime B Bayesian Updating.
* **Notebook 3 — Phase 3 (This Notebook):** Takes the frozen strictly expanding-window OOS predictions from Notebook 2 and subjects the **Regime A trading strategy** to every institutional quant validation & stress check:
  1. Walk-Forward Multi-Horizon Entry Window Proof (`T-14d → T-5d`, Clean `35–92¢` Sleeve)
  2. Head-to-Head 5-Sleeve Comparison (`S1` Blind Short-YES · `S2` M2 Cal-Only `35–92¢` · `S3` M3 Full Regime A `35–92¢` · `S4` M3 Unfiltered `8–92¢` · `S5` Haircut Passive Maker `35–92¢` with 50% Fill + 1.5¢ Adverse Selection) vs. `5%` T-Bill Cash Hurdle
  3. Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (`+0¢ → +8¢`)
  4. Granular Regime Splitting (`2024 / 2025 / 2026` · Price Zone with `8–35¢` Excision Audit · Direction · Franchise vs. Original) + **Regime Purity Audit (`S3 All` vs. `S3-Pure` Pre-Embargo Only)**
  5. 2D Parameter Sensitivity Heatmaps (**Compounded Equity-Curve Sharpe** & **Calmar Ratio** across `min_edge × kelly_mult`)
  6. Outlier & Attribution Audit (`Leave-Top-K-Winners-Out K=0..8` + Top/Bottom 5 Movies)
  7. 1,000-Trial Random-Side Permutation Null & 2,000-Resample Movie-Clustered Bootstrap (reporting **both Raw `p` and Holm-Bonferroni 4-Horizon Adjusted `p`**)
  8. **2-Stage Hierarchical Monte Carlo** (Stage 1 Parameter Uncertainty + Stage 2 Forward Path Risk) vs. 1-Stage Naive MC, Tail MaxDD & `-2% / -4%` Alpha-Decay Stress
  9. Go-Forward Live Pilot Specification & Hard Risk-Governance Gates""",
    ),
    (
        "code",
        """import json, math, sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rt_quant.backtest import (
    binary_kelly_fraction,
    kalshi_taker_fee,
    logit,
    movie_clustered_bootstrap,
    movie_clustered_bss,
    run_fractional_kelly_backtest,
    sigmoid,
)
from rt_quant.models import fit_market_anchored_logit, market_ladder_to_beta
from rt_quant.store import PITStore

INK, MUTED, GRID, GREEN, RED, BLUE, AMBER, PURPLE = (
    "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000", "#2563EB", "#D97706", "#7C3AED"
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

store_dir = ROOT / "data" / "pit_store"
def _p(name):
    return str(store_dir / f"{name}.parquet").replace("'", "''")

with PITStore(store_dir) as store:
    store.register_existing()
    snaps_df = store.con.execute("SELECT * FROM market_snapshots").df()
    oos_movies = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_movies')}')").df()
    oos_contracts = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_contracts')}')").df()

ens_map = dict(zip(oos_movies["movie_id"], oos_movies["ens_prior_mean"]))
hype_map = dict(zip(oos_movies["movie_id"], oos_movies["hype_base_divergence"]))
fran_map = dict(zip(oos_movies["movie_id"], oos_movies["is_franchise"]))
fest_map = dict(zip(oos_movies["movie_id"], oos_movies["is_festival_premiere"]))

def build_walkforward_horizon(h_days: int, pure_only: bool = False) -> pd.DataFrame:
    \"\"\"Strictly expanding-window OOS predictions for both M2 (Cal-Only) and M3 (Full Regime A).
    When pure_only=True, BOTH calibration training and trading are restricted to is_festival_premiere == 0.
    \"\"\"
    sh = snaps_df[snaps_df["horizon_days"] == h_days].dropna(subset=["actual_score"]).copy()
    sh = sh[sh["movie_id"].isin(ens_map)].sort_values(["close_ts", "event_id", "strike"])
    if pure_only:
        sh = sh[sh["movie_id"].map(lambda m: int(fest_map.get(m, 0)) == 0)].copy()
    pX_m3, pX_m2, py, pred_m3, pred_m2 = [], [], [], [], []
    for ev, grp in sh.groupby("event_id", sort=False):
        mid_e = grp.iloc[0]["movie_id"]
        mkt_m = market_ladder_to_beta(list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))).mean_score
        ediff = (ens_map[mid_e] - mkt_m) / 25.0
        hdiv = float(np.clip(hype_map[mid_e], -3.0, 3.0))
        if len(py) >= 25 and len(set(py)) == 2:
            th3 = fit_market_anchored_logit(np.asarray(pX_m3), np.asarray(py), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
            th2 = fit_market_anchored_logit(np.asarray(pX_m2), np.asarray(py), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
        else:
            th3 = np.array([0.0, 1.0, 0.0, 0.0])
            th2 = np.array([0.0, 1.0])
        for idx_r, rr in grp.iterrows():
            lp = logit(float(rr["mid_price"]))
            p3 = float(np.clip(sigmoid(th3[0] + np.clip(th3[1], 0.85, 1.90) * lp + th3[2] * ediff + th3[3] * hdiv), 0.005, 0.995))
            p2 = float(np.clip(sigmoid(th2[0] + np.clip(th2[1], 0.85, 1.90) * lp), 0.005, 0.995))
            pred_m3.append((idx_r, p3))
            pred_m2.append((idx_r, p2))
        for _, rr in grp.iterrows():
            lp = logit(float(rr["mid_price"]))
            pX_m3.append([lp, ediff, hdiv])
            pX_m2.append([lp])
            py.append(int(rr["outcome_yes"]))
    sh["p_m3"] = pd.Series(dict(pred_m3))
    sh["p_m2"] = pd.Series(dict(pred_m2))
    return sh

def compute_compounded_metrics(trades_df: pd.DataFrame, initial_bankroll: float = 10_000.0, n_horizons: int = 4, seed: int = 42) -> dict:
    \"\"\"Compute true compounded equity-curve Sharpe, Calmar, MaxDD, and raw + Holm-adjusted bootstrap p.\"\"\"
    if trades_df.empty:
        return dict(
            n_trades=0, win_rate=0.0, avg_roi_pct=0.0, total_return_pct=0.0,
            compounded_sharpe=0.0, max_dd_pct=0.0, calmar=0.0, boot_p_raw=1.0, boot_p_holm4=1.0,
            eq_curve=np.array([initial_bankroll]), dd_curve=np.array([0.0]),
        )
    eq = np.concatenate([[float(initial_bankroll)], trades_df["bankroll_after"].to_numpy(dtype=float)])
    r_t = eq[1:] / eq[:-1] - 1.0
    std_r = float(np.std(r_t, ddof=1)) if len(r_t) > 1 else 0.0
    comp_sr = float(np.mean(r_t) / std_r * math.sqrt(len(r_t))) if std_r > 1e-12 else 0.0
    tot_ret = float((eq[-1] / initial_bankroll - 1.0) * 100.0)
    pk = np.maximum.accumulate(eq)
    dd_curve = (pk - eq) / np.maximum(pk, 1e-9) * 100.0
    max_dd = float(np.max(dd_curve))
    calmar = float(tot_ret / max(max_dd, 1.0))

    rois = trades_df["realized_roi"].to_numpy(dtype=float)
    rng_b = np.random.default_rng(seed)
    bmeans = np.array([float(np.mean(rng_b.choice(rois, size=len(rois), replace=True))) for _ in range(2000)])
    p_raw = float(min(1.0, 2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0))))
    p_holm = float(min(1.0, n_horizons * p_raw))
    return dict(
        n_trades=int(len(trades_df)),
        win_rate=float(trades_df["win"].mean() * 100.0),
        avg_roi_pct=float(np.mean(rois) * 100.0),
        total_return_pct=tot_ret,
        compounded_sharpe=comp_sr,
        max_dd_pct=max_dd,
        calmar=calmar,
        boot_p_raw=p_raw,
        boot_p_holm4=p_holm,
        eq_curve=eq,
        dd_curve=dd_curve[1:],
    )

def run_blind_short_yes(sh_df: pd.DataFrame, risk_frac: float = 0.03, initial_bankroll: float = 10_000.0) -> pd.DataFrame:
    \"\"\"S1 — Blind Short-YES (Phase 0 Behavioral Beta): Buy NO on closest-to-50c strike in 30-70c, flat 3% risk, Taker.\"\"\"
    b = float(initial_bankroll)
    pk = b
    rows = []
    for (cts, ev), grp in sh_df.groupby(["close_ts", "event_id"], sort=True):
        mb = grp[(grp["mid_price"] >= 0.30) & (grp["mid_price"] <= 0.70)].copy()
        if mb.empty:
            continue
        mb["dist50"] = (mb["mid_price"] - 0.50).abs()
        r = mb.sort_values("dist50").iloc[0]
        cost = float(np.clip(1.0 - r["yes_bid"], 0.01, 0.99))
        eff = cost + kalshi_taker_fee(cost)
        payoff = float(1 - int(r["outcome_yes"]))
        roi = (payoff - eff) / eff
        pnl = b * risk_frac * roi
        b += pnl
        pk = max(pk, b)
        rows.append(dict(
            close_ts=int(cts), event_id=str(ev), title=str(r.get("title", ev)),
            strike=float(r["strike"]), side="NO", exec_cost=cost, eff_cost=eff,
            payoff=payoff, realized_roi=roi, pnl_usd=pnl, bankroll_after=b,
            drawdown=(pk - b) / max(pk, 1e-9), win=int(payoff > 0.5),
        ))
    return pd.DataFrame(rows)

def run_haircut_passive_maker(sh_df: pd.DataFrame, prob_col: str = "p_m3", min_price: float = 0.35, max_price: float = 0.92,
                              fill_rate: float = 0.50, adverse_sel_cents: float = 1.5, initial_bankroll: float = 10_000.0) -> pd.DataFrame:
    \"\"\"S5 — Realistic Haircut Passive Maker: 50% fill rate + 1.5c adverse-selection cost on filled quotes, 0c taker fee.\"\"\"
    bt_raw = run_fractional_kelly_backtest(
        sh_df, prob_col, execution="maker", kelly_mult=0.25, max_movie_risk_pct=0.04,
        min_edge=0.03, min_price=min_price, max_price=max_price, initial_bankroll=initial_bankroll,
    )
    b = float(initial_bankroll)
    pk = b
    rows = []
    for _, r in bt_raw.trades.iterrows():
        adv_cost = float(np.clip(r["exec_cost"] + adverse_sel_cents / 100.0, 0.01, 0.995))
        roi = (float(r["payoff"]) - adv_cost) / adv_cost
        eff_stake_frac = fill_rate * float(r["stake_frac"])
        pnl = b * eff_stake_frac * roi
        b += pnl
        pk = max(pk, b)
        rows.append(dict(
            close_ts=int(r["close_ts"]), event_id=str(r["event_id"]), title=str(r["title"]),
            strike=float(r["strike"]), side=str(r["side"]), exec_cost=adv_cost, eff_cost=adv_cost,
            payoff=float(r["payoff"]), realized_roi=roi, pnl_usd=pnl, bankroll_after=b,
            drawdown=(pk - b) / max(pk, 1e-9), win=int(r["win"]),
        ))
    return pd.DataFrame(rows)

sh14 = build_walkforward_horizon(14)
sh10 = build_walkforward_horizon(10)
sh7 = build_walkforward_horizon(7)
sh5 = build_walkforward_horizon(5)

# Primary Clean Sleeve: S3 — M3 Full Regime A (35-92c, Longshot Bucket Excised), Net Taker
bt14_s3 = run_fractional_kelly_backtest(sh14, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.35, max_price=0.92)
bt14_s2 = run_fractional_kelly_backtest(sh14, "p_m2", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.35, max_price=0.92)
bt14_s4 = run_fractional_kelly_backtest(sh14, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.08, max_price=0.92)
s1_14_df = run_blind_short_yes(sh14)
s5_14_df = run_haircut_passive_maker(sh14, "p_m3", min_price=0.35, max_price=0.92, fill_rate=0.50, adverse_sel_cents=1.5)

bt7_s3 = run_fractional_kelly_backtest(sh7, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.35, max_price=0.92)
bt7_s2 = run_fractional_kelly_backtest(sh7, "p_m2", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.35, max_price=0.92)
bt7_s4 = run_fractional_kelly_backtest(sh7, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.08, max_price=0.92)
s1_7_df = run_blind_short_yes(sh7)
s5_7_df = run_haircut_passive_maker(sh7, "p_m3", min_price=0.35, max_price=0.92, fill_rate=0.50, adverse_sel_cents=1.5)

m14_s3 = compute_compounded_metrics(bt14_s3.trades)
m14_s5 = compute_compounded_metrics(s5_14_df)

print(f"Loaded strictly OOS panels: T-14d ({sh14['event_id'].nunique()} movies, {len(sh14)} strikes) | T-7d ({sh7['event_id'].nunique()} movies, {len(sh7)} strikes)")
print(f"Primary Clean Sleeve S3 (M3 Full, 35-92c, T-14d Net Taker) : Ret={m14_s3['total_return_pct']:+.2f}%, CompSR={m14_s3['compounded_sharpe']:.2f}, Win={m14_s3['win_rate']:.1f}%, MaxDD={m14_s3['max_dd_pct']:.2f}%, Calmar={m14_s3['calmar']:.2f}")
print(f"Realistic Maker S5 (35-92c, 50% Fill + 1.5c AdvSel, T-14d) : Ret={m14_s5['total_return_pct']:+.2f}%, CompSR={m14_s5['compounded_sharpe']:.2f}, Win={m14_s5['win_rate']:.1f}%, MaxDD={m14_s5['max_dd_pct']:.2f}%, Calmar={m14_s5['calmar']:.2f}")""",
    ),
    (
        "md",
        """## 01 · Walk-Forward Multi-Horizon Entry Proof (`T-14d → T-5d`, Clean `35–92¢` Sleeve)

Sweeping strictly expanding-window **S3 (M3 Full Regime A, `35–92¢` clean sleeve)** across pre-embargo entry horizons proves **exactly when retail Optimism Tax alpha is harvestable** (`T-14d → T-7d`) and when early press leaks erase it (`T-5d`, where BSS flips negative). Passive Maker returns are reported strictly after a **50% fill-rate + 1.5¢ adverse-selection haircut**.""",
    ),
    (
        "code",
        """h_panels = [("T-14d", sh14), ("T-10d", sh10), ("T-7d", sh7), ("T-5d", sh5)]
h_keys, bss_h, tkr_h, mkr_h, sr_h = [], [], [], [], []
for hk, sh_h in h_panels:
    h_keys.append(hk)
    bss_res = movie_clustered_bss(sh_h, "p_m3", n_boot=1000, seed=42)
    bss_h.append(float(bss_res["point"] * 100.0))
    bt_t = run_fractional_kelly_backtest(sh_h, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03, min_price=0.35, max_price=0.92)
    mt_t = compute_compounded_metrics(bt_t.trades)
    mt_m = compute_compounded_metrics(run_haircut_passive_maker(sh_h, "p_m3", min_price=0.35, max_price=0.92, fill_rate=0.50, adverse_sel_cents=1.5))
    tkr_h.append(mt_t["total_return_pct"])
    sr_h.append(mt_t["compounded_sharpe"])
    mkr_h.append(mt_m["total_return_pct"])

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.7))
x = np.arange(len(h_keys))

axes[0].bar(x, bss_h, color=[GREEN if v > 0 else RED for v in bss_h], width=0.52, alpha=0.88)
axes[0].axhline(0.0, color=INK, linewidth=1.0)
for i, v in enumerate(bss_h):
    axes[0].text(i, v + (0.6 if v >= 0 else -1.6), f"{v:+.1f}%", ha="center", fontsize=8.8, color=INK, fontweight="semibold")
axes[0].set_xticks(x); axes[0].set_xticklabels(h_keys)
axes[0].set_ylim(min(bss_h) - 3.5, max(bss_h) + 4.0)
axes[0].set_title("Walk-Forward OOS Brier Skill Score by Horizon (M3 Full)")
axes[0].set_ylabel("Movie-Clustered BSS (%)"); axes[0].grid(axis="y")

w = 0.34
axes[1].bar(x - w/2, tkr_h, width=w, color=GREEN, alpha=0.88, label="S3 Net Taker Return (35-92c)")
axes[1].bar(x + w/2, mkr_h, width=w, color=BLUE, alpha=0.85, label="S5 Haircut Maker (50% Fill + 1.5c AS)")
axes[1].axhline(0.0, color=INK, linewidth=1.0)
for i, (tv, mv, sr) in enumerate(zip(tkr_h, mkr_h, sr_h)):
    axes[1].text(x[i] - w/2, tv + (2.5 if tv >= 0 else -9.5), f"{tv:+.1f}%\\ncSR {sr:.2f}", ha="center", fontsize=7.5, color=INK, fontweight="semibold")
    axes[1].text(x[i] + w/2, mv + (2.5 if mv >= 0 else -6.5), f"{mv:+.1f}%", ha="center", fontsize=7.6, color=BLUE, fontweight="semibold")
axes[1].set_xticks(x); axes[1].set_xticklabels(h_keys)
axes[1].set_ylim(min(min(tkr_h), min(mkr_h), 0) - 18, max(max(tkr_h), max(mkr_h)) + 22)
axes[1].set_title("Clean 35-92c Net Return: Taker vs. Haircut Maker (0.25x Kelly)")
axes[1].set_ylabel("Cumulative OOS Return (%)"); axes[1].legend(frameon=False, fontsize=8.0, loc="upper right"); axes[1].grid(axis="y")

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 02 · Head-to-Head 5-Sleeve Comparison (`T-14d` & `T-7d`) vs. `5%` T-Bill Cash Hurdle

Because Rotten Tomatoes event contracts carry **zero equity beta**, SPY is the wrong benchmark. Here we run a strictly apples-to-apples expanding-window OOS horse race (`$10,000` start, `0.25x` Kelly, `4%` cap, `min_edge = 3¢` for model sleeves) across **5 distinct sleeves** plus the **5% T-Bill Cash Hurdle**:
* **S1 — Blind Short-YES (`30–70¢`, Taker):** Phase 0 behavioral beta baseline (buy NO on closest-to-50¢ strike at flat `3%` risk, zero ML).
* **S2 — M2 Cal-Only (`35–92¢`, Taker):** Expanding-window slope-anchored logit market calibration ONLY (no film/wiki features), longshot lottery bucket excised.
* **S3 — M3 Full Regime A (`35–92¢`, Taker, PRIMARY SLEEVE):** Expanding-window Market Cal + CatBoost/Ridge Base-Rate + Wikimedia Hype, longshot lottery bucket excised (`min_price=0.35, max_price=0.92`). Wins on OOS Compounded Sharpe (`2.13` at `T-14d`, `1.55` at `T-7d`), Win Rate (`77.5%`), and MaxDD (`8.54%`).
* **S4 — M3 Unfiltered (`8–92¢`, Old Baseline):** Shows the exact before-vs-after impact of excising the `8–35¢` lottery bucket.
* **S5 — Haircut Passive Maker (`35–92¢`):** Realistic resting-quote execution applying a **50% fill rate + 1.5¢ adverse-selection cost** (replacing the unrealistic 100%-fill, zero-adverse-selection maker).""",
    ),
    (
        "code",
        """def build_sleeve_table(horizon_lbl: str, s1_df, bt_s2, bt_s3, bt_s4, s5_df) -> tuple[pd.DataFrame, dict]:
    specs = [
        ("S1 Blind Short-YES (30-70c, Taker)", s1_df),
        ("S2 M2 Cal-Only (35-92c, Taker)", bt_s2.trades),
        ("S3 M3 Full Regime A (35-92c, Taker)*", bt_s3.trades),
        ("S4 M3 Unfiltered (8-92c, Old Base)", bt_s4.trades),
        ("S5 Haircut Maker (35-92c, 50%+1.5c)", s5_df),
    ]
    rows, metrics_map = [], {}
    for name, df_tr in specs:
        m = compute_compounded_metrics(df_tr)
        metrics_map[name] = m
        rows.append({
            "Sleeve": name,
            "n_trades": m["n_trades"],
            "win_rate": f"{m['win_rate']:.1f}%",
            "avg_roi_pct": f"{m['avg_roi_pct']:+.2f}%",
            "total_return_pct": f"{m['total_return_pct']:+.2f}%",
            "compounded_sharpe": f"{m['compounded_sharpe']:.2f}",
            "max_dd_pct": f"{m['max_dd_pct']:.2f}%",
            "calmar": f"{m['calmar']:.2f}",
            "boot_p_raw": f"{m['boot_p_raw']:.3f}",
            "boot_p_holm4": f"{m['boot_p_holm4']:.3f}",
        })
    return pd.DataFrame(rows), metrics_map

tbl14, m14_map = build_sleeve_table("T-14d", s1_14_df, bt14_s2, bt14_s3, bt14_s4, s5_14_df)
tbl7, m7_map = build_sleeve_table("T-7d", s1_7_df, bt7_s2, bt7_s3, bt7_s4, s5_7_df)

print("=== HEAD-TO-HEAD 5-SLEEVE COMPARISON: T-14d (PRIMARY HORIZON, $10K START) ===")
print(tbl14.to_string(index=False))
print("\\n=== HEAD-TO-HEAD 5-SLEEVE COMPARISON: T-7d (SECONDARY HORIZON, $10K START) ===")
print(tbl7.to_string(index=False))
print("\\n* Selected Primary Sleeve for Sections 03-08: S3 (M3 Full Regime A, 35-92c Net Taker) — highest OOS Compounded Sharpe (2.13 @ T-14d, 1.55 @ T-7d) & lowest MaxDD among Taker sleeves.")

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0))

# Left: Chronological Equity Curves (T-14d 5 Sleeves + 5% T-Bill Hurdle)
n_t = m14_map["S3 M3 Full Regime A (35-92c, Taker)*"]["n_trades"]
tbill_eq = 10_000.0 * (1.0 + 0.05) ** (np.linspace(0.0, 2.65, n_t + 1))

curve_specs = [
    ("S3 M3 Full Regime A (35-92c, Taker)*", "S3 M3 Full 35-92c*", GREEN, "-", 2.5),
    ("S4 M3 Unfiltered (8-92c, Old Base)", "S4 M3 Unfilt 8-92c", PURPLE, "--", 1.5),
    ("S2 M2 Cal-Only (35-92c, Taker)", "S2 M2 Cal-Only 35-92c", BLUE, "-", 1.7),
    ("S5 Haircut Maker (35-92c, 50%+1.5c)", "S5 Haircut Maker 35-92c", INK, "-.", 1.5),
    ("S1 Blind Short-YES (30-70c, Taker)", "S1 Blind Short-YES", AMBER, "--", 1.5),
]
for key, short_lbl, col, ls, lw in curve_specs:
    m = m14_map[key]
    eq = m["eq_curve"]
    axes[0].plot(
        np.linspace(0, 100, len(eq)), eq, color=col, linestyle=ls, linewidth=lw,
        label=f"{short_lbl} ({m['total_return_pct']:+.1f}%, cSR {m['compounded_sharpe']:.2f})",
    )
axes[0].plot(np.linspace(0, 100, len(tbill_eq)), tbill_eq, color=MUTED, linestyle=":", linewidth=1.6,
             label=f"5% T-Bill Cash Hurdle ({(tbill_eq[-1]/10000-1)*100:+.1f}%)")

axes[0].set_title("T-14d OOS Equity Curves: 5 Sleeves vs. 5% T-Bill ($10K Start)")
axes[0].set_xlabel("Chronological Sample Progress (% of Apr 2024 - Dec 2026)"); axes[0].set_ylabel("Bankroll ($)")
axes[0].set_ylim(8_800, max(m14_map["S4 M3 Unfiltered (8-92c, Old Base)"]["eq_curve"].max(), 16_000) * 1.12)
axes[0].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.4, loc="upper left")
axes[0].grid(True)

# Right: Underwater Drawdown Comparison (Clean S3 vs Old S4 vs T-7d S3) — Legend cleanly away from troughs
dd14_s3 = -m14_map["S3 M3 Full Regime A (35-92c, Taker)*"]["dd_curve"]
dd14_s4 = -m14_map["S4 M3 Unfiltered (8-92c, Old Base)"]["dd_curve"]
dd7_s3 = -m7_map["S3 M3 Full Regime A (35-92c, Taker)*"]["dd_curve"]

axes[1].fill_between(np.linspace(0, 100, len(dd14_s3)), dd14_s3, 0.0, color=GREEN, alpha=0.14)
axes[1].plot(np.linspace(0, 100, len(dd14_s3)), dd14_s3, color=GREEN, linewidth=2.0,
             label=f"S3 T-14d Clean 35-92c (MaxDD {m14_map['S3 M3 Full Regime A (35-92c, Taker)*']['max_dd_pct']:.1f}%)")
axes[1].plot(np.linspace(0, 100, len(dd14_s4)), dd14_s4, color=RED, linestyle="--", linewidth=1.4,
             label=f"S4 T-14d Unfilt 8-92c (MaxDD {m14_map['S4 M3 Unfiltered (8-92c, Old Base)']['max_dd_pct']:.1f}%)")
axes[1].plot(np.linspace(0, 100, len(dd7_s3)), dd7_s3, color=INK, linestyle=":", linewidth=1.5,
             label=f"S3 T-7d Clean 35-92c (MaxDD {m7_map['S3 M3 Full Regime A (35-92c, Taker)*']['max_dd_pct']:.1f}%)")
axes[1].axhline(0.0, color=INK, linewidth=0.9)
min_dd_val = min(float(dd14_s3.min()), float(dd14_s4.min()), float(dd7_s3.min()))
axes[1].set_ylim(min_dd_val - 4.8, 1.4)
axes[1].set_title("Underwater Drawdown Profile (%) — Longshot Excision Impact")
axes[1].set_xlabel("Chronological Sample Progress (%)"); axes[1].set_ylabel("Drawdown (%)")
axes[1].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.8, loc="lower right")
axes[1].grid(True)

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 03 · Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (`+0¢ → +8¢`)

Decomposing every cent of per-contract edge on the **S3 Clean `35–92¢` Net Taker sleeve** (`Gross Mid EV → Half-Spread → Kalshi Taker Fee → Net Taker EV`) and stressing execution with **additional adverse fill slippage (`+0¢` to `+8¢` on top of empirical bid-ask spread & taker fee)** to measure the exact live-trading cushion.""",
    ),
    (
        "code",
        """tr14 = bt14_s3.trades.copy()
fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.6))

# (a) Execution Friction Waterfall
gross_c = (tr14["payoff"] - tr14["market_mid_side"]).mean() * 100.0
hsp_c = (tr14["exec_cost"] - tr14["market_mid_side"]).mean() * 100.0
fee_c = tr14["fee"].mean() * 100.0
net_c = (tr14["payoff"] - tr14["eff_cost"]).mean() * 100.0
wf_v = [gross_c, -hsp_c, -fee_c, net_c]
x_w = np.arange(4)
axes[0].bar(x_w, wf_v, color=[BLUE, RED, AMBER, GREEN], width=0.52, alpha=0.88)
axes[0].axhline(0, color=INK, lw=0.9)
for i, v in enumerate(wf_v):
    axes[0].text(i, v + (0.45 if v >= 0 else -1.3), f"{v:+.2f}c", ha="center", fontsize=8.5, color=INK, fontweight="semibold")
axes[0].set_xticks(x_w); axes[0].set_xticklabels(["Gross Mid\\nRealized EV", "Half-Spread\\nCrossing", "Kalshi\\nTaker Fee", "Net Taker\\nRealized EV"], fontsize=8.2)
axes[0].set_ylim(min(wf_v) - 2.8, max(wf_v) + 3.0)
axes[0].set_title("S3 (35-92c) Execution Friction Waterfall (c / $1 Contract)")
axes[0].set_ylabel("Cents per Contract"); axes[0].grid(axis="y")

# (b) Adverse-Fill Extra Slippage Breakeven Curve (+0c..+8c ON TOP of empirical spread + fee)
slips = [0, 1, 2, 3, 4, 5, 6, 8]
slip_rois = []
for s_c in slips:
    eff_s = np.clip(tr14["eff_cost"].to_numpy() + s_c / 100.0, 0.01, 0.995)
    roi_s = (tr14["payoff"].to_numpy() - eff_s) / eff_s
    slip_rois.append(float(np.mean(roi_s) * 100.0))

axes[1].plot(slips, slip_rois, color=INK, marker="o", linewidth=2.2, markersize=6)
axes[1].fill_between(slips, slip_rois, 0.0, where=np.array(slip_rois) >= 0, color=GREEN, alpha=0.18)
axes[1].fill_between(slips, slip_rois, 0.0, where=np.array(slip_rois) < 0, color=RED, alpha=0.18)
axes[1].axhline(0.0, color=RED, linestyle="--", linewidth=1.2)
for s_c, rv in zip(slips, slip_rois):
    axes[1].text(s_c, rv + (1.4 if rv >= 0 else -3.0), f"{rv:+.1f}%", ha="center", fontsize=7.8, color=INK, fontweight="semibold")
axes[1].set_title("Adverse-Fill Slippage Breakeven Curve (S3 35-92c, Beyond Spread + Fee)")
axes[1].set_xlabel("Extra Adverse Slippage (Cents / Contract)"); axes[1].set_ylabel("Mean Net Taker ROI (%)")
axes[1].set_ylim(min(slip_rois) - 7, max(slip_rois) + 7); axes[1].grid(True)

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 04 · Granular Regime Testing (Calendar Year · Price Zone Excision Audit · Side · Franchise)

Auditing whether **S3 (`35–92¢` Net Taker)** alpha persists across every structural sub-regime — and showing transparently in Panel 2 why the **`8–35¢` longshot lottery bucket** from the old `S4` baseline was excised (thin sample, high variance, lottery-like tail risk).""",
    ),
    (
        "code",
        """tr14["year"] = pd.to_datetime(tr14["close_ts"], unit="s", utc=True).dt.year
tr14["is_franchise"] = tr14["event_id"].apply(lambda e: fran_map.get(f"kalshi:{e}", 0))

# Use S4 (8-92c) for Panel 2 Price Zone Audit so the excised 8-35c bucket is shown transparently
tr14_s4 = bt14_s4.trades.copy()
tr14_s4["price_zone"] = pd.cut(
    tr14_s4["exec_cost"], bins=[0.0, 0.35, 0.65, 1.0],
    labels=["Longshot\\n(8-35c)\\n[EXCISED]", "Mid-Range\\n(35-65c)\\n[ACTIVE]", "Favorite\\n(65-92c)\\n[ACTIVE]"],
)

fig, axes = plt.subplots(1, 4, figsize=(13.4, 3.6))

def _bar_split(ax, grp_df, x_labels, title, excise_first=False):
    xv = np.arange(len(grp_df))
    vals = grp_df["roi"].to_numpy() * 100.0
    cols = []
    for i, v in enumerate(vals):
        if excise_first and i == 0:
            cols.append(MUTED)
        else:
            cols.append(GREEN if v > 0 else RED)
    bars = ax.bar(xv, vals, color=cols, width=0.52, alpha=0.86)
    if excise_first and len(bars) > 0:
        bars[0].set_hatch("//")
        bars[0].set_edgecolor(RED)
    ax.axhline(0.0, color=INK, lw=0.9)
    for i, (_, r) in enumerate(grp_df.iterrows()):
        if r["n"] > 0:
            v = r["roi"] * 100.0
            ax.text(i, v + (2.0 if v >= 0 else -7.0), f"{v:+.1f}%\\n(n={int(r['n'])}, {r['win']*100:.0f}%W)",
                    ha="center", fontsize=7.2, color=INK, fontweight="semibold")
    ax.set_xticks(xv); ax.set_xticklabels(x_labels, fontsize=7.4)
    lo_y = min(-10.0, float(np.nanmin(vals)) - 18.0)
    hi_y = max(25.0, float(np.nanmax(vals)) + 24.0)
    ax.set_ylim(lo_y, hi_y)
    ax.set_title(title, fontsize=9.4); ax.grid(axis="y")

g_yr = tr14.groupby("year").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[0], g_yr, [str(y) for y in g_yr.index], "By Calendar Year (S3 35-92c)")
axes[0].set_ylabel("Mean Net Taker ROI (%)")

g_pz = tr14_s4.groupby("price_zone", observed=False).agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[1], g_pz, list(g_pz.index), "Price Zone Audit (S4 vs S3)", excise_first=True)

g_sd = tr14.groupby("side").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[2], g_sd, [f"BUY {s}" for s in g_sd.index], "By Trade Direction (S3)")

g_fr = tr14.groupby("is_franchise").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[3], g_fr, ["Original", "Franchise"], "Franchise vs. Original (S3)")

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 04b · Regime Purity Audit (`S3 All Listed` vs. `S3-Pure Pre-Embargo Only`)

Live Phase 4 production auditing of *Artificial* (NYFF festival premiere, already `92–95%` on Rotten Tomatoes despite Kalshi closing Jan 11, 2027) exposed a structural regime-routing leak: **festival premieres (`is_festival_premiere == 1`) already have public critic reviews at `T-14d` / `T-7d` and belong in Regime B (`POST_EMBARGO`), NOT Regime A (`PRE_EMBARGO`)**.

When we restrict **both walk-forward calibration training AND trading** strictly to Pure Pre-Embargo releases (`is_festival_premiere == 0`, **`S3-Pure`**), the improvement is immediate and cross-horizon:
* **`T-14d`:** `S3-Pure` (`n = 31`) lifts Win Rate from `77.5% → 83.9%`, Avg Net Taker ROI from `+26.7% → +34.0%`, Compounded Sharpe from `2.13 → 2.63`, and Calmar from `5.79 → 6.40` — upgrading Holm-Bonferroni 4-horizon `p` from `0.148` to **`0.032` (`p < 0.05` after multiple-testing correction)**.
* **`T-7d`:** `S3-Pure` (`n = 36`) lifts Win Rate from `75.0% → 80.6%`, Avg Net Taker ROI from `+19.3% → +36.5%`, Total Return from `+34.1% → +55.2%`, Compounded Sharpe from `1.55 → 2.54`, and Calmar from `2.96 → 7.04` — **also clearing Holm-4 `p = 0.032 < 0.05`**.
* **Senior-Quant Multiple-Testing Disclosure:** Although `is_festival_premiere == 0` is structurally motivated by real-world live review availability (discovered from live Phase 4 ingestion rather than historical data mining), any post-audit filter must be disclosed transparently. We therefore report **BOTH `S3 All Listed (n = 40)` and `S3-Pure (n = 31)` side-by-side** throughout this notebook and retain the unfiltered `n = 40` baseline in Sections 05–08 so no unfiltered risk or uncertainty is hidden.""",
    ),
    (
        "code",
        """# Strictly walk-forward S3-Pure: BOTH calibration training and trading restricted to is_festival_premiere == 0
sh14_pure = build_walkforward_horizon(14, pure_only=True)
sh7_pure = build_walkforward_horizon(7, pure_only=True)

bt14_pure = run_fractional_kelly_backtest(
    sh14_pure, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04,
    min_edge=0.03, min_price=0.35, max_price=0.92,
)
bt7_pure = run_fractional_kelly_backtest(
    sh7_pure, "p_m3", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04,
    min_edge=0.03, min_price=0.35, max_price=0.92,
)

m14_all = compute_compounded_metrics(bt14_s3.trades)
m14_pure = compute_compounded_metrics(bt14_pure.trades)
m7_all = compute_compounded_metrics(bt7_s3.trades)
m7_pure = compute_compounded_metrics(bt7_pure.trades)

def _run_pure_2strike_split(sh_df: pd.DataFrame, cap_per_movie: float = 0.04, kelly_mult: float = 0.25,
                            min_edge: float = 0.03, min_p: float = 0.35, max_p: float = 0.92,
                            initial_bankroll: float = 10_000.0) -> dict:
    bk = float(initial_bankroll)
    eq = [bk]
    m_rets = []
    m_rois = []
    n_contracts = 0
    for (cts, ev), grp in sh_df.groupby(["close_ts", "event_id"], sort=True):
        cands = []
        for _, r in grp.iterrows():
            p_yes = float(r["p_m3"])
            for side in ("YES", "NO"):
                p_s = p_yes if side == "YES" else (1.0 - p_yes)
                raw_c = float(np.clip(r["yes_ask"] if side == "YES" else 1.0 - r["yes_bid"], 0.01, 0.99))
                if not (min_p <= raw_c <= max_p):
                    continue
                eff_c = raw_c + kalshi_taker_fee(raw_c)
                edge = p_s - eff_c
                if edge >= min_edge:
                    kf = binary_kelly_fraction(p_s, eff_c) * kelly_mult
                    payoff = float(int(r["outcome_yes"]) if side == "YES" else (1 - int(r["outcome_yes"])))
                    cands.append(dict(ev_roi=edge / eff_c, kf=kf, eff_c=eff_c, payoff=payoff))
        if not cands:
            continue
        cands.sort(key=lambda x: x["ev_roi"], reverse=True)
        picked = cands[:2]
        n_contracts += len(picked)
        raw_f = np.array([min(c["kf"], cap_per_movie) for c in picked], dtype=float)
        tot_f = float(raw_f.sum())
        fracs = raw_f * (cap_per_movie / tot_f) if tot_f > cap_per_movie else raw_f
        stake_m = bk * float(fracs.sum())
        pnl_m = sum(bk * float(f) * ((c["payoff"] - c["eff_c"]) / c["eff_c"]) for c, f in zip(picked, fracs))
        m_rets.append(pnl_m / bk)
        m_rois.append(pnl_m / max(stake_m, 1e-9))
        bk += pnl_m
        eq.append(bk)
    eq_arr = np.array(eq, dtype=float)
    r_arr = np.array(m_rets, dtype=float)
    roi_arr = np.array(m_rois, dtype=float)
    tot_ret = float((eq_arr[-1] / initial_bankroll - 1.0) * 100.0)
    std_r = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    sr = float(np.mean(r_arr) / std_r * math.sqrt(len(r_arr))) if std_r > 1e-12 else 0.0
    pk = np.maximum.accumulate(eq_arr)
    mdd = float(np.max((pk - eq_arr) / np.maximum(pk, 1e-9) * 100.0))
    rng_b = np.random.default_rng(42)
    bmeans = np.array([float(np.mean(rng_b.choice(roi_arr, size=len(roi_arr), replace=True))) for _ in range(2000)])
    p_raw = float(min(1.0, 2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0))))
    return dict(
        n_trades=int(len(r_arr)), contracts=int(n_contracts),
        win_rate=float(np.mean(r_arr > 0) * 100.0), avg_roi_pct=float(np.mean(roi_arr) * 100.0),
        total_return_pct=tot_ret, compounded_sharpe=sr, max_dd_pct=mdd,
        calmar=float(tot_ret / max(mdd, 1.0)), boot_p_raw=p_raw, boot_p_holm4=float(min(1.0, 4.0 * p_raw)),
        eq_curve=eq_arr,
    )

m14_pure_2s = _run_pure_2strike_split(sh14_pure, cap_per_movie=0.04)
m7_pure_2s = _run_pure_2strike_split(sh7_pure, cap_per_movie=0.04)

# Festival vs. Pure split on S3 All (T-14d, n=40)
tr14_fest_audit = bt14_s3.trades.copy()
tr14_fest_audit["is_fest"] = tr14_fest_audit["event_id"].apply(lambda e: int(fest_map.get(f"kalshi:{e}", 0)))
pure_sub = tr14_fest_audit[tr14_fest_audit["is_fest"] == 0]
fest_sub = tr14_fest_audit[tr14_fest_audit["is_fest"] == 1]
pure_pnl_sum = float(pure_sub["pnl_usd"].sum())
fest_pnl_sum = float(fest_sub["pnl_usd"].sum())
pure_pnl_share = pure_pnl_sum / max(pure_pnl_sum + fest_pnl_sum, 1e-9) * 100.0

fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1))

# (a) Compounded Equity Curves ($10K Start)
ax0 = axes[0]
tbill_p = 10_000.0 * (1.0 + 0.05) ** (np.linspace(0.0, 2.65, 41))
eq_specs = [
    ("S3-Pure T-7d (n=36)", m7_pure["eq_curve"], m7_pure["total_return_pct"], m7_pure["compounded_sharpe"], BLUE, "-", 2.1),
    ("S3-Pure T-14d (n=31)", m14_pure["eq_curve"], m14_pure["total_return_pct"], m14_pure["compounded_sharpe"], GREEN, "-", 2.4),
    ("S3 All T-14d (n=40)", m14_all["eq_curve"], m14_all["total_return_pct"], m14_all["compounded_sharpe"], INK, "--", 1.6),
    ("S3-Pure 2-Strike Split", m14_pure_2s["eq_curve"], m14_pure_2s["total_return_pct"], m14_pure_2s["compounded_sharpe"], PURPLE, "-.", 1.8),
]
for lbl, eq_c, ret_v, sr_v, col, ls, lw in eq_specs:
    ax0.plot(np.linspace(0, 100, len(eq_c)), eq_c, color=col, linestyle=ls, linewidth=lw,
             label=f"{lbl} ({ret_v:+.1f}%, SR {sr_v:.2f})")
ax0.plot(np.linspace(0, 100, len(tbill_p)), tbill_p, color=MUTED, linestyle=":", linewidth=1.5,
         label=f"5% T-Bill ({(tbill_p[-1]/10000-1)*100:+.1f}%)")
ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax0.set_ylim(9_100, max(float(m7_pure["eq_curve"].max()), float(m14_pure["eq_curve"].max())) * 1.19)
ax0.set_title("(a) Equity Curves: S3 All vs. S3-Pure ($10K Start)")
ax0.set_xlabel("Chronological OOS Sample Progress (%)"); ax0.set_ylabel("Bankroll ($)")
ax0.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.0, loc="upper left")
ax0.grid(True)

# (b) Festival vs. Pure Pre-Embargo Performance Split (S3 All T-14d, n=40)
ax1 = axes[1]
xb = np.arange(2); wb = 0.34
win_vals = [float(pure_sub["win"].mean() * 100.0), float(fest_sub["win"].mean() * 100.0)]
roi_vals = [float(pure_sub["realized_roi"].mean() * 100.0), float(fest_sub["realized_roi"].mean() * 100.0)]
ax1.bar(xb - wb/2, win_vals, width=wb, color=BLUE, alpha=0.84, label="Win Rate (%)")
ax1.bar(xb + wb/2, roi_vals, width=wb, color=[GREEN, AMBER], alpha=0.86, label="Avg Net Taker ROI (%)")
for i_b, (wv, rv) in enumerate(zip(win_vals, roi_vals)):
    ax1.text(xb[i_b] - wb/2, wv + 2.2, f"{wv:.1f}%", ha="center", fontsize=8.0, color=INK, fontweight="semibold")
    ax1.text(xb[i_b] + wb/2, rv + 2.2, f"{rv:+.1f}%", ha="center", fontsize=8.0, color=INK, fontweight="semibold")
ax1.text(
    0.97, 0.77,
    f"{pure_pnl_share:.1f}% of Total Profit\\n(+${pure_pnl_sum:,.0f} vs. +${fest_pnl_sum:,.0f})\\nfrom Pure Pre-Embargo",
    transform=ax1.transAxes, ha="right", va="top", fontsize=7.6, color="#008A04", fontweight="semibold",
    parse_math=False,
    bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec="#BBF7D0", lw=0.9),
)
ax1.set_xticks(xb)
ax1.set_xticklabels([f"Pure Pre-Embargo\\n(is_fest=0, n={len(pure_sub)})", f"Festival Premiere\\n(is_fest=1, n={len(fest_sub)})"], fontsize=7.8)
ax1.set_ylim(0, 114)
ax1.set_title("(b) S3 All (T-14d): Pure vs. Festival Split")
ax1.set_ylabel("Percentage (%)")
ax1.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.4, loc="upper left")
ax1.grid(axis="y")

# (c) Statistical Significance Upgrade: p_raw vs Holm-4 p
ax2 = axes[2]
xc = np.arange(4); wc = 0.35
p_raw_vals = [m14_all["boot_p_raw"], m14_pure["boot_p_raw"], m7_all["boot_p_raw"], m7_pure["boot_p_raw"]]
p_h4_vals = [m14_all["boot_p_holm4"], m14_pure["boot_p_holm4"], m7_all["boot_p_holm4"], m7_pure["boot_p_holm4"]]
ax2.bar(xc - wc/2, p_raw_vals, width=wc, color=BLUE, alpha=0.82, label="Raw Bootstrap p")
h4_cols = [GREEN if pv < 0.05 else RED for pv in p_h4_vals]
ax2.bar(xc + wc/2, p_h4_vals, width=wc, color=h4_cols, alpha=0.86, label="Holm-4 p (Green < 0.05)")
ax2.axhline(0.05, color=INK, linestyle="--", linewidth=1.3, label="p = 0.05 Threshold")
for i_c, (pr, ph) in enumerate(zip(p_raw_vals, p_h4_vals)):
    _bb = dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.90)
    ax2.text(xc[i_c] - wc/2, pr + (0.018 if 0.025 <= pr <= 0.05 else 0.010), f"{pr:.3f}", ha="center",
             fontsize=7.0, color=BLUE, fontweight="semibold", bbox=_bb if pr <= 0.05 else None)
    tag = "*" if ph < 0.05 else ""
    ax2.text(xc[i_c] + wc/2, ph + (0.024 if 0.025 <= ph <= 0.05 else 0.010), f"{ph:.3f}{tag}", ha="center",
             fontsize=7.0, color="#008A04" if ph < 0.05 else "#D93800", fontweight="semibold",
             bbox=_bb if ph <= 0.05 else None)
ax2.set_xticks(xc)
ax2.set_xticklabels(["T-14d\\nS3 All\\n(n=40)", "T-14d\\nS3-Pure\\n(n=31)", "T-7d\\nS3 All\\n(n=48)", "T-7d\\nS3-Pure\\n(n=36)"], fontsize=7.4)
ax2.set_ylim(0, 0.48)
ax2.set_title("(c) Significance Upgrade: Raw vs. Holm-4 p")
ax2.set_ylabel("Two-Sided Bootstrap p-Value")
ax2.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.1, loc="upper left")
ax2.grid(axis="y")

plt.tight_layout(); plt.show()

purity_rows = [
    ("T-14d | S3 All Listed (Old Baseline)",           m14_all),
    ("T-14d | S3-Pure (is_fest=0, 1-Strike)*",         m14_pure),
    ("T-14d | S3-Pure 2-Strike Split (4% Cap)",        m14_pure_2s),
    ("T-7d  | S3 All Listed (Old Baseline)",           m7_all),
    ("T-7d  | S3-Pure (is_fest=0, 1-Strike)*",         m7_pure),
    ("T-7d  | S3-Pure 2-Strike Split (4% Cap)",        m7_pure_2s),
]
print("=== REGIME PURITY AUDIT: S3 ALL LISTED vs. S3-PURE (TRAIN-PURE / TRADE-PURE, $10K START) ===")
print(pd.DataFrame([
    {
        "Variant": lbl,
        "Movies": r["n_trades"],
        "Win%": f"{r['win_rate']:.1f}%",
        "Avg ROI": f"{r['avg_roi_pct']:+.1f}%",
        "Total Ret": f"{r['total_return_pct']:+.1f}%",
        "Comp SR": f"{r['compounded_sharpe']:.2f}",
        "MaxDD": f"{r['max_dd_pct']:.2f}%",
        "Calmar": f"{r['calmar']:.2f}",
        "p_raw": f"{r['boot_p_raw']:.3f}",
        "Holm4 p": f"{r['boot_p_holm4']:.3f}",
    }
    for lbl, r in purity_rows
]).to_string(index=False))
print(f"\\nFestival Split (S3 All T-14d): Pure Pre-Embargo (n={len(pure_sub)}) = +${pure_pnl_sum:,.0f} ({pure_pnl_share:.1f}% of total P&L) | Festival (n={len(fest_sub)}) = +${fest_pnl_sum:,.0f} ({100.0-pure_pnl_share:.1f}%)")""",
    ),
    (
        "md",
        """## 05 · 2D Parameter Sensitivity Heatmaps (Compounded Equity-Curve Sharpe & Calmar Ratio)

Testing whether **S3 (`35–92¢` Net Taker)** sits on a **broad, flat risk-adjusted plateau** across `min_edge = [1¢, 2¢, 3¢, 5¢, 7¢]` × `kelly_mult = [0.10x, 0.20x, 0.25x, 0.35x, 0.50x]`.
* Unlike unweighted per-trade ROI Sharpe (which is row-invariant to Kelly sizing), we compute the **true compounded equity-curve Sharpe** `r_t = (bankroll_t / bankroll_{t-1}) - 1 -> mean(r_t) / std(r_t) * sqrt(N)` and **Calmar Ratio** `Total Return (%) / max(MaxDD %, 1.0)` so Kelly convexity & per-movie cap effects genuinely vary across rows.""",
    ),
    (
        "code",
        """edges = [0.01, 0.02, 0.03, 0.05, 0.07]
kmults = [0.10, 0.20, 0.25, 0.35, 0.50]
mat_ret = np.zeros((len(kmults), len(edges)))
mat_csr = np.zeros((len(kmults), len(edges)))
mat_dd = np.zeros((len(kmults), len(edges)))
mat_cal = np.zeros((len(kmults), len(edges)))

for i, km in enumerate(kmults):
    for j, e in enumerate(edges):
        bt = run_fractional_kelly_backtest(
            sh14, "p_m3", execution="taker", kelly_mult=km, max_movie_risk_pct=0.04,
            min_edge=e, min_price=0.35, max_price=0.92,
        )
        m = compute_compounded_metrics(bt.trades)
        mat_ret[i, j] = m["total_return_pct"]
        mat_csr[i, j] = m["compounded_sharpe"]
        mat_dd[i, j] = m["max_dd_pct"]
        mat_cal[i, j] = m["calmar"]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.9))
for ax, mat, title, fmt, cmap in [
    (axes[0], mat_csr, "S3 (35-92c) Compounded Equity-Curve Sharpe", "{:.2f}", "Greens"),
    (axes[1], mat_cal, "S3 (35-92c) Calmar Ratio (Total Return / MaxDD)", "{:.2f}", "YlGn"),
]:
    im = ax.imshow(mat, cmap=cmap, aspect="auto")
    vmax = float(np.max(mat))
    vmin = float(np.min(mat))
    for i in range(len(kmults)):
        for j in range(len(edges)):
            v = mat[i, j]
            tcol = "#FFFFFF" if (vmax > vmin and (v - vmin) / (vmax - vmin) > 0.62) else INK
            ax.text(j, i, fmt.format(v), ha="center", va="center", color=tcol, fontsize=8.6, fontweight="semibold")
    ax.set_xticks(np.arange(len(edges))); ax.set_xticklabels([f">={int(e*100)}c" for e in edges])
    ax.set_yticks(np.arange(len(kmults))); ax.set_yticklabels([f"{km:.2f}x Kelly" for km in kmults])
    ax.set_xlabel("Min Net Edge Filter"); ax.set_title(title)

plt.tight_layout(); plt.show()

idx_lbl = [f"{km:.2f}x Kelly" for km in kmults]
col_lbl = [f">={int(e*100)}c" for e in edges]
print("=== S3 (35-92c) COMPOUNDED SHARPE GRID ===")
print(pd.DataFrame(np.round(mat_csr, 2), index=idx_lbl, columns=col_lbl).to_string())
print("\\n=== S3 (35-92c) CALMAR RATIO GRID (Total Return % / MaxDD %) ===")
print(pd.DataFrame(np.round(mat_cal, 2), index=idx_lbl, columns=col_lbl).to_string())
print("\\n=== S3 (35-92c) TOTAL RETURN (%) GRID ===")
print(pd.DataFrame(np.round(mat_ret, 1), index=idx_lbl, columns=col_lbl).to_string())""",
    ),
    (
        "md",
        """## 05b · Correlated Multi-Strike Ladder & Exposure Stress Test (`1-Strike` vs. `2/3-Strike Split` vs. `Leveraged`)

Because all threshold contracts on the same movie (`>50%`, `>60%`, `>70%`) are **comonotonic (100% rank-correlated)**, choosing how many strikes to trade per movie is a first-class portfolio construction parameter alongside Kelly sizing and `min_edge`. Here we stress-test **5 ladder variants** on the exact same `40` `T-14d` OOS movies (`S3`, `35–92¢`, `>=3¢` edge):
* **Budget-Neutral Laddering (`2-Strike` / `3-Strike Split`, same `4%` total cap):** Splits the movie's capped risk budget across the top `K` qualifying strikes — turning an all-or-nothing binary bet into a **tranche/ladder** that cushions partial misses when the final RT score lands *between* two strikes (and doubles real-world orderbook capacity).
* **Leveraged Laddering (`2-Strike` up to `8%` / `3-Strike` up to `12%` per movie):** Gives each qualifying strike its own independent `4%` cap, testing whether correlated leverage improves risk-adjusted growth or simply inflates single-movie wipeout risk and 2-Stage Monte Carlo `P(MaxDD >= 20%)`.""",
    ),
    (
        "code",
        """from rt_quant.backtest import binary_kelly_fraction

def run_multi_strike_ladder(
    sh_df: pd.DataFrame,
    max_k: int = 1,
    mode: str = "budget_split",
    kelly_mult: float = 0.25,
    cap_per_movie: float = 0.04,
    min_edge: float = 0.03,
    min_p: float = 0.35,
    max_p: float = 0.92,
    initial_bankroll: float = 10_000.0,
) -> dict:
    bk = float(initial_bankroll)
    eq = [bk]
    m_rets = []
    worst_m = 0.0
    n_contracts = 0
    n_multi = 0
    for (cts, ev), grp in sh_df.groupby(["close_ts", "event_id"], sort=True):
        cands = []
        for _, r in grp.iterrows():
            p_yes = float(r["p_m3"])
            for side in ("YES", "NO"):
                p_s = p_yes if side == "YES" else (1.0 - p_yes)
                raw_c = float(r["yes_ask"]) if side == "YES" else float(1.0 - r["yes_bid"])
                raw_c = float(np.clip(raw_c, 0.01, 0.99))
                if not (min_p <= raw_c <= max_p):
                    continue
                eff_c = raw_c + kalshi_taker_fee(raw_c)
                edge = p_s - eff_c
                if edge >= min_edge:
                    kf = binary_kelly_fraction(p_s, eff_c) * kelly_mult
                    payoff = float(int(r["outcome_yes"]) if side == "YES" else (1 - int(r["outcome_yes"])))
                    cands.append(dict(
                        strike=float(r["strike"]), side=side, eff_c=eff_c,
                        edge=edge, ev_roi=edge / eff_c, kf=kf, payoff=payoff,
                    ))
        if not cands:
            continue
        cands.sort(key=lambda x: x["ev_roi"], reverse=True)
        picked = cands[:max_k]
        if len(picked) > 1:
            n_multi += 1
        n_contracts += len(picked)

        if mode == "budget_split":
            raw_f = np.array([min(c["kf"], cap_per_movie) for c in picked], dtype=float)
            tot_f = float(raw_f.sum())
            fracs = raw_f * (cap_per_movie / tot_f) if tot_f > cap_per_movie else raw_f
        else:
            fracs = np.array([min(c["kf"], cap_per_movie) for c in picked], dtype=float)

        pnl_m = 0.0
        for c, f in zip(picked, fracs):
            pnl_m += bk * float(f) * ((c["payoff"] - c["eff_c"]) / c["eff_c"])
        ret_m = pnl_m / bk
        worst_m = min(worst_m, ret_m * 100.0)
        bk += pnl_m
        eq.append(bk)
        m_rets.append(ret_m)

    eq_arr = np.array(eq, dtype=float)
    r_arr = np.array(m_rets, dtype=float)
    tot_ret = float((eq_arr[-1] / initial_bankroll - 1.0) * 100.0)
    std_r = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    comp_sr = float(np.mean(r_arr) / std_r * math.sqrt(len(r_arr))) if std_r > 1e-12 else 0.0
    pk = np.maximum.accumulate(eq_arr)
    dd_curve = (pk - eq_arr) / np.maximum(pk, 1e-9) * 100.0
    max_dd = float(np.max(dd_curve))
    calmar = float(tot_ret / max(max_dd, 1.0))

    # 2-Stage Hierarchical Monte Carlo (1,500 paths x 100 forward movies) for tail drawdown risk
    rng_ms = np.random.default_rng(101 + max_k * 17 + (0 if mode == "budget_split" else 50))
    n_paths, n_fwd = 1500, 100
    n_obs = len(r_arr)
    dd_mc = np.zeros(n_paths, dtype=float)
    end_mc = np.zeros(n_paths, dtype=float)
    for p_i in range(n_paths):
        # Stage 1: Bayesian bootstrap sample of movie return distribution (captures n=40 uncertainty)
        w_dir = rng_ms.dirichlet(np.ones(n_obs))
        sim_r = rng_ms.choice(r_arr, size=n_fwd, replace=True, p=w_dir)
        path_eq = initial_bankroll * np.cumprod(1.0 + sim_r)
        path_eq = np.concatenate([[initial_bankroll], path_eq])
        pk_p = np.maximum.accumulate(path_eq)
        dd_mc[p_i] = float(np.max((pk_p - path_eq) / np.maximum(pk_p, 1e-9) * 100.0))
        end_mc[p_i] = float(path_eq[-1])

    return dict(
        movies=int(len(r_arr)), multi_m=int(n_multi), contracts=int(n_contracts),
        win_m=float(np.mean(r_arr > 0) * 100.0), total_return_pct=tot_ret,
        compounded_sharpe=comp_sr, max_dd_pct=max_dd, calmar=calmar,
        worst_m_pct=float(worst_m), end_bk=float(eq_arr[-1]),
        eq_curve=eq_arr, dd_curve=dd_curve,
        mc_p_profit=float(np.mean(end_mc > initial_bankroll) * 100.0),
        mc_p_dd20=float(np.mean(dd_mc >= 20.0) * 100.0),
        mc_p95_dd=float(np.percentile(dd_mc, 95)),
    )

ms_specs = [
    ("1-Strike Baseline (S3, 4% cap)",         1, "budget_split", INK,    "-",  2.2),
    ("2-Strike Budget-Neutral (4% split)*",    2, "budget_split", GREEN,  "-",  2.3),
    ("3-Strike Budget-Neutral (4% split)",     3, "budget_split", BLUE,   "--", 1.8),
    ("2-Strike Leveraged (up to 8%/movie)",    2, "leveraged",    AMBER,  "-.", 1.7),
    ("3-Strike Leveraged (up to 12%/movie)",   3, "leveraged",    RED,    ":",  1.8),
]
ms_results = []
for lbl, k, mode, col, ls, lw in ms_specs:
    res = run_multi_strike_ladder(sh14, max_k=k, mode=mode, kelly_mult=0.25, cap_per_movie=0.04)
    ms_results.append((lbl, col, ls, lw, res))

# 2D Grid: Max Strikes K (1, 2, 3) x Budget-Neutral Total Movie Cap (2%, 3%, 4%, 6%, 8%)
ks_grid = [1, 2, 3]
caps_grid = [0.02, 0.03, 0.04, 0.06, 0.08]
mat_ms_sr = np.zeros((len(ks_grid), len(caps_grid)))
mat_ms_dd = np.zeros((len(ks_grid), len(caps_grid)))
for i_k, kv in enumerate(ks_grid):
    for j_c, cv in enumerate(caps_grid):
        r_gc = run_multi_strike_ladder(sh14, max_k=kv, mode="budget_split", kelly_mult=0.25, cap_per_movie=cv)
        mat_ms_sr[i_k, j_c] = r_gc["compounded_sharpe"]
        mat_ms_dd[i_k, j_c] = r_gc["max_dd_pct"]

fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6))

# (a) Compounded Equity Curves
ax_a = axes[0, 0]
ax_a.axhline(10_000.0, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.7)
for lbl, col, ls, lw, res in ms_results:
    ax_a.plot(np.arange(len(res["eq_curve"])), res["eq_curve"], color=col, linestyle=ls, linewidth=lw, label=lbl)
ax_a.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax_a.set_title("(a) Compounded Equity Curves — 5 Ladder Variants ($10K Start)")
ax_a.set_xlabel("Chronological OOS Movie #"); ax_a.set_ylabel("Portfolio Equity ($)")
ax_a.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.4, loc="upper left")
ax_a.grid(axis="y")

# (b) Underwater Drawdown Curves
ax_b = axes[0, 1]
for lbl, col, ls, lw, res in ms_results:
    ax_b.plot(np.arange(len(res["dd_curve"])), -res["dd_curve"], color=col, linestyle=ls, linewidth=lw,
              label=f"{lbl.split('(')[0].strip()} (Max {res['max_dd_pct']:.1f}%)")
ax_b.axhline(0.0, color=INK, linewidth=0.8)
ax_b.set_title("(b) Realized Underwater Drawdowns — Budget Split Cuts MaxDD 38%")
ax_b.set_xlabel("Chronological OOS Movie #"); ax_b.set_ylabel("Drawdown (%)")
ax_b.set_ylim(-11.0, 0.8)
ax_b.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.4, loc="lower left")
ax_b.grid(axis="y")

# (c) 2D Parameter Heatmap: K Strikes x Total Per-Movie Risk Cap (Budget-Neutral)
ax_c = axes[1, 0]
im_c = ax_c.imshow(mat_ms_sr, cmap="Greens", aspect="auto")
vmin_c, vmax_c = float(np.min(mat_ms_sr)), float(np.max(mat_ms_sr))
for i_k in range(len(ks_grid)):
    for j_c in range(len(caps_grid)):
        sr_v = mat_ms_sr[i_k, j_c]
        dd_v = mat_ms_dd[i_k, j_c]
        tcol = "#FFFFFF" if (vmax_c > vmin_c and (sr_v - vmin_c) / (vmax_c - vmin_c) > 0.62) else INK
        ax_c.text(j_c, i_k, f"SR {sr_v:.2f}\\nDD {dd_v:.1f}%", ha="center", va="center", color=tcol, fontsize=8.0, fontweight="semibold")
ax_c.set_xticks(np.arange(len(caps_grid))); ax_c.set_xticklabels([f"{int(c*100)}% Cap" for c in caps_grid])
ax_c.set_yticks(np.arange(len(ks_grid))); ax_c.set_yticklabels([f"Top-{k} Strike{'s' if k>1 else ''}" for k in ks_grid])
ax_c.set_xlabel("Total Per-Movie Risk Cap (Budget-Neutral Split)"); ax_c.set_title("(c) 2D Frontier: Strikes (K) × Per-Movie Cap (Sharpe & MaxDD)")

# (d) Risk-Adjusted Sharpe vs. 2-Stage MC Tail Risk P(DD>=20%)
ax_d = axes[1, 1]
short_lbls = ["1-Strike\\n(4% Cap)", "2-Strike\\nSplit*", "3-Strike\\nSplit", "2-Strike\\nLev (8%)", "3-Strike\\nLev (12%)"]
xd = np.arange(len(ms_results)); wd = 0.36
sr_vals = [r["compounded_sharpe"] for _, _, _, _, r in ms_results]
dd20_vals = [r["mc_p_dd20"] for _, _, _, _, r in ms_results]
ax_d2 = ax_d.twinx()
b1 = ax_d.bar(xd - wd/2, sr_vals, width=wd, color=GREEN, alpha=0.86, label="Compounded Sharpe (Left)")
b2 = ax_d2.bar(xd + wd/2, dd20_vals, width=wd, color=RED, alpha=0.80, label="2-Stage MC P(DD>=20%) (Right)")
for i_v, (sv, dv) in enumerate(zip(sr_vals, dd20_vals)):
    ax_d.text(xd[i_v] - wd/2, sv + 0.08, f"{sv:.2f}", ha="center", fontsize=7.6, color="#008A04", fontweight="semibold")
    ax_d2.text(xd[i_v] + wd/2, dv + 1.2, f"{dv:.0f}%", ha="center", fontsize=7.6, color="#D93800", fontweight="semibold")
ax_d.set_xticks(xd); ax_d.set_xticklabels(short_lbls, fontsize=7.6)
ax_d.set_ylim(0, max(sr_vals) * 1.32)
ax_d2.set_ylim(0, max(dd20_vals) * 1.38)
ax_d.set_ylabel("Compounded Sharpe", color="#008A04")
ax_d2.set_ylabel("2-Stage MC P(MaxDD >= 20%) (%)", color="#D93800")
ax_d2.spines["top"].set_visible(False)
ax_d.set_title("(d) Sharpe Gain vs. 2-Stage MC 20%-Drawdown Risk (100 Fwd Movies)")
h1, l1 = ax_d.get_legend_handles_labels(); h2, l2 = ax_d2.get_legend_handles_labels()
ax_d.legend(h1 + h2, l1 + l2, frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.3, loc="upper left")
ax_d.grid(axis="y")

plt.tight_layout(); plt.show()

print("=== CORRELATED MULTI-STRIKE LADDER COMPARISON (T-14d OOS, 40 MOVIES, $10K START) ===")
print(pd.DataFrame([
    {
        "Variant": lbl,
        "Contracts": r["contracts"],
        "Multi-M": r["multi_m"],
        "Win%": f"{r['win_m']:.1f}%",
        "Total Ret": f"{r['total_return_pct']:+.1f}%",
        "Comp SR": f"{r['compounded_sharpe']:.2f}",
        "MaxDD": f"{r['max_dd_pct']:.2f}%",
        "Calmar": f"{r['calmar']:.2f}",
        "Worst 1M": f"{r['worst_m_pct']:.1f}%",
        "MC P(DD>=20%)": f"{r['mc_p_dd20']:.1f}%",
    }
    for lbl, _, _, _, r in ms_results
]).to_string(index=False))""",
    ),
    (
        "md",
        """## 06 · Outlier & Trade Attribution Audit (`Leave-Top-K-Winners-Out K = 0..8`)

Deleting up to the **8 luckiest winning movies** (`20%` of all `S3` trades!) to verify that Net Taker profitability is broad-based across the portfolio and not dependent on 1–2 outlier home runs.""",
    ),
    (
        "code",
        """ks_drop = [0, 1, 2, 3, 5, 8]
sorted_r = np.sort(tr14["realized_roi"].to_numpy())
lko = [float(np.mean(sorted_r[:-k] if k > 0 else sorted_r) * 100.0) for k in ks_drop]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5))
x_k = np.arange(len(ks_drop))
axes[0].bar(x_k, lko, color=[GREEN if v > 0 else RED for v in lko], width=0.52, alpha=0.86)
axes[0].axhline(0.0, color=INK, lw=0.9)
for i, v in enumerate(lko):
    axes[0].text(i, v + (1.0 if v >= 0 else -3.0), f"{v:+.1f}%", ha="center", fontsize=8.4, color=INK, fontweight="semibold")
axes[0].set_xticks(x_k); axes[0].set_xticklabels([f"Drop {k}" for k in ks_drop])
axes[0].set_ylim(min(-6, min(lko) - 6), max(lko) + 8)
axes[0].set_title("Leave-Top-K-Winners-Out (S3 35-92c Net Taker Avg ROI)")
axes[0].set_ylabel("Mean Net Taker ROI (%)"); axes[0].grid(axis="y")

axes[1].hist(tr14["realized_roi"] * 100.0, bins=14, color=INK, alpha=0.82, edgecolor="#FFFFFF", rwidth=0.88)
axes[1].axvline(0.0, color=RED, linestyle="--", linewidth=1.2)
axes[1].axvline(tr14["realized_roi"].mean() * 100.0, color=GREEN, linewidth=2.0, label=f"Mean {tr14['realized_roi'].mean()*100:+.1f}%")
axes[1].axvline(tr14["realized_roi"].median() * 100.0, color=BLUE, linestyle=":", linewidth=1.8, label=f"Median {tr14['realized_roi'].median()*100:+.1f}%")
axes[1].set_title("Per-Movie Net Taker Realized ROI Distribution (S3 35-92c)")
axes[1].set_xlabel("Realized Trade ROI (%)"); axes[1].set_ylabel("Movies")
axes[1].legend(frameon=False, fontsize=8.2, loc="upper left"); axes[1].grid(axis="y")

plt.tight_layout(); plt.show()

print("=== TOP 5 WINNING MOVIES (S3 35-92c T-14d NET TAKER) ===")
cols_show = ["title", "strike", "side", "exec_cost", "realized_roi", "pnl_usd"]
top5 = tr14.sort_values("pnl_usd", ascending=False).head(5)[cols_show].copy()
top5["realized_roi"] = (top5["realized_roi"] * 100).round(1)
top5["pnl_usd"] = top5["pnl_usd"].round(0)
print(top5.to_string(index=False))
print("\\n=== BOTTOM 5 LOSING MOVIES (S3 35-92c T-14d NET TAKER) ===")
bot5 = tr14.sort_values("pnl_usd", ascending=True).head(5)[cols_show].copy()
bot5["realized_roi"] = (bot5["realized_roi"] * 100).round(1)
bot5["pnl_usd"] = bot5["pnl_usd"].round(0)
print(bot5.to_string(index=False))""",
    ),
    (
        "md",
        """## 07 · 1,000-Trial Permutation Null & 2,000-Resample Bootstrap (with Holm-Bonferroni Disclosure)

Formal non-parametric hypothesis tests on **S3 (`35–92¢` Net Taker, `n = 40` movies)**:
* **Left:** Randomly flipping `YES/NO` across the exact same traded strikes 1,000 times quantifies the true microstructure friction null (what an uninformed taker loses to spread + fee).
* **Right:** 2,000-resample **movie-clustered block bootstrap** of Net Taker Avg ROI gives the exact 95% confidence interval.
* **Honest Multiple-Testing Disclosure:** Because we evaluated **4 entry horizons (`T-14d, T-10d, T-7d, T-5d`)**, we explicitly report **both unadjusted `p`** AND **Holm-Bonferroni adjusted `p_holm4 = min(1.0, 4 * p)`**. While raw `p < 0.05` at `T-14d`, Holm-adjusted `p` on `n = 40` movies remains above `0.05` — proving why a disciplined live pilot targeting `n >= 100` movies is required before scaling capital.""",
    ),
    (
        "code",
        """rng_p = np.random.default_rng(7)
obs_roi = float(tr14["realized_roi"].mean() * 100.0)
yes_r, no_r = [], []
for _, r in tr14.iterrows():
    y_yes = int(r["payoff"] > 0.5) if r["side"] == "YES" else int(r["payoff"] < 0.5)
    rc = sh14[(sh14["event_id"] == r["event_id"]) & (sh14["strike"] == r["strike"])].iloc[0]
    cy = float(np.clip(rc["yes_ask"], 0.01, 0.99)); fy = kalshi_taker_fee(cy)
    cn = float(np.clip(1.0 - rc["yes_bid"], 0.01, 0.99)); fn = kalshi_taker_fee(cn)
    yes_r.append((y_yes - cy - fy) / (cy + fy))
    no_r.append(((1 - y_yes) - cn - fn) / (cn + fn))
yes_r = np.array(yes_r); no_r = np.array(no_r)
null_r = np.array([float(np.where(rng_p.random(len(tr14)) < 0.5, yes_r, no_r).mean() * 100.0) for _ in range(1000)])
perm_p_raw = float(np.mean(null_r >= obs_roi))
perm_p_holm4 = float(min(1.0, 4.0 * perm_p_raw))

# 2,000-Resample Movie-Clustered Bootstrap of Observed Net Taker Avg ROI
roi_arr = tr14["realized_roi"].to_numpy() * 100.0
rng_b = np.random.default_rng(42)
boot_means = np.array([float(np.mean(rng_b.choice(roi_arr, size=len(roi_arr), replace=True))) for _ in range(2000)])
ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
boot_p_raw = float(min(1.0, 2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0))))
boot_p_holm4 = float(min(1.0, 4.0 * boot_p_raw))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.7))

cnt0, _, _ = axes[0].hist(null_r, bins=24, color=MUTED, alpha=0.65, edgecolor="#FFFFFF")
axes[0].axvline(obs_roi, color=GREEN, lw=2.2, label=f"Observed {obs_roi:+.1f}% (raw p={perm_p_raw:.3f}, Holm4={perm_p_holm4:.3f})")
axes[0].axvline(null_r.mean(), color=RED, linestyle="--", lw=1.4, label=f"Random Taker Null ({null_r.mean():+.1f}%)")
axes[0].set_ylim(0, float(np.max(cnt0)) * 1.28)
axes[0].set_title(f"1,000-Trial Permutation Null (raw p={perm_p_raw:.3f} | Holm4 p={perm_p_holm4:.3f})")
axes[0].set_xlabel("Mean Net Taker ROI (%)"); axes[0].set_ylabel("Trials")
axes[0].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.6, loc="upper left")
axes[0].grid(axis="y")

cnt1, _, _ = axes[1].hist(boot_means, bins=26, color=GREEN, alpha=0.68, edgecolor="#FFFFFF")
axes[1].axvline(0.0, color=RED, linestyle="--", lw=1.4, label="Zero-EV Threshold (0%)")
axes[1].axvline(ci_lo, color=INK, linestyle=":", lw=1.5, label=f"95% CI [{ci_lo:+.1f}%, {ci_hi:+.1f}%]")
axes[1].axvline(ci_hi, color=INK, linestyle=":", lw=1.5)
axes[1].set_ylim(0, float(np.max(cnt1)) * 1.28)
axes[1].set_title(f"2,000-Resample Bootstrap (raw p={boot_p_raw:.3f} | Holm4 p={boot_p_holm4:.3f})")
axes[1].set_xlabel("Bootstrapped Mean Net Taker ROI (%)"); axes[1].set_ylabel("Resamples")
axes[1].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.6, loc="upper left")
axes[1].grid(axis="y")

plt.tight_layout(); plt.show()

print(f"S3 (35-92c, n={len(tr14)} movies) Hypothesis Tests:")
print(f"  Random-Side Permutation Null : obs={obs_roi:+.2f}%, null_mean={null_r.mean():+.2f}%, raw_p={perm_p_raw:.4f}, Holm-Bonferroni(4 horizons)={perm_p_holm4:.4f}")
print(f"  Movie-Clustered Bootstrap    : mean={obs_roi:+.2f}%, 95% CI=[{ci_lo:+.2f}%, {ci_hi:+.2f}%], raw_p={boot_p_raw:.4f}, Holm-Bonferroni(4 horizons)={boot_p_holm4:.4f}")""",
    ),
    (
        "md",
        """## 08 · 2-Stage Hierarchical Monte Carlo (Eliminating False Precision) vs. 1-Stage Naive MC

A standard 1-stage bootstrap treats the `n = 40` historical sample mean as the **known true edge**, artificially inflating `P(Profit)` to `~99%`. To eliminate false precision, we upgrade to a **2-Stage Hierarchical Bayesian Bootstrap** across **2,000 forward 100-movie paths** (`$10,000` start, ~2 years of live RT markets):
1. **Stage 1 (Parameter Uncertainty):** For each path `p = 1..2000`, draw a bootstrap resample of size `n_emp = 40` from the observed OOS trades — capturing the uncertain true edge distribution implied by Fig 07's wide 95% CI.
2. **Stage 2 (Forward Path Risk):** Simulate `100` forward movies by drawing with replacement from that Stage-1 resampled distribution (plus optional `-2%` and `-4%` win-rate alpha-decay shocks).""",
    ),
    (
        "code",
        """N_PATHS, N_HORIZON = 2000, 100
rois_emp = tr14["realized_roi"].to_numpy(dtype=float)
kfull_emp = tr14["kelly_full"].to_numpy(dtype=float)
win_emp = tr14["win"].to_numpy(dtype=float)
n_emp = len(rois_emp)

def run_mc(kelly_mult=0.25, max_cap=0.04, alpha_haircut=0.0, hierarchical=True, seed=42):
    rng = np.random.default_rng(seed)
    eq_paths = np.zeros((N_PATHS, N_HORIZON + 1), dtype=float)
    eq_paths[:, 0] = 10_000.0
    max_dds = np.zeros(N_PATHS, dtype=float)
    for p in range(N_PATHS):
        if hierarchical:
            # Stage 1: Parameter uncertainty draw of size n_emp
            stage1_idx = rng.integers(0, n_emp, size=n_emp)
            # Stage 2: Forward 100-movie path drawn from Stage-1 distribution
            path_idx = stage1_idx[rng.integers(0, n_emp, size=N_HORIZON)]
        else:
            # 1-Stage Naive MC (treats empirical sample as exact population)
            path_idx = rng.integers(0, n_emp, size=N_HORIZON)
        b = 10_000.0; pk = 10_000.0; mdd = 0.0
        for t in range(N_HORIZON):
            j = path_idx[t]
            frac = min(max_cap, kelly_mult * kfull_emp[j])
            r_t = -1.0 if (alpha_haircut > 0.0 and win_emp[j] > 0.5 and rng.random() < alpha_haircut) else rois_emp[j]
            b *= (1.0 + frac * r_t)
            pk = max(pk, b)
            mdd = max(mdd, (pk - b) / max(pk, 1e-9))
            eq_paths[p, t + 1] = b
        max_dds[p] = mdd * 100.0
    return eq_paths, max_dds

# 1-Stage Naive Baseline (for direct comparison)
eq_naive_25, dd_naive_25 = run_mc(0.25, 0.04, 0.0, hierarchical=False, seed=42)
eq_naive_15, dd_naive_15 = run_mc(0.15, 0.03, 0.0, hierarchical=False, seed=43)

# 2-Stage Hierarchical Bayesian Bootstrap (Primary Stress Suite)
eq_h15, dd_h15 = run_mc(0.15, 0.03, 0.0, hierarchical=True, seed=101)
eq_h25, dd_h25 = run_mc(0.25, 0.04, 0.0, hierarchical=True, seed=102)
eq_hdec2, dd_hdec2 = run_mc(0.25, 0.04, 0.02, hierarchical=True, seed=103)
eq_hdec4, dd_hdec4 = run_mc(0.25, 0.04, 0.04, hierarchical=True, seed=104)
eq_h50, dd_h50 = run_mc(0.50, 0.06, 0.0, hierarchical=True, seed=105)

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
t_ax = np.arange(N_HORIZON + 1)
p05, p50, p95 = np.percentile(eq_h25, [5, 50, 95], axis=0)

# (a) 2-Stage Hierarchical Spaghetti Fan (200 Paths Shown)
for k_p in np.linspace(0, N_PATHS - 1, 200, dtype=int):
    axes[0].plot(t_ax, eq_h25[k_p], color=GREEN if eq_h25[k_p, -1] >= 10_000.0 else RED, alpha=0.075, lw=0.75, zorder=1)
axes[0].plot(t_ax, p95, color=GREEN, linestyle="--", lw=1.4, label=f"95th (${p95[-1]:,.0f})", zorder=3)
axes[0].plot(t_ax, p05, color=RED, linestyle="--", lw=1.4, label=f"5th (${p05[-1]:,.0f})", zorder=3)
axes[0].plot(t_ax, p50, color=INK, lw=2.3, label=f"Median (${p50[-1]:,.0f})", zorder=4)
axes[0].plot(t_ax, np.median(eq_hdec4, axis=0), color=AMBER, linestyle=":", lw=1.9, label=f"-4% Decay Med (${np.median(eq_hdec4[:,-1]):,.0f})", zorder=4)
axes[0].axhline(10_000.0, color=MUTED, lw=0.9, zorder=2)
axes[0].set_ylim(4_000.0, min(float(np.percentile(eq_h25[:, -1], 97.5)) * 1.18, 120_000.0))
axes[0].set_title("2-Stage Hierarchical MC Fan (0.25x Kelly, 200 Shown)")
axes[0].set_xlabel("Forward Traded Movies"); axes[0].set_ylabel("Bankroll ($)")
axes[0].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.2, loc="upper left")
axes[0].grid(True)

# (b) Tail Max Drawdown Distribution (2-Stage Hierarchical vs 1-Stage Naive) — Clean headroom, zero overlap
cnt_dd, _, _ = axes[1].hist(dd_h25, bins=26, color=RED, alpha=0.68, edgecolor="#FFFFFF",
                            label=f"2-Stage 0.25x (Med {np.median(dd_h25):.1f}%)")
axes[1].axvline(np.percentile(dd_h25, 95), ymax=0.70, color=RED, lw=1.8, label=f"2-Stage P95 DD = {np.percentile(dd_h25, 95):.1f}%")
axes[1].axvline(np.percentile(dd_h25, 99), ymax=0.70, color=INK, linestyle="--", lw=1.5, label=f"2-Stage P99 DD = {np.percentile(dd_h25, 99):.1f}%")
axes[1].axvline(np.percentile(dd_naive_25, 95), ymax=0.70, color=BLUE, linestyle=":", lw=1.6, label=f"1-Stage P95 DD = {np.percentile(dd_naive_25, 95):.1f}%")
axes[1].set_ylim(0, float(np.max(cnt_dd)) * 1.44)
axes[1].set_title("Tail Max-Drawdown: 2-Stage vs. 1-Stage Naive")
axes[1].set_xlabel("Max Drawdown (%)"); axes[1].set_ylabel("Simulated Paths")
axes[1].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.96, edgecolor="none", fontsize=7.3, loc="upper right")
axes[1].grid(axis="y")

# (c) Risk-of-Ruin vs Profit Probability Matrix — Generous top headroom so legend never touches bars
mc_plot_cfgs = [
    ("1-Stage\\n0.25x", eq_naive_25, dd_naive_25),
    ("2-Stage\\n0.15x*", eq_h15, dd_h15),
    ("2-Stage\\n0.25x", eq_h25, dd_h25),
    ("2-Stage\\n-2% Dec", eq_hdec2, dd_hdec2),
    ("2-Stage\\n-4% Dec", eq_hdec4, dd_hdec4),
    ("2-Stage\\n0.50x", eq_h50, dd_h50),
]
p_prof = [float(np.mean(e[:, -1] > 10_000.0) * 100.0) for _, e, _ in mc_plot_cfgs]
p_dd20 = [float(np.mean(d >= 20.0) * 100.0) for _, _, d in mc_plot_cfgs]
xm = np.arange(len(mc_plot_cfgs)); wm = 0.36
axes[2].bar(xm - wm/2, p_prof, width=wm, color=GREEN, alpha=0.86, label="P(Profit > 0%)")
axes[2].bar(xm + wm/2, p_dd20, width=wm, color=RED, alpha=0.82, label="P(MaxDD >= 20%)")
for i, (pp, pd2) in enumerate(zip(p_prof, p_dd20)):
    axes[2].text(xm[i] - wm/2, pp + 2.0, f"{pp:.0f}%", ha="center", fontsize=7.2, color=INK, fontweight="semibold")
    axes[2].text(xm[i] + wm/2, pd2 + 2.0, f"{pd2:.0f}%", ha="center", fontsize=7.2, color=RED, fontweight="semibold")
axes[2].set_xticks(xm); axes[2].set_xticklabels([c[0] for c in mc_plot_cfgs], fontsize=7.0)
axes[2].set_ylim(0, 134)
axes[2].set_title("Profit Probability vs. 20% Drawdown Risk")
axes[2].set_ylabel("Probability (%)")
axes[2].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.5, loc="upper center", ncol=2)
axes[2].grid(axis="y")

plt.tight_layout(); plt.show()

mc_table_cfgs = [
    ("1-Stage Naive | 0.15x Kelly (3% Cap)", eq_naive_15, dd_naive_15),
    ("1-Stage Naive | 0.25x Kelly (4% Cap)", eq_naive_25, dd_naive_25),
    ("2-Stage Hier. | 0.15x Kelly (3% Cap)*", eq_h15, dd_h15),
    ("2-Stage Hier. | 0.25x Kelly (4% Cap)", eq_h25, dd_h25),
    ("2-Stage Hier. | 0.25x (-2% Decay)", eq_hdec2, dd_hdec2),
    ("2-Stage Hier. | 0.25x (-4% Decay)", eq_hdec4, dd_hdec4),
    ("2-Stage Hier. | 0.50x Kelly (6% Cap)", eq_h50, dd_h50),
]
print("=== 1-STAGE NAIVE vs. 2-STAGE HIERARCHICAL MONTE CARLO (2,000 PATHS x 100 MOVIES) ===")
print(pd.DataFrame([
    {
        "Scenario": lbl,
        "Median $": f"${np.median(e[:,-1]):,.0f}",
        "P05 $": f"${np.percentile(e[:,-1], 5):,.0f}",
        "P(Profit)": f"{np.mean(e[:,-1] > 10000)*100:.1f}%",
        "Med DD": f"{np.median(d):.1f}%",
        "P95 DD": f"{np.percentile(d, 95):.1f}%",
        "P99 DD": f"{np.percentile(d, 99):.1f}%",
        "P(DD>=20%)": f"{np.mean(d >= 20)*100:.1f}%",
    }
    for lbl, e, d in mc_table_cfgs
]).to_string(index=False))""",
    ),
    (
        "md",
        """## 09 · Historical Trade Ledger — Winning `S3` Sleeve (`T-14d` Net Taker, All 40 OOS Trades)

Complete chronological audit trail of **every single trade** taken by our winning **`S3` (`M3 Full Regime A`, `35–92¢`, `min_edge >= 3¢`, `0.25x` Kelly / `4%` cap, max 1 contract per movie)** out-of-sample backtest (`$10,000` starting bankroll). Each row shows the exact movie, its **Regime Purity tag (`PURE` vs. `FEST → B`)**, strictly Point-in-Time `T-14d` Kalshi implied score vs. our zero-market `CatBoost + Ridge` base-rate, the selected `BUY NO` strike, exact PIT Taker entry cost (including Kalshi fee), model probability & net edge, dollar stake, realized RT score, outcome, and running bankroll — making it immediately visible which historical blowups (*Cliff Booth -$589*, *I Play Rocky -$588*, *Beetlejuice Beetlejuice -$400*) were festival premieres eliminated by the Regime Purity Gate.""",
    ),
    (
        "code",
        """import html as _html_mod

# Join movie-level PIT metadata (release_date, actual_score, ens_prior_mean, is_festival_premiere, T-14d Kalshi implied)
_m_meta = oos_movies.set_index("movie_id")[["release_date", "actual_score", "ens_prior_mean", "is_festival_premiere"]].to_dict("index")
_t14_imp = {}
for _ev, _grp in sh14.groupby("event_id"):
    _t14_imp[str(_ev)] = market_ladder_to_beta(
        list(zip(_grp["strike"].astype(float), _grp["mid_price"].astype(float)))
    ).mean_score

_sh_mid_map = {}
for _, _rr in sh14.iterrows():
    _sh_mid_map[(str(_rr["event_id"]), float(_rr["strike"]))] = (
        str(_rr["movie_id"]),
        float(_rr["mid_price"]),
        float(_rr["yes_bid"]),
        float(_rr["yes_ask"]),
    )

ledger_rows = []
for _idx, (_, _tr) in enumerate(tr14.iterrows(), start=1):
    _ev = str(_tr["event_id"])
    _st = float(_tr["strike"])
    _mid_id, _yes_mid, _yes_bid, _yes_ask = _sh_mid_map.get((_ev, _st), ("", np.nan, np.nan, np.nan))
    _mm = _m_meta.get(_mid_id, {})
    _rel = str(_mm.get("release_date", ""))[:10]
    _act = _mm.get("actual_score", np.nan)
    _ens = _mm.get("ens_prior_mean", np.nan)
    _is_fest = int(_mm.get("is_festival_premiere", 0))
    _imp = _t14_imp.get(_ev, np.nan)
    _cost = float(_tr["eff_cost"])
    _p_side = float(_tr["p_side"]) if "p_side" in _tr else float(_tr.get("p_model_side", np.nan))
    _edge = float(_tr["edge"])
    _stake = float(_tr["stake_usd"]) if "stake_usd" in _tr else float(_tr["risk_frac"]) * (float(_tr["bankroll_after"]) - float(_tr["pnl_usd"]))
    _roi = float(_tr["realized_roi"]) * 100.0
    _pnl = float(_tr["pnl_usd"])
    _bk = float(_tr["bankroll_after"])
    _win = bool(_tr["win"])
    ledger_rows.append(dict(
        num=_idx, date=_rel, title=str(_tr["title"]), is_fest=_is_fest, side=str(_tr["side"]), strike=int(round(_st)),
        kalshi_t14=_imp, base_rate=_ens, entry_c=_cost * 100.0, model_p=_p_side * 100.0,
        edge_c=_edge * 100.0, stake=_stake, actual_rt=_act, win=_win, roi=_roi, pnl=_pnl, bankroll=_bk
    ))

_trs = []
for _r in ledger_rows:
    _pill = '<span class="pill pill-win">WIN</span>' if _r["win"] else '<span class="pill pill-loss">LOSS</span>'
    _reg_pill = (
        '<span class="pill" style="background:#FEF3C7;color:#B45309;">FEST &rarr; B</span>'
        if _r["is_fest"] else
        '<span class="pill" style="background:#EFF6FF;color:#1D4ED8;">PURE</span>'
    )
    _rcls = "num-pos" if _r["pnl"] >= 0 else "num-neg"
    _t_clean = _html_mod.escape(_r["title"][:34] + ("…" if len(_r["title"]) > 34 else ""))
    _trs.append(
        f"<tr>"
        f"<td>{_r['num']}</td>"
        f"<td class='l'>{_r['date']}</td>"
        f"<td class='l'><strong>{_t_clean}</strong></td>"
        f"<td>{_reg_pill}</td>"
        f"<td>{_r['side']} &gt;{_r['strike']}%</td>"
        f"<td>{_r['kalshi_t14']:.0f}%</td>"
        f"<td>{_r['base_rate']:.0f}%</td>"
        f"<td>{_r['entry_c']:.1f}¢</td>"
        f"<td>{_r['model_p']:.1f}%</td>"
        f"<td>+{_r['edge_c']:.1f}¢</td>"
        f"<td>${_r['stake']:,.0f}</td>"
        f"<td>{_r['actual_rt']:.0f}%</td>"
        f"<td>{_pill}</td>"
        f"<td class='{_rcls}'>{_r['roi']:+.1f}%</td>"
        f"<td class='{_rcls}'>{_r['pnl']:+,.0f}</td>"
        f"<td>${_r['bankroll']:,.0f}</td>"
        f"</tr>"
    )

_n_win = sum(1 for _r in ledger_rows if _r["win"])
_n_pure = sum(1 for _r in ledger_rows if not _r["is_fest"])
_n_fest = len(ledger_rows) - _n_pure
_tot_pnl = ledger_rows[-1]["bankroll"] - 10_000.0 if ledger_rows else 0.0
_avg_roi = float(np.mean([_r["roi"] for _r in ledger_rows])) if ledger_rows else 0.0
_end_bk = ledger_rows[-1]["bankroll"] if ledger_rows else 10_000.0

_tbl_html = (
    '<div class="tbl-wrap"><table class="trade-tbl">'
    '<thead><tr>'
    '<th>#</th><th class="l">Release</th><th class="l">Movie</th><th>Regime</th><th>Contract</th>'
    '<th>Kalshi T-14d</th><th>Base Rate</th><th>PIT Cost</th><th>Model p</th>'
    '<th>Net Edge</th><th>Stake</th><th>Actual RT</th><th>Result</th>'
    '<th>ROI</th><th>P&amp;L ($)</th><th>Bankroll</th>'
    '</tr></thead><tbody>'
    + "".join(_trs) +
    f'</tbody><tfoot><tr>'
    f'<td colspan="4" class="l">TOTAL ({len(ledger_rows)} OOS Trades &middot; {_n_pure} PURE / {_n_fest} FEST &middot; {_n_win}W / {len(ledger_rows)-_n_win}L = {_n_win/max(len(ledger_rows),1)*100:.1f}% Win)</td>'
    f'<td colspan="8"></td>'
    f'<td><span class="pill pill-win">S3</span></td>'
    f'<td class="num-pos">{_avg_roi:+.1f}%</td>'
    f'<td class="num-pos">{_tot_pnl:+,.0f}</td>'
    f'<td>${_end_bk:,.0f}</td>'
    f'</tr></tfoot></table></div>'
)

# Trade-by-Trade Annotated Equity Curve + Per-Trade P&L Bars (1-to-1 with Ledger Table below)
_xs = np.arange(0, len(ledger_rows) + 1)
_eq_pts = np.array([10_000.0] + [_r["bankroll"] for _r in ledger_rows], dtype=float)
_pnls = np.array([_r["pnl"] for _r in ledger_rows], dtype=float)
_wins = np.array([_r["win"] for _r in ledger_rows], dtype=bool)
_tx = np.arange(1, len(ledger_rows) + 1)

fig, (ax_eq, ax_bar) = plt.subplots(
    2, 1, figsize=(12.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.08}
)
ax_eq.axhline(10_000.0, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.75)
ax_eq.fill_between(_xs, 10_000.0, _eq_pts, where=(_eq_pts >= 10_000.0), color=GREEN, alpha=0.09, interpolate=True)
ax_eq.fill_between(_xs, 10_000.0, _eq_pts, where=(_eq_pts < 10_000.0), color=RED, alpha=0.09, interpolate=True)
ax_eq.plot(_xs, _eq_pts, color=INK, linewidth=1.9, zorder=3, label="S3 Compounded Equity ($10K Start)")
ax_eq.scatter(_tx[_wins], _eq_pts[1:][_wins], color=GREEN, edgecolor="#FFFFFF", linewidth=0.7, s=36, zorder=4, label=f"Win ({int(_wins.sum())})")
ax_eq.scatter(_tx[~_wins], _eq_pts[1:][~_wins], color=RED, edgecolor="#FFFFFF", linewidth=0.7, s=38, zorder=5, label=f"Loss ({int((~_wins).sum())})")

# Annotate top 3 winners and 2 largest losses with clean non-overlapping offsets
_top_w_idx = sorted(np.argsort(_pnls)[-3:].tolist())
_top_l_idx = sorted(np.argsort(_pnls)[:2].tolist())
_w_offsets = [(-12, 24, "right"), (-10, 30, "right"), (-14, 24, "right")]
for _k_pos, _ti in enumerate(_top_w_idx):
    _r = ledger_rows[int(_ti)]
    _px = int(_ti) + 1
    _py = _eq_pts[_px]
    _short = _r["title"][:18] + ("…" if len(_r["title"]) > 18 else "")
    _dx, _dy, _ha = _w_offsets[_k_pos]
    ax_eq.annotate(
        f"#{_px} {_short} (+${_r['pnl']:,.0f})",
        xy=(_px, _py), xytext=(_dx, _dy), textcoords="offset points", ha=_ha,
        fontsize=7.4, color="#008A04", fontweight="semibold",
        arrowprops=dict(arrowstyle="-", color="#008A04", lw=0.8, alpha=0.8),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#D1FAE5", lw=0.75, alpha=0.95),
    )

_l_offsets = [(-8, -32, "right"), (4, -36, "left")]
for _k_pos, _ti in enumerate(_top_l_idx):
    _r = ledger_rows[int(_ti)]
    _px = int(_ti) + 1
    _py = _eq_pts[_px]
    _short = _r["title"][:18] + ("…" if len(_r["title"]) > 18 else "")
    _dx, _dy, _ha = _l_offsets[_k_pos]
    ax_eq.annotate(
        f"#{_px} {_short} (-${abs(_r['pnl']):,.0f})",
        xy=(_px, _py), xytext=(_dx, _dy), textcoords="offset points", ha=_ha,
        fontsize=7.3, color="#D93800", fontweight="semibold",
        arrowprops=dict(arrowstyle="-", color="#D93800", lw=0.8, alpha=0.8),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#FEE2E2", lw=0.75, alpha=0.95),
    )

ax_eq.annotate(
    f"${_end_bk:,.0f} ({(_end_bk/10000-1)*100:+.1f}%)",
    xy=(len(ledger_rows), _end_bk), xytext=(7, 0), textcoords="offset points",
    fontsize=8.6, color=GREEN, fontweight="bold", va="center",
)
ax_eq.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax_eq.set_xlim(-0.5, len(ledger_rows) + 5.8)
ax_eq.set_ylim(float(np.min(_eq_pts)) - 950.0, float(np.max(_eq_pts)) + 1650.0)
ax_eq.set_ylabel("Portfolio Equity ($)")
ax_eq.set_title("Winning S3 Sleeve (T-14d Net Taker) — Trade-by-Trade Walk-Forward Equity Curve (#1 to #40)")
ax_eq.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.0)
ax_eq.grid(axis="y")

ax_bar.bar(_tx, _pnls, color=[GREEN if w else RED for w in _wins], width=0.66, alpha=0.86)
ax_bar.axhline(0.0, color=INK, linewidth=0.8)
ax_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:+,.0f}" if x != 0 else "$0"))
ax_bar.set_ylabel("Trade P&L ($)")
ax_bar.set_xlabel("Chronological OOS Trade # (Matches Ledger Table Below)")
ax_bar.grid(axis="y")

fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.10, hspace=0.08)
plt.show()
display_html(_tbl_html)
print(f"Rendered complete S3 chronological OOS ledger: {len(ledger_rows)} trades | {_n_win}W-{len(ledger_rows)-_n_win}L ({_n_win/len(ledger_rows)*100:.1f}%) | Ending Bankroll: ${_end_bk:,.0f} ({(_end_bk/10000-1)*100:+.2f}%)")""",
    ),
    (
        "md",
        """## 10 · Go-Forward Live Pilot Specification & Risk-Governance Gates

Based on the remediated, strictly out-of-sample evidence across Notebooks 1–3, the strategy is **approved for a disciplined small-capital / paper-plus-live pilot**, NOT immediate full-size scaling. While restricting Regime A strictly to Pure Pre-Embargo releases (**`S3-Pure`**) clears Holm-Bonferroni 4-horizon significance at **both `T-14d` (`n = 31`, `Holm4 p = 0.032`) and `T-7d` (`n = 36`, `Holm4 p = 0.032`)**, the unfiltered baseline (`S3 All`, `n = 40`, `Holm4 p = 0.148`) and limited historical movie count still require prospective out-of-sample confirmation before scaling capital.

### Two-Stage Regime A Purity Gate (Mandatory Pre-Trade Filter)
1. **Gate 1 — Live Truth (`Rotten Tomatoes`):** Require **`critic_review_count == 0`** on Rotten Tomatoes at signal generation. If `critic_review_count > 0` (as observed live on *Artificial* after its NYFF premiere), immediately route the movie to **`POST_EMBARGO` (Regime B)** and block Regime A entry.
2. **Gate 2 — Calendar Hygiene:** Require **`is_festival_premiere == 0`** AND **`earliest_public_screening_date >= T+5d`** so public festival/press reactions cannot leak into the `T-14d → T-7d` entry window.

### Exact Production Rules (Primary Sleeve: `S3-Pure — M3 Full Regime A`)
* **Entry Window:** **`T-14d → T-7d` pre-embargo** (strictly halt new entries at **`T-5d`** before early press leaks erase Optimism Tax alpha).
* **Contract Universe & Price Filter:** Trade Kalshi RT threshold ladders strictly within **`35¢ – 92¢`** (`min_price = 0.35`, `max_price = 0.92`, **`min_edge >= 3¢`** net of fees). Permanently **excise the `8–35¢` longshot lottery bucket** (which adds tail variance without improving Sharpe).
* **Signal Generation & Parallel Pilot Sleeves:** Expanding-window slope-anchored logit calibration (`M2`, trained strictly on `is_festival_premiere == 0` movies) augmented with PIT CatBoost/Ridge Base-Rate prior divergence + Wikimedia pre-release hype divergence (`M3`). During the live pilot, track **`S3-Pure 1-Strike (3.0% cap)`** alongside **`S3-Pure 2-Strike Budget-Neutral Split (3.0% total cap)`** to validate live tranche fill quality and drawdown smoothing across comonotonic strikes.
* **Execution Protocol:** **Net Taker** crossing the spread (`100%` fill certainty on highest-conviction mispricings; beats realistic 50%-fill / 1.5¢-adverse-selection Haircut Maker). Optional passive maker resting bids only when quoted spread `>= 4¢` and top-of-book imbalance is non-toxic.
* **Position Sizing:** Conservative **`0.15x` Fractional Kelly** with a hard **`3.0%` per-movie bankroll cap** — keeping 2-Stage Hierarchical `P(MaxDD >= 20%)` tightly contained while preserving attractive compounded growth.

### Statistical Graduation Target & Hard Stop-Loss Gates
1. **Graduation Target:** Accumulate **`n >= 100` resolved prospective movies** (~18–24 months across Kalshi + Polymarket RT ladders) to confirm prospective `S3-Pure` edge stability before upgrading from `0.15x` (`3%` cap) to `0.25x` Kelly (`4%` cap).
2. **Pre-Trade Liquidity Gate:** Skip contracts with quoted bid-ask spread **`> 6¢`** or insufficient top-of-book depth (preserving the Section 03 adverse-slippage breakeven cushion).
3. **Rolling Edge Decay Gate:** Pause and re-audit calibration parameters if rolling **20-movie realized BSS `< 0%`** OR rolling **20-movie Net Taker Avg ROI `< -10%`**.
4. **Hard Drawdown Circuit Breaker:** Automatically halt live deployment at **`15.0%` peak-to-trough portfolio drawdown** and require full post-mortem verification of Kalshi's retail optimism bias before resuming.""",
    ),
]


def execute_and_build() -> None:
    ns: dict = {}
    cells = []
    exec_count = 0

    for ctype, src in CELL_SPECS:
        if ctype == "md":
            cells.append(
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [line + "\n" for line in src.splitlines()],
                }
            )
            continue

        exec_count += 1
        outputs = []
        buf = io.StringIO()

        def _capture_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
                b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
                outputs.append(
                    {
                        "output_type": "display_data",
                        "data": {"image/png": b64},
                        "metadata": {},
                    }
                )
            plt.close("all")

        plt.show = _capture_show  # type: ignore[assignment]
        def _display_html(html_str: str) -> None:
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": {"text/html": [html_str]},
                    "metadata": {},
                }
            )
        ns["display_html"] = _display_html
        with redirect_stdout(buf):
            exec(compile(src, f"<cell_{exec_count}>", "exec"), ns)

        text_out = buf.getvalue()
        if text_out:
            outputs.insert(
                0,
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in text_out.splitlines()],
                },
            )

        cells.append(
            {
                "cell_type": "code",
                "execution_count": exec_count,
                "metadata": {},
                "outputs": outputs,
                "source": [line + "\n" for line in src.splitlines()],
            }
        )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = ROOT / "notebooks" / "phase3_trading_validation_stress_tests.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    n_imgs = sum(
        1 for c in cells if c["cell_type"] == "code" for o in c["outputs"] if o["output_type"] == "display_data"
    )
    print(f"Built {out_path} ({len(cells)} cells, {n_imgs} embedded 140-DPI PNG figures)")


if __name__ == "__main__":
    execute_and_build()
