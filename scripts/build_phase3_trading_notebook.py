"""Build & execute Notebook 3 (`notebooks/phase3_trading_validation_stress_tests.ipynb`):
Dedicated Trading Validation, Backtesting Proof & Industrial Quant Stress-Test Suite.

Consumes strictly out-of-sample predictions from Notebook 2 (`data/pit_store/oos_movies.parquet`
and `oos_contracts.parquet`) and subjects the Regime A strategy to:
  1. Walk-Forward Multi-Horizon Entry Proof (T-14d -> T-5d)
  2. Proper Market-Neutral Equity Benchmarks (vs 5% T-Bill Hurdle & Naive Blind Short-YES)
  3. Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (+0c..+8c)
  4. Granular Regime Splitting (2024/2025/2026, Price Zone, YES/NO Side, Franchise vs Original)
  5. 2D Parameter Sensitivity Heatmaps (min_edge x kelly_mult Sharpe & Return)
  6. Outlier Analysis (Leave-Top-K-Winners-Out K=0..8 + Top/Bottom 5 Trade Attribution)
  7. 1,000-Trial Permutation Null & 2,000-Resample Movie-Clustered Bootstrap
  8. 2,000-Path Spaghetti Monte Carlo Equity Fan, Tail MaxDD & Alpha-Decay Risk-of-Ruin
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
* **Notebook 3 — Phase 3 (This Notebook):** Takes the frozen strictly expanding-window OOS predictions from Notebook 2 and subjects the **Regime A trading strategy** to every industrial quant validation check:
  1. Walk-Forward Multi-Horizon Entry Window Proof (`T-14d → T-5d`)
  2. Market-Neutral Equity Benchmarks (`5%` T-Bill Cash Hurdle + Naive Blind Short-YES Beta)
  3. Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (`+0¢ → +8¢`)
  4. Granular Regime Splitting (`2024 / 2025 / 2026` · Price Zone · Direction · Franchise vs. Original)
  5. 2D Parameter Sensitivity Heatmaps (`min_edge × kelly_mult`)
  6. Outlier & Attribution Audit (`Leave-Top-K-Winners-Out K=0..8` + Top/Bottom 5 Movies)
  7. 1,000-Trial Random-Side Permutation Null & 2,000-Resample Movie-Clustered Bootstrap
  8. 2,000-Path Spaghetti Monte Carlo Equity Fan, Tail MaxDD & `-2% / -4%` Alpha-Decay Stress Tests""",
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
    kalshi_taker_fee,
    logit,
    movie_clustered_bootstrap,
    movie_clustered_bss,
    run_fractional_kelly_backtest,
    sigmoid,
)
from rt_quant.models import fit_market_anchored_logit, market_ladder_to_beta
from rt_quant.store import PITStore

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

store_dir = ROOT / "data" / "pit_store"
def _p(name):
    return str(store_dir / f"{name}.parquet").replace("'", "''")

with PITStore(store_dir) as store:
    store.register_existing()
    snaps_df = store.con.execute("SELECT * FROM market_snapshots").df()
    oos_movies = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_movies')}')").df()
    oos_contracts = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_contracts')}')").df()

res = json.loads((ROOT / "data" / "phase1_2_results.json").read_text(encoding="utf-8"))

# Reconstruct strictly expanding-window OOS Regime A predictions at T-14d (Peak Window) & T-7d
ens_map = dict(zip(oos_movies["movie_id"], oos_movies["ens_prior_mean"]))
hype_map = dict(zip(oos_movies["movie_id"], oos_movies["hype_base_divergence"]))
fran_map = dict(zip(oos_movies["movie_id"], oos_movies["is_franchise"]))

def build_walkforward_horizon(h_days: int) -> pd.DataFrame:
    sh = snaps_df[snaps_df["horizon_days"] == h_days].dropna(subset=["actual_score"]).copy()
    sh = sh[sh["movie_id"].isin(ens_map)].sort_values(["close_ts", "event_id", "strike"])
    pX, py, preds = [], [], []
    for ev, grp in sh.groupby("event_id", sort=False):
        mid_e = grp.iloc[0]["movie_id"]
        mkt_m = market_ladder_to_beta(list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))).mean_score
        ediff = (ens_map[mid_e] - mkt_m) / 25.0
        hdiv = float(np.clip(hype_map[mid_e], -3.0, 3.0))
        if len(py) >= 25 and len(set(py)) == 2:
            th = fit_market_anchored_logit(np.asarray(pX), np.asarray(py), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
        else:
            th = np.array([0.0, 1.0, 0.0, 0.0])
        for idx_r, rr in grp.iterrows():
            pr = float(np.clip(sigmoid(th[0] + np.clip(th[1], 0.85, 1.90) * logit(float(rr["mid_price"])) + th[2] * ediff + th[3] * hdiv), 0.005, 0.995))
            preds.append((idx_r, pr))
        for _, rr in grp.iterrows():
            pX.append([logit(float(rr["mid_price"])), ediff, hdiv])
            py.append(int(rr["outcome_yes"]))
    sh["p_model"] = pd.Series(dict(preds))
    return sh

sh14 = build_walkforward_horizon(14)
sh7 = oos_contracts.rename(columns={"p_regime_a": "p_model"}).copy()

bt14_tkr = run_fractional_kelly_backtest(sh14, "p_model", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
bt14_mkr = run_fractional_kelly_backtest(sh14, "p_model", execution="maker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
bt14_mid = run_fractional_kelly_backtest(sh14, "p_model", execution="mid", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
bt7_tkr = run_fractional_kelly_backtest(sh7, "p_model", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
bt7_mkr = run_fractional_kelly_backtest(sh7, "p_model", execution="maker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)

print(f"Loaded strictly OOS evaluation panels: T-14d ({sh14['event_id'].nunique()} movies, {len(sh14)} strikes) | T-7d ({sh7['event_id'].nunique()} movies, {len(sh7)} strikes)")
print(f"T-14d Net Taker : Ret={bt14_tkr.summary['total_return_pct']:+.2f}%, Sharpe={bt14_tkr.summary['sharpe']:.2f}, Win={bt14_tkr.summary['win_rate']*100:.1f}%, MaxDD={bt14_tkr.summary['max_drawdown_pct']:.2f}%")
print(f"T-14d Maker     : Ret={bt14_mkr.summary['total_return_pct']:+.2f}%, Sharpe={bt14_mkr.summary['sharpe']:.2f}, Win={bt14_mkr.summary['win_rate']*100:.1f}%, MaxDD={bt14_mkr.summary['max_drawdown_pct']:.2f}%")""",
    ),
    (
        "md",
        """## 01 · Walk-Forward Multi-Horizon Entry Proof (`T-14d → T-5d`)

Sweeping strictly expanding-window Regime A execution across pre-embargo entry horizons proves **exactly when retail Optimism Tax alpha is harvestable** (`T-14d → T-7d`) and when early press leaks erase it (`T-5d`, where BSS flips negative).""",
    ),
    (
        "code",
        """hs = res["regime_a_horizon_sweep"]
h_keys = ["T-14d", "T-10d", "T-7d", "T-5d"]
bss_h = [hs[k]["bss_pct"] for k in h_keys]
tkr_h = [hs[k]["taker_ret_pct"] for k in h_keys]
mkr_h = [hs[k]["maker_ret_pct"] for k in h_keys]
sr_h = [hs[k]["taker_sharpe"] for k in h_keys]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.6))
x = np.arange(len(h_keys))

axes[0].bar(x, bss_h, color=[GREEN if v > 0 else RED for v in bss_h], width=0.52, alpha=0.88)
axes[0].axhline(0.0, color=INK, linewidth=1.0)
for i, v in enumerate(bss_h):
    axes[0].text(i, v + (0.5 if v >= 0 else -1.5), f"{v:+.1f}%", ha="center", fontsize=8.8, color=INK, fontweight="semibold")
axes[0].set_xticks(x); axes[0].set_xticklabels(h_keys)
axes[0].set_ylim(min(bss_h) - 3.5, max(bss_h) + 3.5)
axes[0].set_title("Walk-Forward OOS Brier Skill Score by Horizon")
axes[0].set_ylabel("Movie-Clustered BSS (%)"); axes[0].grid(axis="y")

w = 0.34
axes[1].bar(x - w/2, tkr_h, width=w, color=GREEN, alpha=0.88, label="Net Taker Return (%)")
axes[1].bar(x + w/2, mkr_h, width=w, color=BLUE, alpha=0.85, label="Passive Maker Return (%)")
axes[1].axhline(0.0, color=INK, linewidth=1.0)
for i, (tv, mv, sr) in enumerate(zip(tkr_h, mkr_h, sr_h)):
    axes[1].text(x[i] - w/2, tv + (4 if tv >= 0 else -14), f"{tv:+.0f}%\\nSR {sr:.1f}", ha="center", fontsize=7.6, color=INK, fontweight="semibold")
    axes[1].text(x[i] + w/2, mv + (4 if mv >= 0 else -10), f"{mv:+.0f}%", ha="center", fontsize=7.8, color=BLUE, fontweight="semibold")
axes[1].set_xticks(x); axes[1].set_xticklabels(h_keys)
axes[1].set_ylim(min(tkr_h) - 25, max(mkr_h) + 28)
axes[1].set_title("Regime A Net Return: Taker vs. Passive Maker (0.25x Kelly)")
axes[1].set_ylabel("Cumulative OOS Return (%)"); axes[1].legend(frameon=False, fontsize=8.2); axes[1].grid(axis="y")

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 02 · Market-Neutral Equity Benchmarks (vs. 5% T-Bill Hurdle & Blind Short-YES Beta)

Because Rotten Tomatoes event contracts carry **zero equity beta**, SPY is the wrong benchmark. Here we plot chronological OOS equity curves (`$10,000` start) directly against the two true market-neutral benchmarks:
1. **Risk-Free Cash / 5% T-Bill Hurdle:** Opportunity cost of collateral across `Apr 2024 – Dec 2026` (`~+13.5%` cumulative).
2. **Naive Blind Short-YES (Phase 0 Behavioral Beta):** Buying NO on every movie's closest-to-50¢ strike (`30–70¢`) at flat `3%` risk with ZERO ML model — separating generic Optimism-Tax beta from model-driven strike selection & Kelly sizing alpha.""",
    ),
    (
        "code",
        """# Compute Naive Blind Short-YES (T-14d, closest-to-50c strike in 30-70c, flat 3% risk, Taker execution)
b_blind = 10_000.0
blind_eq = [b_blind]
for (cts, ev), grp in sh14.groupby(["close_ts", "event_id"], sort=True):
    mid_band = grp[(grp["mid_price"] >= 0.30) & (grp["mid_price"] <= 0.70)].copy()
    if mid_band.empty:
        continue
    mid_band["dist50"] = (mid_band["mid_price"] - 0.50).abs()
    r = mid_band.sort_values("dist50").iloc[0]
    cost = float(np.clip(1.0 - r["yes_bid"], 0.01, 0.99))
    eff = cost + kalshi_taker_fee(cost)
    payoff = float(1 - int(r["outcome_yes"]))
    b_blind *= (1.0 + 0.03 * (payoff - eff) / eff)
    blind_eq.append(b_blind)

fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.8))

# Equity Curves
n_t = len(bt14_tkr.trades)
tbill_eq = 10_000.0 * (1.0 + 0.05) ** (np.linspace(0.0, 2.65, n_t + 1))

for eq, lbl, col, ls, lw in [
    (np.concatenate([[10_000.0], bt14_mkr.trades["bankroll_after"].to_numpy()]), f"T-14d Maker ({bt14_mkr.summary['total_return_pct']:+.1f}%, SR {bt14_mkr.summary['sharpe']:.2f})", BLUE, "-", 2.0),
    (np.concatenate([[10_000.0], bt14_tkr.trades["bankroll_after"].to_numpy()]), f"T-14d Net Taker ({bt14_tkr.summary['total_return_pct']:+.1f}%, SR {bt14_tkr.summary['sharpe']:.2f})", GREEN, "-", 2.4),
    (np.concatenate([[10_000.0], bt7_tkr.trades["bankroll_after"].to_numpy()]), f"T-7d Net Taker ({bt7_tkr.summary['total_return_pct']:+.1f}%, SR {bt7_tkr.summary['sharpe']:.2f})", INK, "-", 1.6),
    (np.asarray(blind_eq), f"Blind Short-YES Taker ({(b_blind/10000-1)*100:+.1f}%)", AMBER, "--", 1.5),
    (tbill_eq, f"5% T-Bill Cash Hurdle ({(tbill_eq[-1]/10000-1)*100:+.1f}%)", MUTED, ":", 1.5),
]:
    axes[0].plot(np.linspace(0, 100, len(eq)), eq, label=lbl, color=col, linestyle=ls, linewidth=lw)

axes[0].set_title("OOS Equity Curves vs. Market-Neutral Benchmarks ($10K Start)")
axes[0].set_xlabel("Chronological Sample Progress (% of Apr 2024 - Dec 2026)"); axes[0].set_ylabel("Bankroll ($)")
axes[0].legend(frameon=False, fontsize=7.6, loc="upper left"); axes[0].grid(True)

# Underwater Drawdown Comparison (T-14d Taker vs T-7d Taker)
dd14 = -bt14_tkr.trades["drawdown"].to_numpy() * 100.0
dd7 = -bt7_tkr.trades["drawdown"].to_numpy() * 100.0
axes[1].fill_between(np.linspace(0, 100, len(dd14)), dd14, 0.0, color=RED, alpha=0.18)
axes[1].plot(np.linspace(0, 100, len(dd14)), dd14, color=RED, linewidth=1.8, label=f"T-14d Taker MaxDD ({bt14_tkr.summary['max_drawdown_pct']:.1f}%)")
axes[1].plot(np.linspace(0, 100, len(dd7)), dd7, color=INK, linestyle="--", linewidth=1.4, label=f"T-7d Taker MaxDD ({bt7_tkr.summary['max_drawdown_pct']:.1f}%)")
axes[1].axhline(0.0, color=INK, linewidth=0.9)
axes[1].set_title("Underwater Drawdown Profile (%)")
axes[1].set_xlabel("Chronological Sample Progress (%)"); axes[1].set_ylabel("Drawdown (%)")
axes[1].legend(frameon=False, fontsize=8.3, loc="lower left"); axes[1].grid(True)

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 03 · Execution Friction Waterfall & Adverse-Slippage Breakeven Curve (`+0¢ → +8¢`)

Decomposing every cent of per-contract edge (`Gross Mid EV → Half-Spread → Kalshi Taker Fee → Net Taker EV`) and stressing execution with **additional adverse fill slippage (`+0¢` to `+8¢` on top of empirical bid-ask spread & taker fee)** to measure the exact live-trading cushion.""",
    ),
    (
        "code",
        """tr14 = bt14_tkr.trades.copy()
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
    axes[0].text(i, v + (0.45 if v >= 0 else -1.2), f"{v:+.2f}c", ha="center", fontsize=8.5, color=INK, fontweight="semibold")
axes[0].set_xticks(x_w); axes[0].set_xticklabels(["Gross Mid\\nRealized EV", "Half-Spread\\nCrossing", "Kalshi\\nTaker Fee", "Net Taker\\nRealized EV"], fontsize=8.2)
axes[0].set_ylim(min(wf_v) - 2.6, max(wf_v) + 2.8)
axes[0].set_title("T-14d Execution Friction Waterfall (c / $1 Contract)")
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
    axes[1].text(s_c, rv + (1.6 if rv >= 0 else -3.2), f"{rv:+.1f}%", ha="center", fontsize=7.8, color=INK, fontweight="semibold")
axes[1].set_title("Adverse-Fill Slippage Breakeven Curve (Beyond Spread + Fee)")
axes[1].set_xlabel("Extra Adverse Slippage (Cents / Contract)"); axes[1].set_ylabel("Mean Net Taker ROI (%)")
axes[1].set_ylim(min(slip_rois) - 7, max(slip_rois) + 7); axes[1].grid(True)

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 04 · Granular Regime Testing (Calendar Year · Price Zone · Side · Franchise vs. Original)

Auditing whether Net Taker alpha persists across every structural sub-regime rather than coming from one lucky year, price bucket, or film category.""",
    ),
    (
        "code",
        """tr14["year"] = pd.to_datetime(tr14["close_ts"], unit="s", utc=True).dt.year
tr14["price_zone"] = pd.cut(tr14["exec_cost"], bins=[0.0, 0.35, 0.65, 1.0], labels=["Longshot\\n(8-35c)", "Mid-Range\\n(35-65c)", "Favorite\\n(65-92c)"])
tr14["is_franchise"] = tr14["event_id"].apply(lambda e: fran_map.get(f"kalshi:{e}", 0))

fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.4))

def _bar_split(ax, grp_df, x_labels, title):
    xv = np.arange(len(grp_df))
    vals = grp_df["roi"].to_numpy() * 100.0
    ax.bar(xv, vals, color=[GREEN if v > 0 else RED for v in vals], width=0.52, alpha=0.86)
    ax.axhline(0.0, color=INK, lw=0.9)
    for i, (_, r) in enumerate(grp_df.iterrows()):
        if r["n"] > 0:
            v = r["roi"] * 100.0
            ax.text(i, v + (1.8 if v >= 0 else -5.5), f"{v:+.1f}%\\n(n={int(r['n'])}, {r['win']*100:.0f}%W)", ha="center", fontsize=7.3, color=INK, fontweight="semibold")
    ax.set_xticks(xv); ax.set_xticklabels(x_labels, fontsize=7.6)
    ax.set_ylim(min(-10, np.nanmin(vals) - 14), max(20, np.nanmax(vals) + 20))
    ax.set_title(title, fontsize=9.6); ax.grid(axis="y")

g_yr = tr14.groupby("year").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[0], g_yr, [str(y) for y in g_yr.index], "By Calendar Year")
axes[0].set_ylabel("Mean Net Taker ROI (%)")

g_pz = tr14.groupby("price_zone", observed=False).agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[1], g_pz, g_pz.index, "By Entry Price Zone")

g_sd = tr14.groupby("side").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[2], g_sd, [f"BUY {s}" for s in g_sd.index], "By Trade Direction")

g_fr = tr14.groupby("is_franchise").agg(n=("win", "count"), win=("win", "mean"), roi=("realized_roi", "mean"))
_bar_split(axes[3], g_fr, ["Original", "Franchise"], "Franchise vs. Original")

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 05 · 2D Parameter Sensitivity Heatmaps (`min_edge × kelly_mult`)

Testing whether strategy performance sits on a **broad, flat profitable plateau** across minimum net edge thresholds (`1¢–7¢`) and Kelly multipliers (`0.10x–0.50x`), rather than a brittle single-parameter spike.""",
    ),
    (
        "code",
        """edges = [0.01, 0.02, 0.03, 0.05, 0.07]
kmults = [0.10, 0.20, 0.25, 0.35, 0.50]
mat_ret = np.zeros((len(kmults), len(edges)))
mat_sr = np.zeros((len(kmults), len(edges)))
mat_dd = np.zeros((len(kmults), len(edges)))

for i, km in enumerate(kmults):
    cap = min(0.08, max(0.03, km * 0.16))
    for j, e in enumerate(edges):
        bt = run_fractional_kelly_backtest(sh14, "p_model", execution="taker", kelly_mult=km, max_movie_risk_pct=cap, min_edge=e)
        mat_ret[i, j] = bt.summary["total_return_pct"]
        mat_sr[i, j] = bt.summary["sharpe"]
        mat_dd[i, j] = bt.summary["max_drawdown_pct"]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.8))
for ax, mat, title, fmt, cmap in [
    (axes[0], mat_ret, "T-14d Net Taker Total Return (%) Plateau", "{:+.0f}%", "YlGn"),
    (axes[1], mat_sr, "T-14d Net Taker Sharpe Ratio Plateau", "{:.2f}", "Greens"),
]:
    im = ax.imshow(mat, cmap=cmap, aspect="auto")
    for i in range(len(kmults)):
        for j in range(len(edges)):
            v = mat[i, j]
            tcol = "#FFFFFF" if v > (np.max(mat) * 0.65) else INK
            ax.text(j, i, fmt.format(v), ha="center", va="center", color=tcol, fontsize=8.6, fontweight="semibold")
    ax.set_xticks(np.arange(len(edges))); ax.set_xticklabels([f">={int(e*100)}c" for e in edges])
    ax.set_yticks(np.arange(len(kmults))); ax.set_yticklabels([f"{km:.2f}x Kelly" for km in kmults])
    ax.set_xlabel("Min Net Edge Filter"); ax.set_title(title)

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 06 · Outlier & Trade Attribution Audit (`Leave-Top-K-Winners-Out K = 0..8`)

Deleting up to the **8 luckiest winning movies** (`~18%` of all trades!) to verify that Net Taker profitability is broad-based across the portfolio and not dependent on 1–2 outlier home runs.""",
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
axes[0].set_title("Leave-Top-K-Winners-Out (T-14d Net Taker Avg ROI)")
axes[0].set_ylabel("Mean Net Taker ROI (%)"); axes[0].grid(axis="y")

# Trade-Level Realized ROI Distribution
axes[1].hist(tr14["realized_roi"] * 100.0, bins=14, color=INK, alpha=0.82, edgecolor="#FFFFFF", rwidth=0.88)
axes[1].axvline(0.0, color=RED, linestyle="--", linewidth=1.2)
axes[1].axvline(tr14["realized_roi"].mean() * 100.0, color=GREEN, linewidth=2.0, label=f"Mean {tr14['realized_roi'].mean()*100:+.1f}%")
axes[1].axvline(tr14["realized_roi"].median() * 100.0, color=BLUE, linestyle=":", linewidth=1.8, label=f"Median {tr14['realized_roi'].median()*100:+.1f}%")
axes[1].set_title("Per-Movie Net Taker Realized ROI Distribution")
axes[1].set_xlabel("Realized Trade ROI (%)"); axes[1].set_ylabel("Movies")
axes[1].legend(frameon=False, fontsize=8.2); axes[1].grid(axis="y")

plt.tight_layout(); plt.show()

print("=== TOP 5 WINNING MOVIES (T-14d NET TAKER) ===")
cols_show = ["title", "strike", "side", "exec_cost", "realized_roi", "pnl_usd"]
top5 = tr14.sort_values("pnl_usd", ascending=False).head(5)[cols_show].copy()
top5["realized_roi"] = (top5["realized_roi"] * 100).round(1)
top5["pnl_usd"] = top5["pnl_usd"].round(0)
print(top5.to_string(index=False))
print("\\n=== BOTTOM 5 LOSING MOVIES (T-14d NET TAKER) ===")
bot5 = tr14.sort_values("pnl_usd", ascending=True).head(5)[cols_show].copy()
bot5["realized_roi"] = (bot5["realized_roi"] * 100).round(1)
bot5["pnl_usd"] = bot5["pnl_usd"].round(0)
print(bot5.to_string(index=False))""",
    ),
    (
        "md",
        """## 07 · 1,000-Trial Random-Side Permutation Null & 2,000-Resample Movie-Clustered Bootstrap

Formal non-parametric hypothesis tests:
* **Left:** Randomly flipping `YES/NO` across the exact same traded strikes 1,000 times quantifies the true microstructure friction null (what an uninformed taker loses to spread + fee).
* **Right:** 2,000-resample **movie-clustered block bootstrap** of Net Taker Avg ROI gives the exact 95% confidence interval.""",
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
perm_p = float(np.mean(null_r >= obs_roi))

# 2,000-Resample Movie-Clustered Bootstrap of Observed Net Taker Avg ROI
roi_arr = tr14["realized_roi"].to_numpy() * 100.0
boot_means = np.array([float(np.mean(rng_p.choice(roi_arr, size=len(roi_arr), replace=True))) for _ in range(2000)])
ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
boot_p = float(min(1.0, 2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0))))

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5))

axes[0].hist(null_r, bins=24, color=MUTED, alpha=0.65, edgecolor="#FFFFFF")
axes[0].axvline(obs_roi, color=GREEN, lw=2.2, label=f"Observed {obs_roi:+.1f}% (p={perm_p:.3f})")
axes[0].axvline(null_r.mean(), color=RED, linestyle="--", lw=1.4, label=f"Random Taker Null ({null_r.mean():+.1f}%)")
axes[0].set_title("1,000-Trial Random-Side Permutation Null")
axes[0].set_xlabel("Mean Net Taker ROI (%)"); axes[0].set_ylabel("Trials")
axes[0].legend(frameon=False, fontsize=8.0, loc="upper left"); axes[0].grid(axis="y")

axes[1].hist(boot_means, bins=26, color=GREEN, alpha=0.68, edgecolor="#FFFFFF")
axes[1].axvline(0.0, color=RED, linestyle="--", lw=1.4, label="Zero-EV Threshold (0%)")
axes[1].axvline(ci_lo, color=INK, linestyle=":", lw=1.5, label=f"95% CI [{ci_lo:+.1f}%, {ci_hi:+.1f}%]")
axes[1].axvline(ci_hi, color=INK, linestyle=":", lw=1.5)
axes[1].set_title(f"2,000-Resample Movie-Clustered Bootstrap (p={boot_p:.3f})")
axes[1].set_xlabel("Bootstrapped Mean Net Taker ROI (%)"); axes[1].set_ylabel("Resamples")
axes[1].legend(frameon=False, fontsize=8.0, loc="upper left"); axes[1].grid(axis="y")

plt.tight_layout(); plt.show()""",
    ),
    (
        "md",
        """## 08 · 2,000-Path Spaghetti Monte Carlo Proof (Equity Fan, Tail MaxDD & Alpha-Decay Stress)

Simulating **2,000 forward 100-movie seasons** (`$10,000` start, ~2 years of live RT markets) to quantify sequence/path risk, **95th/99th percentile Tail Max-Drawdown**, and survival under **`-2%` and `-4%` win-rate alpha-decay shocks** (modeling sharper future market makers).""",
    ),
    (
        "code",
        """rng = np.random.default_rng(42)
N_PATHS, N_HORIZON = 2000, 100
rois_emp = tr14["realized_roi"].to_numpy(dtype=float)
kfull_emp = tr14["kelly_full"].to_numpy(dtype=float)
win_emp = tr14["win"].to_numpy(dtype=float)

def run_mc(kelly_mult=0.25, max_cap=0.04, alpha_haircut=0.0):
    eq_paths = np.zeros((N_PATHS, N_HORIZON + 1), dtype=float)
    eq_paths[:, 0] = 10_000.0
    max_dds = np.zeros(N_PATHS, dtype=float)
    idx_mat = rng.integers(0, len(rois_emp), size=(N_PATHS, N_HORIZON))
    for p in range(N_PATHS):
        b = 10_000.0; pk = 10_000.0; mdd = 0.0
        for t in range(N_HORIZON):
            j = idx_mat[p, t]
            frac = min(max_cap, kelly_mult * kfull_emp[j])
            r_t = -1.0 if (alpha_haircut > 0.0 and win_emp[j] > 0.5 and rng.random() < alpha_haircut) else rois_emp[j]
            b *= (1.0 + frac * r_t)
            pk = max(pk, b)
            mdd = max(mdd, (pk - b) / max(pk, 1e-9))
            eq_paths[p, t + 1] = b
        max_dds[p] = mdd * 100.0
    return eq_paths, max_dds

eq_15, dd_15 = run_mc(0.15, 0.03, 0.0)
eq_25, dd_25 = run_mc(0.25, 0.04, 0.0)
eq_50, dd_50 = run_mc(0.50, 0.06, 0.0)
eq_dec2, dd_dec2 = run_mc(0.25, 0.04, 0.02)
eq_dec4, dd_dec4 = run_mc(0.25, 0.04, 0.04)

fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))
t_ax = np.arange(N_HORIZON + 1)
p05, p50, p95 = np.percentile(eq_25, [5, 50, 95], axis=0)

# (a) Proper 200-Path Spaghetti Fan + Percentile Contours
for k_p in np.linspace(0, N_PATHS - 1, 200, dtype=int):
    axes[0].plot(t_ax, eq_25[k_p], color=GREEN if eq_25[k_p, -1] >= 10_000.0 else RED, alpha=0.075, lw=0.75, zorder=1)
axes[0].plot(t_ax, p95, color=GREEN, linestyle="--", lw=1.3, label=f"95th (${p95[-1]:,.0f})", zorder=3)
axes[0].plot(t_ax, p05, color=RED, linestyle="--", lw=1.3, label=f"5th (${p05[-1]:,.0f})", zorder=3)
axes[0].plot(t_ax, p50, color=INK, lw=2.3, label=f"Median (${p50[-1]:,.0f})", zorder=4)
axes[0].plot(t_ax, np.median(eq_dec4, axis=0), color=AMBER, linestyle=":", lw=1.9, label=f"-4% Decay Med (${np.median(eq_dec4[:,-1]):,.0f})", zorder=4)
axes[0].axhline(10_000.0, color=MUTED, lw=0.9, zorder=2)
axes[0].set_ylim(5_000.0, min(np.percentile(eq_25[:, -1], 99.0) * 1.08, 120_000.0))
axes[0].set_title("2,000-Path Monte Carlo Spaghetti Fan (200 Shown)")
axes[0].set_xlabel("Forward Traded Movies"); axes[0].set_ylabel("Bankroll ($)")
axes[0].legend(frameon=False, fontsize=7.3, loc="upper left"); axes[0].grid(True)

# (b) Tail Max Drawdown Distribution
axes[1].hist(dd_25, bins=26, color=RED, alpha=0.70, edgecolor="#FFFFFF", label=f"0.25x Kelly (Med {np.median(dd_25):.1f}%)")
axes[1].axvline(np.percentile(dd_25, 95), color=RED, lw=1.8, label=f"95th Tail DD = {np.percentile(dd_25, 95):.1f}%")
axes[1].axvline(np.percentile(dd_25, 99), color=INK, linestyle="--", lw=1.5, label=f"99th Tail DD = {np.percentile(dd_25, 99):.1f}%")
axes[1].set_title("Monte Carlo Tail Max-Drawdown Distribution")
axes[1].set_xlabel("Max Drawdown (%)"); axes[1].set_ylabel("Simulated Paths")
axes[1].legend(frameon=False, fontsize=7.6, loc="upper right"); axes[1].grid(axis="y")

# (c) Risk-of-Ruin vs Profit Probability Matrix
mc_cfgs = [
    ("0.15x Kelly\\n(3% Cap)", eq_15, dd_15),
    ("0.25x Kelly\\n(4% Cap)", eq_25, dd_25),
    ("0.25x Kelly\\n(-2% Decay)", eq_dec2, dd_dec2),
    ("0.25x Kelly\\n(-4% Decay)", eq_dec4, dd_dec4),
    ("0.50x Kelly\\n(6% Cap)", eq_50, dd_50),
]
p_prof = [float(np.mean(e[:, -1] > 10_000.0) * 100.0) for _, e, _ in mc_cfgs]
p_dd20 = [float(np.mean(d >= 20.0) * 100.0) for _, _, d in mc_cfgs]
xm = np.arange(len(mc_cfgs)); wm = 0.34
axes[2].bar(xm - wm/2, p_prof, width=wm, color=GREEN, alpha=0.86, label="P(Profit > 0%)")
axes[2].bar(xm + wm/2, p_dd20, width=wm, color=RED, alpha=0.82, label="P(MaxDD >= 20%)")
for i, (pp, pd2) in enumerate(zip(p_prof, p_dd20)):
    axes[2].text(xm[i] - wm/2, pp + 1.5, f"{pp:.0f}%", ha="center", fontsize=7.6, color=INK, fontweight="semibold")
    axes[2].text(xm[i] + wm/2, pd2 + 1.5, f"{pd2:.0f}%", ha="center", fontsize=7.6, color=RED, fontweight="semibold")
axes[2].set_xticks(xm); axes[2].set_xticklabels([c[0] for c in mc_cfgs], fontsize=7.1)
axes[2].set_ylim(0, 115); axes[2].set_title("Profit Probability vs. 20% Drawdown Risk")
axes[2].set_ylabel("Probability (%)"); axes[2].legend(frameon=False, fontsize=7.6); axes[2].grid(axis="y")

plt.tight_layout(); plt.show()

print(pd.DataFrame([
    {
        "Scenario": lbl.replace("\\n", " "),
        "Median $": f"${np.median(e[:,-1]):,.0f}",
        "P05 $": f"${np.percentile(e[:,-1], 5):,.0f}",
        "P(Profit)": f"{np.mean(e[:,-1] > 10000)*100:.1f}%",
        "Med DD": f"{np.median(d):.1f}%",
        "P95 DD": f"{np.percentile(d, 95):.1f}%",
        "P99 DD": f"{np.percentile(d, 99):.1f}%",
        "P(DD>=20%)": f"{np.mean(d >= 20)*100:.1f}%",
    }
    for lbl, e, d in mc_cfgs
]).to_string(index=False))""",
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
