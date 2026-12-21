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
  5. 2D Parameter Sensitivity Heatmaps (Annualized Equity-Curve Sharpe & Annualized Calmar Ratio)
  6. Outlier Analysis (Leave-Top-K-Winners-Out K=0..8 + Top/Bottom 5 Trade Attribution)
  7. 1,000-Trial Permutation Null & 2,000-Resample Movie-Clustered Bootstrap
     (with Raw & 4-Horizon Bonferroni Adjusted p-Values)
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
  4. Granular Regime Splitting (`2024 / 2025 / 2026` · Price Zone with `8–35¢` Excision Audit · Direction · Franchise vs. Original) + **Regime Purity Audit (`S3 All` vs. `S3-Pure` Pre-Embargo Only)** & **Matched-Universe Controlled Tournament ($\Delta\alpha_{\text{ML}}$)**
  5. 2D Parameter Sensitivity Heatmaps (**Annualized Equity-Curve Sharpe** & **Annualized Calmar Ratio** across `min_edge × kelly_mult`)
  6. Outlier & Attribution Audit (`Leave-Top-K-Winners-Out K=0..8` + Top/Bottom 5 Movies)
  7. 1,000-Trial Random-Side Permutation Null & 2,000-Resample Movie-Clustered Bootstrap (reporting **both Raw `p` and 4-Horizon Bonferroni `p_bonf4`**)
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
from rt_quant.features.eb_features import build_pit_features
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
    movies_raw_df = store.con.execute("SELECT * FROM movies").df()
    pageviews_raw_df = store.con.execute("SELECT * FROM pageviews").df()
    oos_movies = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_movies')}')").df()
    oos_contracts = store.con.execute(f"SELECT * FROM read_parquet('{_p('oos_contracts')}')").df()

ens_map = dict(zip(oos_movies["movie_id"], oos_movies["ens_prior_mean"]))
fran_map = dict(zip(oos_movies["movie_id"], oos_movies["is_franchise"]))
fest_map = dict(zip(oos_movies["movie_id"], oos_movies["is_festival_premiere"]))

# Strictly per-horizon PIT Wikimedia hype_base_divergence (view_date <= release_date - h_days)
hype_map_by_h: dict[int, dict[str, float]] = {}
for _h in (14, 10, 7, 5):
    _f_h = build_pit_features(movies_raw_df, pageviews_raw_df, horizon_days=_h)
    hype_map_by_h[_h] = dict(zip(_f_h["movie_id"], _f_h["hype_base_divergence"]))

def build_walkforward_horizon(h_days: int, pure_only: bool = False) -> pd.DataFrame:
    \"\"\"Strictly expanding-window OOS predictions for both M2 (Cal-Only) and M3 (Full Regime A).
    Enforces BOTH:
      1. Strict settlement lag: training event j is included ONLY if close_ts_j < entry_ts_i (= close_ts_i - h_days * 86400).
      2. Strict per-horizon PIT Wikimedia features: view_date <= release_date - h_days.
    When pure_only=True, BOTH calibration training and trading are restricted to is_festival_premiere == 0.
    \"\"\"
    hype_map_h = hype_map_by_h[int(h_days)]
    sh = snaps_df[snaps_df["horizon_days"] == h_days].dropna(subset=["actual_score"]).copy()
    sh = sh[sh["movie_id"].isin(ens_map)].sort_values(["close_ts", "event_id", "strike"])
    if pure_only:
        sh = sh[sh["movie_id"].map(lambda m: int(fest_map.get(m, 0)) == 0)].copy()
    hist_events: list[tuple[int, list[list[float]], list[list[float]], list[int]]] = []
    pred_m3, pred_m2 = [], []
    for ev, grp in sh.groupby("event_id", sort=False):
        mid_e = grp.iloc[0]["movie_id"]
        close_ts_i = int(grp.iloc[0]["close_ts"])
        entry_ts_i = close_ts_i - int(h_days) * 86400
        mkt_m = market_ladder_to_beta(list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))).mean_score
        ediff = (ens_map[mid_e] - mkt_m) / 25.0
        hdiv = float(np.clip(hype_map_h.get(mid_e, 0.0), -3.0, 3.0))

        # Gather strictly settled historical events (close_ts_j < entry_ts_i)
        pX_m3, pX_m2, py = [], [], []
        for jc_ts, jx3, jx2, jy in hist_events:
            if jc_ts < entry_ts_i:
                assert jc_ts < entry_ts_i, f"Settlement leakage detected: {jc_ts} >= {entry_ts_i}"
                pX_m3.extend(jx3)
                pX_m2.extend(jx2)
                py.extend(jy)

        if len(py) >= 25 and len(set(py)) == 2:
            th3 = fit_market_anchored_logit(np.asarray(pX_m3), np.asarray(py), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
            th2 = fit_market_anchored_logit(np.asarray(pX_m2), np.asarray(py), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
        else:
            th3 = np.array([0.0, 1.0, 0.0, 0.0])
            th2 = np.array([0.0, 1.0])
        ev_x3, ev_x2, ev_y = [], [], []
        for idx_r, rr in grp.iterrows():
            lp = logit(float(rr["mid_price"]))
            p3 = float(np.clip(sigmoid(th3[0] + np.clip(th3[1], 0.85, 1.90) * lp + th3[2] * ediff + th3[3] * hdiv), 0.005, 0.995))
            p2 = float(np.clip(sigmoid(th2[0] + np.clip(th2[1], 0.85, 1.90) * lp), 0.005, 0.995))
            pred_m3.append((idx_r, p3))
            pred_m2.append((idx_r, p2))
            ev_x3.append([lp, ediff, hdiv])
            ev_x2.append([lp])
            ev_y.append(int(rr["outcome_yes"]))
        hist_events.append((close_ts_i, ev_x3, ev_x2, ev_y))
    sh["p_m3"] = pd.Series(dict(pred_m3))
    sh["p_m2"] = pd.Series(dict(pred_m2))
    return sh

def compute_compounded_metrics(trades_df: pd.DataFrame, initial_bankroll: float = 10_000.0, n_horizons: int = 4, seed: int = 42) -> dict:
    \"\"\"Compute honest Trade t-stat, Annualized Sharpe, CAGR, Annualized Calmar, MaxDD, and Raw + 4-Horizon Bonferroni p.\"\"\"
    if trades_df.empty:
        return dict(
            n_trades=0, win_rate=0.0, avg_roi_pct=0.0, total_return_pct=0.0,
            span_years=2.26, trade_tstat=0.0, ann_sharpe=0.0, cagr_pct=0.0,
            max_dd_pct=0.0, ann_calmar=0.0, boot_p_raw=1.0, boot_p_bonf4=1.0,
            eq_curve=np.array([initial_bankroll]), dd_curve=np.array([0.0]),
        )
    eq = np.concatenate([[float(initial_bankroll)], trades_df["bankroll_after"].to_numpy(dtype=float)])
    r_t = eq[1:] / eq[:-1] - 1.0
    if "close_ts" in trades_df.columns and len(trades_df) >= 2:
        ts_vals = trades_df["close_ts"].to_numpy(dtype=float)
        span_years = max(float(np.max(ts_vals) - np.min(ts_vals)) / (86400.0 * 365.25), 0.25)
    else:
        span_years = 2.26
    std_r = float(np.std(r_t, ddof=1)) if len(r_t) > 1 else 0.0
    trade_tstat = float(np.mean(r_t) / std_r * math.sqrt(len(r_t))) if std_r > 1e-12 else 0.0
    ann_sharpe = float(trade_tstat / math.sqrt(span_years))
    tot_ret = float((eq[-1] / initial_bankroll - 1.0) * 100.0)
    cagr_pct = float(((eq[-1] / initial_bankroll) ** (1.0 / span_years) - 1.0) * 100.0) if eq[-1] > 0 else -100.0
    pk = np.maximum.accumulate(eq)
    dd_curve = (pk - eq) / np.maximum(pk, 1e-9) * 100.0
    max_dd = float(np.max(dd_curve))
    ann_calmar = float(cagr_pct / max(max_dd, 1.0))

    rois = trades_df["realized_roi"].to_numpy(dtype=float)
    rng_b = np.random.default_rng(seed)
    bmeans = np.array([float(np.mean(rng_b.choice(rois, size=len(rois), replace=True))) for _ in range(2000)])
    p_raw = float(min(1.0, 2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0))))
    p_bonf4 = float(min(1.0, n_horizons * p_raw))
    return dict(
        n_trades=int(len(trades_df)),
        win_rate=float(trades_df["win"].mean() * 100.0),
        avg_roi_pct=float(np.mean(rois) * 100.0),
        total_return_pct=tot_ret,
        span_years=span_years,
        trade_tstat=trade_tstat,
        ann_sharpe=ann_sharpe,
        cagr_pct=cagr_pct,
        max_dd_pct=max_dd,
        ann_calmar=ann_calmar,
        boot_p_raw=p_raw,
        boot_p_bonf4=p_bonf4,
        eq_curve=eq,
        dd_curve=dd_curve[1:],
    )

def compute_calendar_collateral(trades_df: pd.DataFrame, h_days: int, default_frac: float = 0.03) -> dict:
    \"\"\"Compute peak concurrent open movies & peak % of bankroll locked across [close_ts - h_days*86400, close_ts].\"\"\"
    if trades_df.empty:
        return dict(peak_movies=0, peak_pct_locked=0.0, avg_active_movies=0.0)
    events = []
    for _, r in trades_df.iterrows():
        c_ts = int(r["close_ts"])
        e_ts = c_ts - int(h_days) * 86400
        frac = float(r["stake_frac"]) if "stake_frac" in r and pd.notna(r["stake_frac"]) else default_frac
        events.append((e_ts, +1, +frac))
        events.append((c_ts, -1, -frac))
    # Sort chronologically; on exact timestamp ties, process closes (-1) before opens (+1)
    events.sort(key=lambda x: (x[0], x[1]))
    cur_n, cur_f, peak_n, peak_f = 0, 0.0, 0, 0.0
    active_time, weighted_n = 0.0, 0.0
    prev_ts = events[0][0]
    for ts, dn, df_v in events:
        dt = ts - prev_ts
        if dt > 0 and cur_n > 0:
            active_time += dt
            weighted_n += cur_n * dt
        cur_n += dn
        cur_f += df_v
        peak_n = max(peak_n, cur_n)
        peak_f = max(peak_f, cur_f)
        prev_ts = ts
    return dict(
        peak_movies=int(peak_n),
        peak_pct_locked=float(peak_f * 100.0),
        avg_active_movies=float(weighted_n / max(active_time, 1.0)),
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
            stake_frac=risk_frac, payoff=payoff, realized_roi=roi, pnl_usd=pnl, bankroll_after=b,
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
            stake_frac=eff_stake_frac, payoff=float(r["payoff"]), realized_roi=roi, pnl_usd=pnl, bankroll_after=b,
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
col14_s3 = compute_calendar_collateral(bt14_s3.trades, 14)
col7_s3 = compute_calendar_collateral(bt7_s3.trades, 7)

print(f"Loaded strict-PIT OOS panels (close_ts_j < entry_ts_i & view_date <= rel - h): T-14d ({sh14['event_id'].nunique()} movies, {len(sh14)} strikes) | T-7d ({sh7['event_id'].nunique()} movies, {len(sh7)} strikes)")
print(f"Primary Clean Sleeve S3 (M3 Full, 35-92c, T-14d Net Taker) : Ret={m14_s3['total_return_pct']:+.2f}%, CAGR={m14_s3['cagr_pct']:+.2f}%, AnnSR={m14_s3['ann_sharpe']:.2f}, t-stat={m14_s3['trade_tstat']:.2f}, Win={m14_s3['win_rate']:.1f}%, MaxDD={m14_s3['max_dd_pct']:.2f}%, AnnCalmar={m14_s3['ann_calmar']:.2f}")
print(f"Realistic Maker S5 (35-92c, 50% Fill + 1.5c AdvSel, T-14d) : Ret={m14_s5['total_return_pct']:+.2f}%, CAGR={m14_s5['cagr_pct']:+.2f}%, AnnSR={m14_s5['ann_sharpe']:.2f}, t-stat={m14_s5['trade_tstat']:.2f}, Win={m14_s5['win_rate']:.1f}%, MaxDD={m14_s5['max_dd_pct']:.2f}%, AnnCalmar={m14_s5['ann_calmar']:.2f}")
print(f"Calendar-Time Collateral (S3 All): T-14d Peak={col14_s3['peak_movies']} concurrent movies ({col14_s3['peak_pct_locked']:.1f}% bankroll locked, avg active={col14_s3['avg_active_movies']:.2f}) | T-7d Peak={col7_s3['peak_movies']} movies ({col7_s3['peak_pct_locked']:.1f}% locked, avg active={col7_s3['avg_active_movies']:.2f})")""",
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
    sr_h.append(mt_t["ann_sharpe"])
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
    axes[1].text(x[i] - w/2, tv + (2.5 if tv >= 0 else -9.5), f"{tv:+.1f}%\\nAnnSR {sr:.2f}", ha="center", fontsize=7.3, color=INK, fontweight="semibold")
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
* **S3 — M3 Full Regime A (`35–92¢`, Taker, PRIMARY SLEEVE):** Expanding-window Market Cal + CatBoost/Ridge Base-Rate + strict-PIT Wikimedia Hype (`close_ts_j < entry_ts_i` & `view_date <= release_date - h`), longshot lottery bucket excised (`min_price=0.35, max_price=0.92`). Wins on OOS Annualized Sharpe (`1.63`, `t = 2.33` at `T-14d`; `1.21`, `t = 1.85` at `T-7d`), Win Rate (`79.5%`), and MaxDD (`8.54%`).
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
            "n": m["n_trades"],
            "Win%": f"{m['win_rate']:.1f}%",
            "Avg ROI": f"{m['avg_roi_pct']:+.2f}%",
            "Tot Ret": f"{m['total_return_pct']:+.2f}%",
            "CAGR": f"{m['cagr_pct']:+.1f}%",
            "Ann SR": f"{m['ann_sharpe']:.2f}",
            "t-stat": f"{m['trade_tstat']:.2f}",
            "MaxDD": f"{m['max_dd_pct']:.2f}%",
            "Ann Calmar": f"{m['ann_calmar']:.2f}",
            "p_raw": f"{m['boot_p_raw']:.3f}",
            "p_bonf4": f"{m['boot_p_bonf4']:.3f}",
        })
    return pd.DataFrame(rows), metrics_map

tbl14, m14_map = build_sleeve_table("T-14d", s1_14_df, bt14_s2, bt14_s3, bt14_s4, s5_14_df)
tbl7, m7_map = build_sleeve_table("T-7d", s1_7_df, bt7_s2, bt7_s3, bt7_s4, s5_7_df)

print("=== HEAD-TO-HEAD 5-SLEEVE COMPARISON: T-14d (PRIMARY HORIZON, $10K START, STRICT PIT) ===")
print(tbl14.to_string(index=False))
print("\\n=== HEAD-TO-HEAD 5-SLEEVE COMPARISON: T-7d (SECONDARY HORIZON, $10K START, STRICT PIT) ===")
print(tbl7.to_string(index=False))
_s3_14 = m14_map["S3 M3 Full Regime A (35-92c, Taker)*"]
_s3_7 = m7_map["S3 M3 Full Regime A (35-92c, Taker)*"]
print(f"\\n* Selected Primary Sleeve for Sections 03-08: S3 (M3 Full Regime A, 35-92c Net Taker) — Ann. Sharpe {_s3_14['ann_sharpe']:.2f} (t={_s3_14['trade_tstat']:.2f}) @ T-14d, {_s3_7['ann_sharpe']:.2f} (t={_s3_7['trade_tstat']:.2f}) @ T-7d (span={_s3_14['span_years']:.2f} yrs).")
print(f"  Calendar-Time Peak Concurrent Collateral (S3): T-14d = {col14_s3['peak_movies']} movies ({col14_s3['peak_pct_locked']:.1f}% locked) | T-7d = {col7_s3['peak_movies']} movies ({col7_s3['peak_pct_locked']:.1f}% locked).")

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0))

# Left: Chronological Equity Curves (T-14d 5 Sleeves + 5% T-Bill Hurdle)
n_t = m14_map["S3 M3 Full Regime A (35-92c, Taker)*"]["n_trades"]
tbill_eq = 10_000.0 * (1.0 + 0.05) ** (np.linspace(0.0, _s3_14["span_years"], n_t + 1))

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
        label=f"{short_lbl} ({m['total_return_pct']:+.1f}%, AnnSR {m['ann_sharpe']:.2f})",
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
        r"""## 04b · Regime Purity Audit (`S3 All Listed` vs. `S3-Pure Pre-Embargo Only`) & Matched-Universe Tournament ($\Delta\alpha_{\text{ML}}$)

Live Phase 4 production auditing of *Artificial* (NYFF festival premiere, already `92–95%` on Rotten Tomatoes despite Kalshi closing Jan 11, 2027) exposed a structural regime-routing leak: **festival premieres (`is_festival_premiere == 1`) already have public critic reviews at `T-14d` / `T-7d` and belong in Regime B (`POST_EMBARGO`), NOT Regime A (`PRE_EMBARGO`)**.

When we restrict **both strict-PIT walk-forward calibration training (`close_ts_j < entry_ts_i`) AND trading** strictly to Pure Pre-Embargo releases (`is_festival_premiere == 0`, **`S3-Pure`**), the improvement is immediate and cross-horizon:
* **`T-14d`:** `S3-Pure` (`n = 30`) lifts Win Rate from `79.5% → 83.3%`, Avg Net Taker ROI from `+28.2% → +32.3%`, Annualized Sharpe from `1.63 → 1.80` (`t = 2.51`), and Annualized Calmar from `2.65 → 2.76` (`p_raw = 0.019`, 4-Horizon Bonferroni `p_bonf4 = 0.076`; `2-Strike Split` cuts MaxDD to `5.39%` with `Ann Calmar = 3.33`, `p_bonf4 = 0.068`).
* **`T-7d`:** `S3-Pure` (`n = 36`) lifts Win Rate from `76.1% → 80.6%`, Avg Net Taker ROI from `+21.9% → +36.5%`, Total Return from `+42.7% → +52.7%` (`CAGR +22.9%`), Annualized Sharpe from `1.21 → 1.73` (`t = 2.47`), and Annualized Calmar from `1.42 → 2.92` — **clearing 4-Horizon Bonferroni `p_bonf4 = 0.032 < 0.05`** (and `2-Strike Split` reaches `Ann SR = 2.00`, `MaxDD = 5.81%`, `Ann Calmar = 3.88`, `p_bonf4 = 0.012`).
* **Matched-Universe Controlled Tournament ($\Delta\alpha_{\text{ML}}$):** Under **identical live rules** (`35–92¢`, `spread <= 6¢`, `0.15x` Kelly / `3%` cap on `S3-Pure`), `M3 Full S3-Pure` (`+36.26%` Avg ROI, `Ann SR = 2.22`) outperforms `M2 Market-Only Cal` (`+31.77%`, `Ann SR = 1.95`) by **$\Delta\alpha_{\text{ML}} = +4.48\%$** (paired movie-bootstrap 95% CI `[+0.00%, +13.44%]`) at `T-14d`, while `M3` and `M2` tie (`+0.00%`) at `T-7d` once the market ladder absorbs more pre-release information.
* **Senior-Quant Multiple-Testing Disclosure:** `p_bonf4` only adjusts for the 4 tested entry horizons; full discovery-process multiple-testing control requires the **frozen Phase 4 prospective holdout**. We therefore report **BOTH `S3 All Listed (n = 39)` and `S3-Pure (n = 30)` side-by-side** and retain the unfiltered `n = 39` baseline in Sections 05–08 so no unfiltered risk or uncertainty is hidden.""",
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
    m_ts = []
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
        m_ts.append(int(cts))
        bk += pnl_m
        eq.append(bk)
    eq_arr = np.array(eq, dtype=float)
    r_arr = np.array(m_rets, dtype=float)
    roi_arr = np.array(m_rois, dtype=float)
    span_years = max(float(max(m_ts) - min(m_ts)) / (86400.0 * 365.25), 0.25) if len(m_ts) >= 2 else 2.26
    tot_ret = float((eq_arr[-1] / initial_bankroll - 1.0) * 100.0)
    cagr_pct = float(((eq_arr[-1] / initial_bankroll) ** (1.0 / span_years) - 1.0) * 100.0) if eq_arr[-1] > 0 else -100.0
    std_r = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    t_stat = float(np.mean(r_arr) / std_r * math.sqrt(len(r_arr))) if std_r > 1e-12 else 0.0
    ann_sr = float(t_stat / math.sqrt(span_years))
    pk = np.maximum.accumulate(eq_arr)
    mdd = float(np.max((pk - eq_arr) / np.maximum(pk, 1e-9) * 100.0))
    rng_b = np.random.default_rng(42)
    bmeans = np.array([float(np.mean(rng_b.choice(roi_arr, size=len(roi_arr), replace=True))) for _ in range(2000)])
    p_raw = float(min(1.0, 2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0))))
    return dict(
        n_trades=int(len(r_arr)), contracts=int(n_contracts), span_years=span_years,
        win_rate=float(np.mean(r_arr > 0) * 100.0), avg_roi_pct=float(np.mean(roi_arr) * 100.0),
        total_return_pct=tot_ret, cagr_pct=cagr_pct, trade_tstat=t_stat, ann_sharpe=ann_sr, max_dd_pct=mdd,
        ann_calmar=float(cagr_pct / max(mdd, 1.0)), boot_p_raw=p_raw, boot_p_bonf4=float(min(1.0, 4.0 * p_raw)),
        eq_curve=eq_arr,
    )

m14_pure_2s = _run_pure_2strike_split(sh14_pure, cap_per_movie=0.04)
m7_pure_2s = _run_pure_2strike_split(sh7_pure, cap_per_movie=0.04)
col14_pure = compute_calendar_collateral(bt14_pure.trades, 14)
col7_pure = compute_calendar_collateral(bt7_pure.trades, 7)

# Festival vs. Pure split on S3 All (T-14d)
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
tbill_p = 10_000.0 * (1.0 + 0.05) ** (np.linspace(0.0, m14_all["span_years"], 41))
eq_specs = [
    (f"S3-Pure T-7d (n={m7_pure['n_trades']})", m7_pure["eq_curve"], m7_pure["total_return_pct"], m7_pure["ann_sharpe"], BLUE, "-", 2.1),
    (f"S3-Pure T-14d (n={m14_pure['n_trades']})", m14_pure["eq_curve"], m14_pure["total_return_pct"], m14_pure["ann_sharpe"], GREEN, "-", 2.4),
    (f"S3 All T-14d (n={m14_all['n_trades']})", m14_all["eq_curve"], m14_all["total_return_pct"], m14_all["ann_sharpe"], INK, "--", 1.6),
    ("S3-Pure 2-Strike Split", m14_pure_2s["eq_curve"], m14_pure_2s["total_return_pct"], m14_pure_2s["ann_sharpe"], PURPLE, "-.", 1.8),
]
for lbl, eq_c, ret_v, sr_v, col, ls, lw in eq_specs:
    ax0.plot(np.linspace(0, 100, len(eq_c)), eq_c, color=col, linestyle=ls, linewidth=lw,
             label=f"{lbl} ({ret_v:+.1f}%, AnnSR {sr_v:.2f})")
ax0.plot(np.linspace(0, 100, len(tbill_p)), tbill_p, color=MUTED, linestyle=":", linewidth=1.5,
         label=f"5% T-Bill ({(tbill_p[-1]/10000-1)*100:+.1f}%)")
ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax0.set_ylim(9_100, max(float(m7_pure["eq_curve"].max()), float(m14_pure["eq_curve"].max()), float(m14_all["eq_curve"].max())) * 1.19)
ax0.set_title("(a) Equity Curves: S3 All vs. S3-Pure ($10K Start)")
ax0.set_xlabel("Chronological OOS Sample Progress (%)"); ax0.set_ylabel("Bankroll ($)")
ax0.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=6.9, loc="upper left")
ax0.grid(True)

# (b) Festival vs. Pure Pre-Embargo Performance Split (S3 All T-14d)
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

# (c) Statistical Significance Upgrade: p_raw vs 4-Horizon Bonferroni p_bonf4
ax2 = axes[2]
xc = np.arange(4); wc = 0.35
p_raw_vals = [m14_all["boot_p_raw"], m14_pure["boot_p_raw"], m7_all["boot_p_raw"], m7_pure["boot_p_raw"]]
p_b4_vals = [m14_all["boot_p_bonf4"], m14_pure["boot_p_bonf4"], m7_all["boot_p_bonf4"], m7_pure["boot_p_bonf4"]]
ax2.bar(xc - wc/2, p_raw_vals, width=wc, color=BLUE, alpha=0.82, label="Raw Bootstrap p")
b4_cols = [GREEN if pv < 0.05 else RED for pv in p_b4_vals]
ax2.bar(xc + wc/2, p_b4_vals, width=wc, color=b4_cols, alpha=0.86, label="4-Horizon Bonf (p_bonf4)")
ax2.axhline(0.05, color=INK, linestyle="--", linewidth=1.3, label="p = 0.05 Threshold")
for i_c, (pr, pb) in enumerate(zip(p_raw_vals, p_b4_vals)):
    _bb = dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.90)
    ax2.text(xc[i_c] - wc/2, pr + (0.018 if 0.025 <= pr <= 0.05 else 0.010), f"{pr:.3f}", ha="center",
             fontsize=7.0, color=BLUE, fontweight="semibold", bbox=_bb if pr <= 0.05 else None)
    tag = "*" if pb < 0.05 else ""
    ax2.text(xc[i_c] + wc/2, pb + (0.024 if 0.025 <= pb <= 0.05 else 0.010), f"{pb:.3f}{tag}", ha="center",
             fontsize=7.0, color="#008A04" if pb < 0.05 else "#D93800", fontweight="semibold",
             bbox=_bb if pb <= 0.05 else None)
ax2.set_xticks(xc)
ax2.set_xticklabels([
    f"T-14d\\nS3 All\\n(n={m14_all['n_trades']})",
    f"T-14d\\nS3-Pure\\n(n={m14_pure['n_trades']})",
    f"T-7d\\nS3 All\\n(n={m7_all['n_trades']})",
    f"T-7d\\nS3-Pure\\n(n={m7_pure['n_trades']})",
], fontsize=7.4)
ax2.set_ylim(0, max(0.48, max(p_b4_vals) + 0.14))
ax2.set_title("(c) Significance Upgrade: Raw vs. Bonf-4 p")
ax2.set_ylabel("Two-Sided Bootstrap p-Value")
ax2.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.0, loc="upper left")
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
print("=== REGIME PURITY AUDIT: S3 ALL LISTED vs. S3-PURE (STRICT PIT, $10K START) ===")
print(pd.DataFrame([
    {
        "Variant": lbl,
        "Movies": r["n_trades"],
        "Win%": f"{r['win_rate']:.1f}%",
        "Avg ROI": f"{r['avg_roi_pct']:+.1f}%",
        "Tot Ret": f"{r['total_return_pct']:+.1f}%",
        "CAGR": f"{r['cagr_pct']:+.1f}%",
        "Ann SR": f"{r['ann_sharpe']:.2f}",
        "t-stat": f"{r['trade_tstat']:.2f}",
        "MaxDD": f"{r['max_dd_pct']:.2f}%",
        "Ann Calmar": f"{r['ann_calmar']:.2f}",
        "p_raw": f"{r['boot_p_raw']:.3f}",
        "p_bonf4": f"{r['boot_p_bonf4']:.3f}",
    }
    for lbl, r in purity_rows
]).to_string(index=False))
print(f"\\nFestival Split (S3 All T-14d): Pure Pre-Embargo (n={len(pure_sub)}) = +${pure_pnl_sum:,.0f} ({pure_pnl_share:.1f}% of total P&L) | Festival (n={len(fest_sub)}) = +${fest_pnl_sum:,.0f} ({100.0-pure_pnl_share:.1f}%)")
print(f"Calendar-Time Collateral (S3-Pure): T-14d Peak={col14_pure['peak_movies']} movies ({col14_pure['peak_pct_locked']:.1f}% locked) | T-7d Peak={col7_pure['peak_movies']} movies ({col7_pure['peak_pct_locked']:.1f}% locked)")

# === MATCHED-UNIVERSE CONTROLLED TOURNAMENT (IDENTICAL LIVE RULES: 35-92c, spread<=6c, 0.15x Kelly / 3% Cap) ===
def _run_matched_tournament(sh_pure_df: pd.DataFrame, horizon_lbl: str, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    sp_ok = sh_pure_df[(sh_pure_df["yes_ask"] - sh_pure_df["yes_bid"]) <= 0.0601].copy()
    # M1 Filtered NO: closest-to-50c strike in 35-92c (NO cost), spread <= 6c, 3% cap
    b = 10_000.0; pk = b; m1_rows = []
    for (cts, ev), grp in sp_ok.groupby(["close_ts", "event_id"], sort=True):
        cands = grp.copy()
        cands["no_cost"] = np.clip(1.0 - cands["yes_bid"], 0.01, 0.99)
        cands = cands[(cands["no_cost"] >= 0.35) & (cands["no_cost"] <= 0.92)].copy()
        if cands.empty:
            continue
        cands["dist50"] = (cands["mid_price"] - 0.50).abs()
        r = cands.sort_values("dist50").iloc[0]
        cost = float(r["no_cost"])
        eff = cost + kalshi_taker_fee(cost)
        payoff = float(1 - int(r["outcome_yes"]))
        roi = (payoff - eff) / eff
        pnl = b * 0.03 * roi
        b += pnl; pk = max(pk, b)
        m1_rows.append(dict(
            close_ts=int(cts), event_id=str(ev), title=str(r.get("title", ev)),
            strike=float(r["strike"]), side="NO", exec_cost=cost, eff_cost=eff,
            stake_frac=0.03, payoff=payoff, realized_roi=roi, pnl_usd=pnl,
            bankroll_after=b, drawdown=(pk - b) / max(pk, 1e-9), win=int(payoff > 0.5),
        ))
    m1_df = pd.DataFrame(m1_rows)
    bt_m2 = run_fractional_kelly_backtest(
        sp_ok, "p_m2", execution="taker", kelly_mult=0.15, max_movie_risk_pct=0.03,
        min_edge=0.03, min_price=0.35, max_price=0.92,
    )
    bt_m3 = run_fractional_kelly_backtest(
        sp_ok, "p_m3", execution="taker", kelly_mult=0.15, max_movie_risk_pct=0.03,
        min_edge=0.03, min_price=0.35, max_price=0.92,
    )
    mm1 = compute_compounded_metrics(m1_df)
    mm2 = compute_compounded_metrics(bt_m2.trades)
    mm3 = compute_compounded_metrics(bt_m3.trades)

    # Paired movie-clustered bootstrap of Delta_alpha_ML = Avg ROI(M3) - Avg ROI(M2)
    r2_map = dict(zip(bt_m2.trades["event_id"], bt_m2.trades["realized_roi"])) if not bt_m2.trades.empty else {}
    r3_map = dict(zip(bt_m3.trades["event_id"], bt_m3.trades["realized_roi"])) if not bt_m3.trades.empty else {}
    univ_evs = sorted(set(r2_map) | set(r3_map))
    delta_pt = float(mm3["avg_roi_pct"] - mm2["avg_roi_pct"])
    rng_t = np.random.default_rng(seed)
    boot_deltas = []
    if univ_evs:
        ev_arr = np.array(univ_evs)
        for _ in range(2000):
            draw = rng_t.choice(ev_arr, size=len(ev_arr), replace=True)
            v2 = [r2_map[e] for e in draw if e in r2_map]
            v3 = [r3_map[e] for e in draw if e in r3_map]
            if v2 and v3:
                boot_deltas.append((float(np.mean(v3)) - float(np.mean(v2))) * 100.0)
    ci_lo, ci_hi = (float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))) if boot_deltas else (0.0, 0.0)
    t_df = pd.DataFrame([
        {
            "Sleeve (35-92c, <=6c sp, 0.15x/3%)": lbl,
            "n": m["n_trades"],
            "Win%": f"{m['win_rate']:.1f}%",
            "Avg ROI": f"{m['avg_roi_pct']:+.2f}%",
            "Tot Ret": f"{m['total_return_pct']:+.2f}%",
            "CAGR": f"{m['cagr_pct']:+.1f}%",
            "Ann SR": f"{m['ann_sharpe']:.2f}",
            "t-stat": f"{m['trade_tstat']:.2f}",
            "MaxDD": f"{m['max_dd_pct']:.2f}%",
            "Ann Calmar": f"{m['ann_calmar']:.2f}",
        }
        for lbl, m in [
            ("M1 Filtered NO (3% Cap, No ML)", mm1),
            ("M2 Market-Only Cal (0.15x/3%)", mm2),
            ("M3 Full S3-Pure (0.15x/3%)*", mm3),
        ]
    ])
    return t_df, dict(delta_ml=delta_pt, ci_lo=ci_lo, ci_hi=ci_hi, n_common=len(set(r2_map) & set(r3_map)), n_union=len(univ_evs))

tourn14_df, dml14 = _run_matched_tournament(sh14_pure, "T-14d", seed=42)
tourn7_df, dml7 = _run_matched_tournament(sh7_pure, "T-7d", seed=43)
print("\\n=== MATCHED-UNIVERSE CONTROLLED TOURNAMENT (T-14d PURE, IDENTICAL 35-92c / <=6c SPREAD / 0.15x KELLY / 3% CAP) ===")
print(tourn14_df.to_string(index=False))
print(f"Paired Delta_alpha_ML = Avg ROI(M3) - Avg ROI(M2) = {dml14['delta_ml']:+.2f}% | Paired Movie-Bootstrap 95% CI = [{dml14['ci_lo']:+.2f}%, {dml14['ci_hi']:+.2f}%] (overlap={dml14['n_common']}/{dml14['n_union']} movies)")
print("\\n=== MATCHED-UNIVERSE CONTROLLED TOURNAMENT (T-7d PURE, IDENTICAL 35-92c / <=6c SPREAD / 0.15x KELLY / 3% CAP) ===")
print(tourn7_df.to_string(index=False))
print(f"Paired Delta_alpha_ML = Avg ROI(M3) - Avg ROI(M2) = {dml7['delta_ml']:+.2f}% | Paired Movie-Bootstrap 95% CI = [{dml7['ci_lo']:+.2f}%, {dml7['ci_hi']:+.2f}%] (overlap={dml7['n_common']}/{dml7['n_union']} movies)")""",
    ),
    (
        "md",
        """## 05 · 2D Parameter Sensitivity Heatmaps (Annualized Equity-Curve Sharpe & Annualized Calmar Ratio)

Testing whether **S3 (`35–92¢` Net Taker)** sits on a **broad, flat risk-adjusted plateau** across `min_edge = [1¢, 2¢, 3¢, 5¢, 7¢]` × `kelly_mult = [0.10x, 0.20x, 0.25x, 0.35x, 0.50x]`.
* Unlike unweighted per-trade ROI t-stat (which is row-invariant to Kelly sizing), we compute the **true Annualized Equity-Curve Sharpe** `AnnSR = (mean(r_t) / std(r_t) * sqrt(N)) / sqrt(span_years)` and **Annualized Calmar Ratio** `CAGR (%) / max(MaxDD %, 1.0)` so Kelly convexity & per-movie cap effects genuinely vary across rows.""",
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
        mat_csr[i, j] = m["ann_sharpe"]
        mat_dd[i, j] = m["max_dd_pct"]
        mat_cal[i, j] = m["ann_calmar"]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.9))
for ax, mat, title, fmt, cmap in [
    (axes[0], mat_csr, "S3 (35-92c) Annualized Equity-Curve Sharpe", "{:.2f}", "Greens"),
    (axes[1], mat_cal, "S3 (35-92c) Annualized Calmar Ratio (CAGR / MaxDD)", "{:.2f}", "YlGn"),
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
print("=== S3 (35-92c) ANNUALIZED SHARPE GRID ===")
print(pd.DataFrame(np.round(mat_csr, 2), index=idx_lbl, columns=col_lbl).to_string())
print("\\n=== S3 (35-92c) ANNUALIZED CALMAR RATIO GRID (CAGR % / MaxDD %) ===")
print(pd.DataFrame(np.round(mat_cal, 2), index=idx_lbl, columns=col_lbl).to_string())
print("\\n=== S3 (35-92c) TOTAL RETURN (%) GRID ===")
print(pd.DataFrame(np.round(mat_ret, 1), index=idx_lbl, columns=col_lbl).to_string())""",
    ),
    (
        "md",
        """## 05b · Correlated Multi-Strike Ladder & Exposure Stress Test (`1-Strike` vs. `2/3-Strike Split` vs. `Leveraged`)

Because all threshold contracts on the same movie (`>50%`, `>60%`, `>70%`) are **comonotonic (100% rank-correlated)**, choosing how many strikes to trade per movie is a first-class portfolio construction parameter alongside Kelly sizing and `min_edge`. Here we stress-test **5 ladder variants** on the exact same `39` `T-14d` strict-PIT OOS movies (`S3`, `35–92¢`, `>=3¢` edge):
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
    m_ts = []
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
        m_ts.append(int(cts))

    eq_arr = np.array(eq, dtype=float)
    r_arr = np.array(m_rets, dtype=float)
    span_years = max(float(max(m_ts) - min(m_ts)) / (86400.0 * 365.25), 0.25) if len(m_ts) >= 2 else 2.26
    tot_ret = float((eq_arr[-1] / initial_bankroll - 1.0) * 100.0)
    cagr_pct = float(((eq_arr[-1] / initial_bankroll) ** (1.0 / span_years) - 1.0) * 100.0) if eq_arr[-1] > 0 else -100.0
    std_r = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    trade_tstat = float(np.mean(r_arr) / std_r * math.sqrt(len(r_arr))) if std_r > 1e-12 else 0.0
    ann_sr = float(trade_tstat / math.sqrt(span_years))
    pk = np.maximum.accumulate(eq_arr)
    dd_curve = (pk - eq_arr) / np.maximum(pk, 1e-9) * 100.0
    max_dd = float(np.max(dd_curve))
    ann_calmar = float(cagr_pct / max(max_dd, 1.0))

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
        cagr_pct=cagr_pct, trade_tstat=trade_tstat, ann_sharpe=ann_sr, max_dd_pct=max_dd, ann_calmar=ann_calmar,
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
        mat_ms_sr[i_k, j_c] = r_gc["ann_sharpe"]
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
        ax_c.text(j_c, i_k, f"AnnSR {sr_v:.2f}\\nDD {dd_v:.1f}%", ha="center", va="center", color=tcol, fontsize=7.8, fontweight="semibold")
ax_c.set_xticks(np.arange(len(caps_grid))); ax_c.set_xticklabels([f"{int(c*100)}% Cap" for c in caps_grid])
ax_c.set_yticks(np.arange(len(ks_grid))); ax_c.set_yticklabels([f"Top-{k} Strike{'s' if k>1 else ''}" for k in ks_grid])
ax_c.set_xlabel("Total Per-Movie Risk Cap (Budget-Neutral Split)"); ax_c.set_title("(c) 2D Frontier: Strikes (K) × Per-Movie Cap (Ann. Sharpe & MaxDD)")

# (d) Risk-Adjusted Ann. Sharpe vs. 2-Stage MC Tail Risk P(DD>=20%)
ax_d = axes[1, 1]
short_lbls = ["1-Strike\\n(4% Cap)", "2-Strike\\nSplit*", "3-Strike\\nSplit", "2-Strike\\nLev (8%)", "3-Strike\\nLev (12%)"]
xd = np.arange(len(ms_results)); wd = 0.36
sr_vals = [r["ann_sharpe"] for _, _, _, _, r in ms_results]
dd20_vals = [r["mc_p_dd20"] for _, _, _, _, r in ms_results]
ax_d2 = ax_d.twinx()
b1 = ax_d.bar(xd - wd/2, sr_vals, width=wd, color=GREEN, alpha=0.86, label="Annualized Sharpe (Left)")
b2 = ax_d2.bar(xd + wd/2, dd20_vals, width=wd, color=RED, alpha=0.80, label="2-Stage MC P(DD>=20%) (Right)")
for i_v, (sv, dv) in enumerate(zip(sr_vals, dd20_vals)):
    ax_d.text(xd[i_v] - wd/2, sv + 0.06, f"{sv:.2f}", ha="center", fontsize=7.6, color="#008A04", fontweight="semibold")
    ax_d2.text(xd[i_v] + wd/2, dv + 1.2, f"{dv:.0f}%", ha="center", fontsize=7.6, color="#D93800", fontweight="semibold")
ax_d.set_xticks(xd); ax_d.set_xticklabels(short_lbls, fontsize=7.6)
ax_d.set_ylim(0, max(sr_vals) * 1.32)
ax_d2.set_ylim(0, max(dd20_vals) * 1.38)
ax_d.set_ylabel("Annualized Sharpe", color="#008A04")
ax_d2.set_ylabel("2-Stage MC P(MaxDD >= 20%) (%)", color="#D93800")
ax_d2.spines["top"].set_visible(False)
ax_d.set_title("(d) Ann. Sharpe Gain vs. 2-Stage MC 20%-Drawdown Risk (100 Fwd Movies)")
h1, l1 = ax_d.get_legend_handles_labels(); h2, l2 = ax_d2.get_legend_handles_labels()
ax_d.legend(h1 + h2, l1 + l2, frameon=True, facecolor="#FFFFFF", framealpha=0.94, edgecolor="none", fontsize=7.3, loc="upper left")
ax_d.grid(axis="y")

plt.tight_layout(); plt.show()

print(f"=== CORRELATED MULTI-STRIKE LADDER COMPARISON (T-14d OOS, {ms_results[0][4]['movies']} MOVIES, $10K START) ===")
print(pd.DataFrame([
    {
        "Variant": lbl,
        "Contracts": r["contracts"],
        "Multi-M": r["multi_m"],
        "Win%": f"{r['win_m']:.1f}%",
        "Tot Ret": f"{r['total_return_pct']:+.1f}%",
        "CAGR": f"{r['cagr_pct']:+.1f}%",
        "Ann SR": f"{r['ann_sharpe']:.2f}",
        "t-stat": f"{r['trade_tstat']:.2f}",
        "MaxDD": f"{r['max_dd_pct']:.2f}%",
        "Ann Calmar": f"{r['ann_calmar']:.2f}",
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
        """## 07 · 1,000-Trial Permutation Null & 2,000-Resample Bootstrap (with 4-Horizon Bonferroni Disclosure)

Formal non-parametric hypothesis tests on **S3 (`35–92¢` Net Taker)**:
* **Left:** Randomly flipping `YES/NO` across the exact same traded strikes 1,000 times quantifies the true microstructure friction null (what an uninformed taker loses to spread + fee).
* **Right:** 2,000-resample **movie-clustered block bootstrap** of Net Taker Avg ROI gives the exact 95% confidence interval.
* **Honest Multiple-Testing Disclosure:** Because we evaluated **4 entry horizons (`T-14d, T-10d, T-7d, T-5d`)**, we explicitly report **both unadjusted `p`** AND **4-Horizon Bonferroni adjusted `p_bonf4 = min(1.0, 4 * p)`**. Note that `p_bonf4` only adjusts for the 4 tested entry horizons — full discovery-process multiple-testing control (across price bounds, Kelly multipliers, and regime filters) requires the **frozen Phase 4 prospective holdout** targeting `n >= 100` resolved movies before scaling capital.""",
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
perm_p_bonf4 = float(min(1.0, 4.0 * perm_p_raw))

# 2,000-Resample Movie-Clustered Bootstrap of Observed Net Taker Avg ROI
roi_arr = tr14["realized_roi"].to_numpy() * 100.0
rng_b = np.random.default_rng(42)
boot_means = np.array([float(np.mean(rng_b.choice(roi_arr, size=len(roi_arr), replace=True))) for _ in range(2000)])
ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
boot_p_raw = float(min(1.0, 2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0))))
boot_p_bonf4 = float(min(1.0, 4.0 * boot_p_raw))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.7))

cnt0, _, _ = axes[0].hist(null_r, bins=24, color=MUTED, alpha=0.65, edgecolor="#FFFFFF")
axes[0].axvline(obs_roi, color=GREEN, lw=2.2, label=f"Observed {obs_roi:+.1f}% (raw p={perm_p_raw:.3f}, Bonf4={perm_p_bonf4:.3f})")
axes[0].axvline(null_r.mean(), color=RED, linestyle="--", lw=1.4, label=f"Random Taker Null ({null_r.mean():+.1f}%)")
axes[0].set_ylim(0, float(np.max(cnt0)) * 1.28)
axes[0].set_title(f"1,000-Trial Permutation Null (raw p={perm_p_raw:.3f} | Bonf-4 p={perm_p_bonf4:.3f})")
axes[0].set_xlabel("Mean Net Taker ROI (%)"); axes[0].set_ylabel("Trials")
axes[0].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.6, loc="upper left")
axes[0].grid(axis="y")

cnt1, _, _ = axes[1].hist(boot_means, bins=26, color=GREEN, alpha=0.68, edgecolor="#FFFFFF")
axes[1].axvline(0.0, color=RED, linestyle="--", lw=1.4, label="Zero-EV Threshold (0%)")
axes[1].axvline(ci_lo, color=INK, linestyle=":", lw=1.5, label=f"95% CI [{ci_lo:+.1f}%, {ci_hi:+.1f}%]")
axes[1].axvline(ci_hi, color=INK, linestyle=":", lw=1.5)
axes[1].set_ylim(0, float(np.max(cnt1)) * 1.28)
axes[1].set_title(f"2,000-Resample Bootstrap (raw p={boot_p_raw:.3f} | Bonf-4 p={boot_p_bonf4:.3f})")
axes[1].set_xlabel("Bootstrapped Mean Net Taker ROI (%)"); axes[1].set_ylabel("Resamples")
axes[1].legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.6, loc="upper left")
axes[1].grid(axis="y")

plt.tight_layout(); plt.show()

print(f"S3 (35-92c, n={len(tr14)} movies) Hypothesis Tests:")
print(f"  Random-Side Permutation Null : obs={obs_roi:+.2f}%, null_mean={null_r.mean():+.2f}%, raw_p={perm_p_raw:.4f}, 4-Horizon Bonferroni (p_bonf4)={perm_p_bonf4:.4f}")
print(f"  Movie-Clustered Bootstrap    : mean={obs_roi:+.2f}%, 95% CI=[{ci_lo:+.2f}%, {ci_hi:+.2f}%], raw_p={boot_p_raw:.4f}, 4-Horizon Bonferroni (p_bonf4)={boot_p_bonf4:.4f}")""",
    ),
    (
        "md",
        """## 08 · 2-Stage Hierarchical Monte Carlo (Eliminating False Precision) vs. 1-Stage Naive MC

A standard 1-stage bootstrap treats the `n = 39` historical sample mean as the **known true edge**, artificially inflating `P(Profit)` to `~100%`. To eliminate false precision, we upgrade to a **2-Stage Hierarchical Bayesian Bootstrap** across **2,000 forward 100-movie paths** (`$10,000` start, ~2 years of live RT markets):
1. **Stage 1 (Parameter Uncertainty):** For each path `p = 1..2000`, draw a bootstrap resample of size `n_emp = 39` from the observed OOS trades — capturing the uncertain true edge distribution implied by Fig 07's wide 95% CI.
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
        """## 09 · Historical Trade Ledger — Winning `S3` Sleeve (`T-14d` Net Taker, All 39 Strict-PIT OOS Trades)

Complete chronological audit trail of **every single trade** taken by our winning **`S3` (`M3 Full Regime A`, `35–92¢`, `min_edge >= 3¢`, `0.25x` Kelly / `4%` cap, max 1 contract per movie)** strict-PIT out-of-sample backtest (`$10,000` starting bankroll). Each row shows the exact movie, its **Regime Purity tag (`PURE` vs. `FEST → B`)**, strictly Point-in-Time `T-14d` Kalshi implied score vs. our zero-market `CatBoost + Ridge` base-rate, the selected `BUY NO` strike, exact PIT Taker entry cost (including Kalshi fee), exact `Model p` (`Model p - PIT Cost == Net Edge`), dollar stake, realized RT score, outcome, and running bankroll — making it immediately visible which historical blowups (*Cliff Booth -$599*, *I Play Rocky -$598*) were festival premieres eliminated by the Regime Purity Gate.""",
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
    _p_side = float(_tr["model_prob"]) if "model_prob" in _tr else float(_tr.get("p_side", np.nan))
    _edge = float(_tr["edge"])
    assert math.isfinite(_p_side), f"Non-finite model_prob for {_ev}"
    assert abs((_p_side - _cost) - _edge) < 1e-6, f"Edge reconciliation mismatch for {_ev}: {_p_side - _cost:.6f} vs {_edge:.6f}"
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
ax_eq.set_title(f"Winning S3 Sleeve (T-14d Net Taker) — Trade-by-Trade Walk-Forward Equity Curve (#1 to #{len(ledger_rows)})")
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
        r"""## 10 · Go-Forward Live Pilot Specification & Risk-Governance Gates

Based on the remediated, strictly Point-in-Time (`close_ts_j < entry_ts_i` & `view_date <= release_date - h`) out-of-sample evidence across Notebooks 1–3, the strategy is **approved for a disciplined small-capital / paper-plus-live pilot**, NOT immediate full-size scaling. While restricting Regime A strictly to Pure Pre-Embargo releases (**`S3-Pure`**) achieves `Ann. Sharpe = 1.80` (`p_raw = 0.019`, `p_bonf4 = 0.076`) at `T-14d` and clears 4-Horizon Bonferroni significance at `T-7d` (`n = 36`, `Ann. Sharpe = 1.73`, `p_bonf4 = 0.032`; `2-Strike Split` `Ann. Sharpe = 2.00`, `p_bonf4 = 0.012`), full discovery-process multiple-testing control requires the **frozen Phase 4 prospective holdout** before scaling capital.

### Two-Stage Regime A Purity Gate (Mandatory Pre-Trade Filter)
1. **Gate 1 — Live Truth (`Rotten Tomatoes`):** Require **`critic_review_count == 0`** on Rotten Tomatoes at signal generation. If `critic_review_count > 0` (as observed live on *Artificial* after its NYFF premiere), immediately route the movie to **`POST_EMBARGO` (Regime B)** and block Regime A entry.
2. **Gate 2 — Calendar Hygiene:** Require **`is_festival_premiere == 0`** AND **`earliest_public_screening_date >= T+5d`** so public festival/press reactions cannot leak into the `T-14d → T-7d` entry window.

### Three Frozen Prospective Phase 4 Pilot Portfolios (`0.15x` Kelly / `3.0%` Cap)
To cleanly separate behavioral beta, market-only calibration, and ML prior alpha ($\Delta\alpha_{\text{ML}}$) prospectively with zero hindsight bias, the Phase 4 live pilot tracks **three frozen, matched-universe portfolios** under identical liquidity (`35¢ – 92¢`, `spread <= 6¢`) and risk rules:
* **Portfolio A — `Filtered NO` (Behavioral Beta Benchmark):** Closest-to-50¢ `NO` contract in `35–92¢` (`spread <= 6¢`), `3.0%` per-movie cap, zero ML.
* **Portfolio B — `Market-Only Cal` (`M2`):** Expanding-window slope-anchored logit calibration ONLY (strictly `close_ts_j < entry_ts_i`, `is_festival_premiere == 0`), `35–92¢`, `spread <= 6¢`, `min_edge >= 3¢`, **`0.15x` Kelly / `3.0%` per-movie cap**.
* **Portfolio C — `Full S3-Pure 2-Strike Split` (`M3` Primary Live Sleeve):** Expanding-window Market Cal + PIT `CatBoost/Ridge` Base-Rate prior divergence + strict-PIT Wikimedia hype divergence (`view_date <= release_date - h`), `35–92¢`, `spread <= 6¢`, `min_edge >= 3¢`, **`0.15x` Fractional Kelly** with a hard **`3.0%` total per-movie bankroll cap** budget-neutrally split across up to 2 qualifying strikes.

### Exact Production Rules (`0.15x` Kelly / `3.0%` Cap Live Spec)
* **Entry Window:** **`T-14d → T-7d` pre-embargo** (strictly halt new entries at **`T-5d`** before early press leaks erase Optimism Tax alpha).
* **Contract Universe & Price Filter:** Trade Kalshi RT threshold ladders strictly within **`35¢ – 92¢`** (`min_price = 0.35`, `max_price = 0.92`, **`min_edge >= 3¢`** net of fees). Permanently **excise the `8–35¢` longshot lottery bucket**.
* **Execution Protocol:** **Net Taker** crossing the spread (`100%` fill certainty on highest-conviction mispricings; beats realistic 50%-fill / 1.5¢-adverse-selection Haircut Maker). Optional passive maker resting bids only when quoted spread `>= 4¢` and top-of-book imbalance is non-toxic.
* **Position Sizing & Collateral:** Conservative **`0.15x` Fractional Kelly** with a hard **`3.0%` per-movie bankroll cap** — keeping 2-Stage Hierarchical `P(MaxDD >= 20%)` at `4.5%` and peak calendar-time concurrent locked collateral strictly bounded (`<= 4` concurrent movies / `<= 12%` of bankroll at `3%` cap).

### Statistical Graduation Target & Hard Stop-Loss Gates
1. **Graduation Target:** Accumulate **`n >= 100` resolved prospective movies** (~18–24 months across Kalshi + Polymarket RT ladders) across Portfolios A, B, and C to confirm prospective `S3-Pure` edge stability and $\Delta\alpha_{\text{ML}}$ before upgrading from `0.15x` (`3%` cap) to `0.25x` Kelly (`4%` cap).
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
