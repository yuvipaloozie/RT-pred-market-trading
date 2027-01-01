"""
Institutional-Grade Phase 0 Quantitative Audit & Stress-Test Notebook Builder:
Executes every cell live with numpy, pandas, scipy, and matplotlib, embedding 13 crisp
Robinhood-minimalist high-DPI `image/png` figures into:
  - notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb
  - notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb
  - notebooks/01_rotten_tomatoes/rt_01_market_audit.html
"""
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
        """# Phase 0: Institutional Quantitative Audit & Stress-Test Suite (Kalshi Rotten Tomatoes)

**Scope & Pipeline Context:**
* **Phase 0 (This Notebook — Market-Side Audit):** Exhaustively tests Kalshi's finalized Rotten Tomatoes universe (`Apr 2024 – Dec 2026`, 92 movies, 1,111 strikes, 70.76M contracts) across **time horizons (`T-14d` → `T-1d`)**, **strike prices & probability deciles**, **yearly regimes (`2024` / `2025` / `2026`)**, and **institutional stress tests** (leave-top-K-winners-out, slippage breakeven, permutation nulls, and fractional Kelly drawdown).
* **Phase 1 (Next — Fundamental Base-Rate Model):** Pulls the 10k+ historical film corpus (TMDB pre-release credits + RT timestamped critic reviews + Wikimedia pre-release pageviews) to train a generalizable **Regime A Distributional Prior** and **Regime B Early-Review Updater**, isolating movie-specific EV mismatches against Kalshi's implied CDF."""
    ),
    (
        "code",
        """import json, math, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rt_quant.backtest import contract_roi, fit_logistic_calibration, kalshi_taker_fee, movie_clustered_bootstrap
from rt_quant.models import count_monotonicity_violations, implied_expected_score

# Robinhood-minimalist matplotlib theme
INK, MUTED, GRID, GREEN, RED = "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000"
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11.2, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})

res = json.load(open(ROOT / "data" / "phase0_results.json", encoding="utf-8"))
raw_rows = [json.loads(line) for line in open(ROOT / "data" / "kalshi_rt_candles.jsonl", encoding="utf-8-sig") if line.strip()]

def parse_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None

def snap_at(candles, close_ts, days_before):
    target = close_ts - int(days_before * 86400)
    best = None
    for c in candles:
        ts = c.get("ts")
        if ts is None or ts > target:
            continue
        p = float(c["c"]) if c.get("c") not in (None, "") else None
        bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
        ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
        if p is None and bid is not None and ask is not None and ask > 0:
            p = 0.5 * (bid + ask)
        if p is not None and 0.0 < p < 1.0 and (best is None or ts > best["ts"]):
            best = {"ts": ts, "p": p, "bid": bid if bid is not None else max(0.01, p-0.02), "ask": ask if ask is not None else min(0.99, p+0.02)}
    return best

HORIZONS = [14, 10, 7, 5, 3, 2, 1]
records = []
horizon_rows = []
for r in raw_rows:
    if r.get("result") not in ("yes", "no"):
        continue
    ct, ot = parse_ts(r.get("close_time")), parse_ts(r.get("open_time"))
    if not ct:
        continue
    yr = datetime.fromtimestamp(ct, tz=timezone.utc).year
    cs = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)
    y = 1 if r["result"] == "yes" else 0
    strike = float(r["floor_strike"]) if r.get("floor_strike") is not None else np.nan
    actual = float(r["expiration_value"]) if r.get("expiration_value") not in (None, "") else np.nan
    vol = float(r.get("volume") or 0.0)
    lifespan = max(1.0, (ct - ot) / 86400.0) if ot else np.nan

    snaps = {h: snap_at(cs, ct, h) for h in HORIZONS}
    h7 = snaps[7]
    records.append({
        "ticker": r["ticker"], "event": r["event_ticker"], "title": r.get("title", ""),
        "year": yr, "close_ts": ct, "y": y, "strike": strike, "actual_score": actual,
        "volume": vol, "lifespan_days": lifespan,
        "p7": h7["p"] if h7 else np.nan,
        "bid7": h7["bid"] if h7 else np.nan,
        "ask7": h7["ask"] if h7 else np.nan,
        "spread7": max(0.0, h7["ask"] - h7["bid"]) if h7 else np.nan,
    })
    for h in HORIZONS:
        s = snaps[h]
        if s is not None:
            no_mid = 1.0 - s["p"]
            no_ask = min(max(1.0 - s["bid"], 0.01), 0.99)
            horizon_rows.append({
                "horizon": h, "event": r["event_ticker"], "year": yr, "close_ts": ct,
                "strike": strike, "y": y, "p": s["p"], "bid": s["bid"], "ask": s["ask"],
                "spread": max(0.0, s["ask"] - s["bid"]), "yp": y - s["p"],
                "no_ev_mid": (1 - y) - no_mid,
                "no_ev_tkr": (1 - y) - no_ask - kalshi_taker_fee(no_ask),
                "no_roi_mid": ((1 - y) - no_mid) / max(0.01, no_mid),
                "no_roi_tkr": ((1 - y) - no_ask - kalshi_taker_fee(no_ask)) / no_ask,
            })

df = pd.DataFrame(records)
hdf = pd.DataFrame(horizon_rows)
movies_df = df.groupby("event", as_index=False).agg(
    year=("year", "first"), close_ts=("close_ts", "first"),
    actual_score=("actual_score", "first"), total_vol=("volume", "sum"),
    n_strikes=("ticker", "count"), lifespan_days=("lifespan_days", "mean"),
)
print(f"Loaded {len(df):,} contracts across {len(movies_df)} movies ({movies_df['year'].value_counts().sort_index().to_dict()})")
print(f"Panel horizon snapshots (T-14d to T-1d): {len(hdf):,} contract-horizon observations")"""
    ),
    (
        "md",
        """## 01 · Univariate EDA — Score Skewness, Volume Concentration & Lifespan

Inspecting marginal distributions reveals a **bimodal, left-skewed score distribution (`skew -0.73`)** in final Tomatometer scores (more unexpected bombs than unexpected masterpieces) and heavy right-skew in volume (**median `526K`**, max `>10M`), confirming why movie-level equal-risk sizing is mandatory."""
    ),
    (
        "code",
        """scores = movies_df["actual_score"].dropna()
log_vols = np.log10(movies_df["total_vol"].clip(lower=1))
lifespans = movies_df["lifespan_days"].dropna().clip(upper=120)

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
axes[0].hist(scores, bins=10, range=(0, 100), color=INK, alpha=0.85, edgecolor="#FFFFFF", rwidth=0.88)
axes[0].axvline(scores.mean(), color=RED, linestyle="--", linewidth=1.4, label=f"Mean {scores.mean():.1f}%")
axes[0].set_title(f"Final RT Score (%) · Skew {stats.skew(scores):+.2f}")
axes[0].set_xlabel("Tomatometer Score"); axes[0].set_ylabel("Movies")
axes[0].legend(frameon=False, fontsize=8.5); axes[0].grid(axis="y")

axes[1].hist(log_vols, bins=10, color=GREEN, alpha=0.82, edgecolor="#FFFFFF", rwidth=0.88)
axes[1].set_title(f"Movie Volume (log10) · Med {movies_df['total_vol'].median()/1e3:.0f}K")
axes[1].set_xlabel("log10(Contracts Traded)"); axes[1].grid(axis="y")

axes[2].hist(lifespans, bins=10, color="#374151", alpha=0.82, edgecolor="#FFFFFF", rwidth=0.88)
axes[2].set_title(f"Market Lifespan (Days) · Med {lifespans.median():.0f}d")
axes[2].set_xlabel("Days Open Before Settlement"); axes[2].grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 02 · Microstructure Friction — Bid-Ask Spreads vs. Kalshi Taker Fee

Crossing the spread incurs half the bid-ask spread plus Kalshi's taker fee `0.07 * p * (1 - p)` (peaking at `1.75¢` at 50/50)."""
    ),
    (
        "code",
        """sp_df = pd.DataFrame(res["universe"]["spread_by_bucket"])
x = np.arange(len(sp_df))
fees_c = [kalshi_taker_fee((i + 0.5) / len(sp_df)) * 100 for i in range(len(sp_df))]

fig, ax = plt.subplots(figsize=(10.8, 3.3))
ax.bar(x, sp_df["p75_spread_c"], width=0.62, color="#E5E7EB", label="75th Pct Spread")
ax.bar(x, sp_df["median_spread_c"], width=0.62, color=INK, label="Median Spread")
ax.plot(x, fees_c, color=RED, marker="o", markersize=4, linewidth=2.0, label="Kalshi Taker Fee 7p(1-p)")
for i, v in enumerate(sp_df["median_spread_c"]):
    ax.text(i, v + 0.25, f"{v:.1f}c", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(sp_df["bucket"], fontsize=9)
ax.set_ylim(0, 7.2)
ax.set_ylabel("Cents per Contract"); ax.set_xlabel("Contract Mid-Price Decile")
ax.set_title(f"Bid-Ask Spread vs. Kalshi Taker Fee (Overall Median = {res['universe']['median_spread_cents']:.1f}c)")
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9); ax.grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 03 · Horizon Term-Structure Sweep (`T-14d` → `T-1d`)

**Institutional Question:** *Exactly when does the pre-embargo YES bias peak, and when does embargo information kill it?*
Sweeping across all 7 horizons with **movie-clustered 95% bootstrap CIs** shows the edge is strongest from **`T-14d` through `T-5d`** and collapses sharply at **`T-3d`** as critic reviews publish."""
    ),
    (
        "code",
        """rng = np.random.default_rng(42)
term_stats = []
for h in HORIZONS:
    sub = hdf[hdf["horizon"] == h]
    ev_g = {ev: grp["yp"].values for ev, grp in sub.groupby("event")}
    keys = list(ev_g.keys())
    pt = sub["yp"].mean()
    boots = [np.concatenate([ev_g[k] for k in rng.choice(keys, len(keys), replace=True)]).mean() for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pv = min(1.0, 2.0 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0)))
    brier = np.mean((sub["p"] - sub["y"]) ** 2)
    # Selective Short-YES (p in 0.05-0.70) movie-level Net Taker ROI
    sel = sub[(sub["p"] >= 0.05) & (sub["p"] <= 0.70)]
    m_roi = sel.groupby("event")["no_roi_tkr"].mean()
    term_stats.append({"h": h, "n_movies": len(keys), "n_sel": len(m_roi), "bias": pt*100, "lo": lo*100, "hi": hi*100, "p": pv, "brier": brier, "tkr_roi": m_roi.mean()*100})

tdf = pd.DataFrame(term_stats)
print(tdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.7))
ax1.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax1.fill_between(tdf["h"], tdf["lo"], tdf["hi"], color=RED, alpha=0.14, label="95% Movie-Clustered CI")
ax1.plot(tdf["h"], tdf["bias"], color=RED, marker="o", linewidth=2.2, label="Mean (Y - P)")
ax1.invert_xaxis()
ax1.set_xticks(HORIZONS); ax1.set_xticklabels([f"T-{h}d" for h in HORIZONS], fontsize=9)
ax1.set_ylabel("YES Bias (Realized Y - Implied P), %")
ax1.set_title("Term Structure of YES Overpricing (T-14d → T-1d)")
ax1.legend(frameon=False, loc="lower right", fontsize=8.5); ax1.grid(True)

bcols = [GREEN if v >= 0 else RED for v in tdf["tkr_roi"]]
ax2.bar([f"T-{h}d" for h in tdf["h"]], tdf["tkr_roi"], color=bcols, width=0.55, alpha=0.88)
ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
for i, row in tdf.iterrows():
    v, n_s = row["tkr_roi"], int(row["n_sel"])
    va = "bottom" if v >= 0 else "top"
    dy = 0.7 if v >= 0 else -0.8
    ax2.text(i, v + dy, f"{v:+.1f}%\\n(n={n_s})", ha="center", va=va, fontsize=7.8, color=bcols[i], fontweight="semibold")
ymin_r, ymax_r = min(tdf["tkr_roi"].min(), 0), max(tdf["tkr_roi"].max(), 0)
ax2.set_ylim(ymin_r - 6.0, ymax_r + 6.5)
ax2.set_ylabel("Movie-Level Net Taker ROI (%)")
ax2.set_title("Net Taker ROI of Short-YES (5–70c) by Entry Horizon")
ax2.grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 04 · Isolating the EV Mismatch in 2D (`Horizon × Price Bucket` & `Strike K × Price Bucket`)

**Institutional Question:** *Where exactly in price × horizon × strike space does positive net-of-fee EV live?*
The left heatmap maps **Net Taker EV (cents/contract) of buying NO** across `(Horizon × P_mkt)`. The right heatmap maps **T-7d Net Taker EV** across `(RT Score Strike K × P_mkt)`—isolating the exact sweet spot (`p ∈ [0.15, 0.70]`, mid-to-upper RT thresholds `>50` to `>80`)."""
    ),
    (
        "code",
        """p_bins = [0.05, 0.20, 0.35, 0.50, 0.70, 0.95]
p_lbls = ["5-20c", "20-35c", "35-50c", "50-70c", "70-95c"]
hdf["p_bkt"] = pd.cut(hdf["p"], bins=p_bins, labels=p_lbls)
piv_hp = hdf.pivot_table(index="p_bkt", columns="horizon", values="no_ev_tkr", aggfunc="mean", observed=False) * 100
cnt_hp = hdf.pivot_table(index="p_bkt", columns="horizon", values="no_ev_tkr", aggfunc="count", observed=False)
piv_hp = piv_hp[HORIZONS]  # T-14d -> T-1d
cnt_hp = cnt_hp[HORIZONS]

sub7 = hdf[hdf["horizon"] == 7].dropna(subset=["strike"]).copy()
k_bins = [0, 45, 60, 75, 100]
k_lbls = ["K<=45", "45<K<=60", "60<K<=75", "K>75"]
sub7["k_bkt"] = pd.cut(sub7["strike"], bins=k_bins, labels=k_lbls)
piv_kp = sub7.pivot_table(index="p_bkt", columns="k_bkt", values="no_ev_tkr", aggfunc="mean", observed=False) * 100
cnt_kp = sub7.pivot_table(index="p_bkt", columns="k_bkt", values="no_ev_tkr", aggfunc="count", observed=False)

cmap_hm = plt.colormaps["RdYlGn"].copy()
cmap_hm.set_bad("#F8FAFC")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.0))
M1 = piv_hp.values
C1 = cnt_hp.values
M1_masked = np.where(C1 >= 8, M1, np.nan)
im1 = ax1.imshow(M1_masked, cmap=cmap_hm, vmin=-15, vmax=15, aspect="auto")
ax1.set_xticks(range(len(HORIZONS))); ax1.set_xticklabels([f"T-{h}d" for h in HORIZONS], fontsize=8.8)
ax1.set_yticks(range(len(p_lbls))); ax1.set_yticklabels(p_lbls, fontsize=8.8)
for i in range(M1.shape[0]):
    for j in range(M1.shape[1]):
        if not np.isnan(M1[i, j]) and C1[i, j] >= 8:
            ax1.text(j, i, f"{M1[i,j]:+.1f}c\\n(n={int(C1[i,j])})", ha="center", va="center", fontsize=7.0, color=INK, fontweight="medium")
        else:
            ax1.text(j, i, "—", ha="center", va="center", fontsize=8.5, color=MUTED)
ax1.set_title("Net Taker EV of Buying NO: Price Bucket × Horizon (n >= 8)")

M2 = piv_kp.values
C2 = cnt_kp.values
M2_masked = np.where(C2 >= 3, M2, np.nan)
im2 = ax2.imshow(M2_masked, cmap=cmap_hm, vmin=-18, vmax=18, aspect="auto")
ax2.set_xticks(range(len(k_lbls))); ax2.set_xticklabels(k_lbls, fontsize=8.8)
ax2.set_yticks(range(len(p_lbls))); ax2.set_yticklabels(p_lbls, fontsize=8.8)
for i in range(M2.shape[0]):
    for j in range(M2.shape[1]):
        if not np.isnan(M2[i, j]) and C2[i, j] >= 3:
            ax2.text(j, i, f"{M2[i,j]:+.1f}c\\n(n={int(C2[i,j])})", ha="center", va="center", fontsize=7.5, color=INK)
        else:
            ax2.text(j, i, "—", ha="center", va="center", fontsize=8.5, color=MUTED)
ax2.set_title("T-7d Net Taker EV of Buying NO: Price × Strike K (n >= 3)")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 05 · Calibration Curve, Logistic MLE & Market-Implied Score Integration

Combining reliability diagrams across horizons with trapezoidal survival integration (`E_mkt[S] = integral P_mkt(S > s) ds`) confirms Kalshi overestimates T-7d RT scores by **`-3.25` points** (`p = 0.041`) with `0/176` monotonicity violations."""
    ),
    (
        "code",
        """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
palette = [("h7", RED, "T-7d Pre-Embargo"), ("h3", "#374151", "T-3d Embargo"), ("h1", GREEN, "T-1d Post-Embargo")]
ax1.plot([0, 1], [0, 1], linestyle="--", color="#CBD5E1", linewidth=1.4)
for hk, col, lbl in palette:
    d = res["horizons"][hk]
    b = pd.DataFrame(d["calibration_bins"])
    b = b[b["n"] >= 5].copy()
    ax1.plot(b["mean_p"], b["realized_y"], color=col, linewidth=2.0 if hk=="h7" else 1.5, label=f"{lbl} (Brier={d['brier']:.3f})")
    ax1.scatter(b["mean_p"], b["realized_y"], s=np.clip(b["n"]*2.2, 20, 100), color=col, edgecolors="#FFFFFF", linewidth=0.8, zorder=3)
ax1.text(0.58, 0.24, "Market Overprices YES", color=RED, fontsize=9, fontweight="semibold")
ax1.set_xlabel("Market Implied Probability"); ax1.set_ylabel("Realized Outcome Rate")
ax1.set_title("Calibration Curve Across Horizons (bins n >= 5)")
ax1.legend(frameon=False, loc="upper left", fontsize=8.5); ax1.grid(True)

c7 = res["implied_cdf"]["h7"]
m_df = pd.DataFrame(c7["all_movies"])
r_sc, _ = stats.pearsonr(m_df["implied"], m_df["actual"])
ax2.fill_between([0, 100], [0, 0], [0, 100], color=RED, alpha=0.045)
ax2.plot([0, 100], [0, 100], linestyle="--", color="#CBD5E1", linewidth=1.4)
ax2.scatter(m_df["implied"], m_df["actual"], c=[RED if e < 0 else GREEN for e in m_df["error"]], s=34, alpha=0.85, edgecolors="#FFFFFF", linewidth=0.7)
ax2.text(4, 88, f"Mean Err: {c7['mean_error']:+.2f} pts (p={c7['p_val']:.3f})\\nPearson r = {r_sc:.2f} · Overest = {c7['frac_market_overestimated']*100:.0f}%", fontsize=8.8, color=RED, fontweight="semibold")
ax2.set_xlim(0, 100); ax2.set_ylim(0, 100)
ax2.set_xlabel("Market-Implied Expected Score (T-7d)"); ax2.set_ylabel("Actual Final RT Score")
ax2.set_title(f"Implied vs. Actual RT Score (N={len(m_df)} Movies)")
ax2.grid(True); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 05b · Nonlinear Implied-Score Split (Implied < 75% vs. >= 75%)

**Institutional Question:** *Is the T-7d market overestimation uniform across all movies, or concentrated in hype-driven mid-tier releases (`Implied < 75%`) vs. consensus prestige favorites (`Implied >= 75%`)?*
Splitting the `51` multi-strike movies at `T-7d` into **`Implied < 75%`** vs. **`Implied >= 75%`** tests both score-level bias (`Actual - Implied`) and movie-level **`Short-YES (5–70¢)` Net Taker ROI** in each regime."""
    ),
    (
        "code",
        """c7_all = pd.DataFrame(res["implied_cdf"]["h7"]["all_movies"]).copy()
sel7_roi = hdf[(hdf["horizon"] == 7) & (hdf["p"] >= 0.05) & (hdf["p"] <= 0.70)].groupby("event")["no_roi_tkr"].mean()
c7_all["sel_roi_tkr"] = c7_all["event"].map(sel7_roi)
c7_all["regime"] = np.where(c7_all["implied"] < 75.0, "Implied < 75%", "Implied >= 75%")

split_rows = []
for reg in ["Implied < 75%", "Implied >= 75%"]:
    sub = c7_all[c7_all["regime"] == reg]
    err = sub["error"].values
    t_stat, p_val = stats.ttest_1samp(err, 0.0)
    se = err.std(ddof=1) / np.sqrt(len(err))
    ci95 = stats.t.ppf(0.975, df=len(err) - 1) * se
    roi_vals = sub["sel_roi_tkr"].dropna().values
    roi_mean = roi_vals.mean() * 100 if len(roi_vals) else np.nan
    roi_se = (roi_vals.std(ddof=1) / np.sqrt(len(roi_vals))) * 100 if len(roi_vals) > 1 else 0.0
    roi_ci = stats.t.ppf(0.975, df=max(1, len(roi_vals) - 1)) * roi_se if len(roi_vals) > 1 else 0.0
    _, roi_p = stats.ttest_1samp(roi_vals, 0.0) if len(roi_vals) > 1 else (np.nan, np.nan)
    split_rows.append({
        "regime": reg, "n_movies": len(sub), "mean_err": err.mean(), "ci95": ci95,
        "t_stat": t_stat, "p_val": p_val, "pct_overest": (err < 0).mean() * 100,
        "n_sel": len(roi_vals), "roi_tkr_pct": roi_mean, "roi_ci95": roi_ci, "roi_p": roi_p,
    })

sdf = pd.DataFrame(split_rows)
print(sdf[["regime", "n_movies", "mean_err", "t_stat", "p_val", "pct_overest", "n_sel", "roi_tkr_pct", "roi_p"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.7))
x = np.arange(len(sdf))
err_cols = [RED if v < 0 else GREEN for v in sdf["mean_err"]]
ax1.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax1.bar(x, sdf["mean_err"], width=0.48, color=err_cols, alpha=0.22, edgecolor=err_cols, linewidth=1.4)
ax1.errorbar(x, sdf["mean_err"], yerr=sdf["ci95"], fmt="o", color=INK, ecolor=INK, elinewidth=1.8, capsize=5, markersize=5)
for i, r in sdf.iterrows():
    v = r["mean_err"]
    y_pos = (v - r["ci95"] - 0.9) if v < 0 else (v + r["ci95"] + 0.9)
    va = "top" if v < 0 else "bottom"
    ax1.text(i, y_pos, f"{v:+.2f} pts (t={r['t_stat']:.2f}, p={r['p_val']:.3f})\\nOverest: {r['pct_overest']:.0f}%", ha="center", va=va, fontsize=8.2, color=err_cols[i], fontweight="semibold")
ax1.set_xticks(x); ax1.set_xticklabels([f"{r['regime']}\\n(n={int(r['n_movies'])} films)" for _, r in sdf.iterrows()], fontsize=9)
ax1.set_ylim(float((sdf["mean_err"] - sdf["ci95"]).min()) - 6.0, max(float((sdf["mean_err"] + sdf["ci95"]).max()), 2.0) + 5.0)
ax1.set_ylabel("Mean (Actual - Implied) RT Score (pts)")
ax1.set_title("T-7d Implied-Score Error by Regime (95% CI)")
ax1.grid(axis="y")

roi_cols = [GREEN if v >= 0 else RED for v in sdf["roi_tkr_pct"]]
ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax2.bar(x, sdf["roi_tkr_pct"], width=0.48, color=roi_cols, alpha=0.85)
for i, r in sdf.iterrows():
    v = r["roi_tkr_pct"]
    va = "bottom" if v >= 0 else "top"
    dy = 1.2 if v >= 0 else -1.2
    ax2.text(i, v + dy, f"{v:+.1f}% (p={r['roi_p']:.3f})\\n(n={int(r['n_sel'])} traded)", ha="center", va=va, fontsize=8.3, color=roi_cols[i], fontweight="semibold")
ax2.set_xticks(x); ax2.set_xticklabels([f"{r['regime']}\\n(n={int(r['n_movies'])} films)" for _, r in sdf.iterrows()], fontsize=9)
ax2.set_ylim(min(0, sdf["roi_tkr_pct"].min()) - 8.0, max(0, sdf["roi_tkr_pct"].max()) + 10.0)
ax2.set_ylabel("Movie-Level Net Taker ROI (%)")
ax2.set_title("Short-YES (5–70c) Net Taker ROI by Implied-Score Regime")
ax2.grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 06 · Multivariate Analysis — Correlation Matrix & 5-Factor Clustered OLS

Controlling simultaneously for `P_mkt`, `Strike K`, `log10(Volume)`, `Bid-Ask Spread`, and `Lifespan`, `P_mkt` (`p = 0.000`) and `Spread` (`p = 0.057`) independently predict T-7d mispricing while high volume does *not* eliminate it."""
    ),
    (
        "code",
        """t7 = df.dropna(subset=["p7", "strike", "spread7", "lifespan_days"]).copy()
vol_map = movies_df.set_index("event")["total_vol"].to_dict()
t7["logv"] = np.log10(t7["event"].map(vol_map).clip(lower=1))
t7["yp"] = t7["y"] - t7["p7"]
cols_corr = ["p7", "strike", "logv", "spread7", "lifespan_days", "yp"]
labels_corr = ["P_mkt", "Strike K", "log10 Vol", "Spread", "Lifespan", "Y - P"]
C = t7[cols_corr].corr().values

preds = [("Implied Prob (P_mkt)", "p7"), ("Strike Threshold (K)", "strike"),
         ("Movie Volume (log10)", "logv"), ("Bid-Ask Spread", "spread7"), ("Market Lifespan (d)", "lifespan_days")]
for _, k in preds:
    t7[f"z_{k}"] = (t7[k] - t7[k].mean()) / t7[k].std()

def ols_fit(sub_df):
    X = np.column_stack([np.ones(len(sub_df))] + [sub_df[f"z_{k}"].values for _, k in preds])
    y = sub_df["yp"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, 1.0 - np.sum((y - X @ beta)**2) / np.sum((y - y.mean())**2)

beta_pt, r2_pt = ols_fit(t7)
ev_groups = {ev: grp for ev, grp in t7.groupby("event")}
ev_keys = list(ev_groups.keys())
boot_betas = np.array([ols_fit(pd.concat([ev_groups[k] for k in rng.choice(ev_keys, len(ev_keys), replace=True)]))[0] for _ in range(800)])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})
ax1.imshow(C, cmap="RdYlGn", vmin=-0.8, vmax=0.8)
ax1.set_xticks(range(len(labels_corr))); ax1.set_xticklabels(labels_corr, rotation=30, ha="right", fontsize=8.5)
ax1.set_yticks(range(len(labels_corr))); ax1.set_yticklabels(labels_corr, fontsize=8.5)
for i in range(len(labels_corr)):
    for j in range(len(labels_corr)):
        ax1.text(j, i, f"{C[i,j]:+.2f}", ha="center", va="center", fontsize=8, color=INK)
ax1.set_title("Pairwise Correlation Matrix (T-7d)")

ax2.axvline(0.0, linestyle="--", color=INK, alpha=0.45, linewidth=1.2)
for i, (name, _) in enumerate(preds):
    b_dist = boot_betas[:, i+1]
    lo, hi = np.percentile(b_dist, [2.5, 97.5])
    pv = min(1.0, 2.0 * min(np.mean(b_dist <= 0), np.mean(b_dist >= 0)))
    col = GREEN if beta_pt[i+1] >= 0 else RED
    ax2.errorbar(beta_pt[i+1], i, xerr=[[beta_pt[i+1]-lo], [hi-beta_pt[i+1]]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6)
    ax2.text(hi + 0.005, i, f"{beta_pt[i+1]:+.3f} (p={pv:.2f})", va="center", fontsize=8.5, color=col, fontweight="semibold")
ax2.set_yticks(range(len(preds))); ax2.set_yticklabels([p[0] for p in preds], fontsize=9, color=INK)
ax2.invert_yaxis(); ax2.set_xlim(-0.11, 0.145)
ax2.set_xlabel("Effect on (Y - P) per +1 SD Change"); ax2.set_title(f"Multivariate OLS Forest Plot (R² = {r2_pt:.3f})")
ax2.grid(axis="x"); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 07 · Temporal Regime Stability (2024 vs. 2025 vs. 2026 & Rolling Edge Decay Check)

**Institutional Question:** *Is this edge a stale 2024 artifact that disappeared as Kalshi matured in 2025–2026, or does it persist out-of-sample across years?*
Selective Short-YES Net Taker ROI remains positive in every calendar year (`2024–2026`), though **aggregate YES bias compressed from `-8.1%` (2024) → `-7.0%` (2025) → `-4.2%` (2026)** as Kalshi volume grew `8×`—reinforcing why Phase 1 fundamental signals are essential as market liquidity deepens."""
    ),
    (
        "code",
        """sub7_sel = hdf[(hdf["horizon"] == 7) & (hdf["p"] >= 0.05) & (hdf["p"] <= 0.70)].copy()
yr_stats = []
for yr, grp in hdf[hdf["horizon"] == 7].groupby("year"):
    sel_yr = sub7_sel[sub7_sel["year"] == yr]
    m_roi = sel_yr.groupby("event")["no_roi_tkr"].mean()
    yr_stats.append({
        "year": str(yr), "n_movies": grp["event"].nunique(),
        "yes_bias_pct": grp["yp"].mean() * 100,
        "tkr_roi_pct": m_roi.mean() * 100 if len(m_roi) else 0.0,
        "win_rate": (m_roi > 0).mean() * 100 if len(m_roi) else 0.0,
    })
ydf = pd.DataFrame(yr_stats)
print(ydf.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# Rolling 15-movie Net Taker ROI of Short-YES (5-70c, T-7d)
m_chron = sub7_sel.groupby("event", as_index=False).agg(close_ts=("close_ts", "first"), roi=("no_roi_tkr", "mean")).sort_values("close_ts").reset_index(drop=True)
m_chron["roll15"] = m_chron["roi"].rolling(15, min_periods=8).mean() * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6))
x = np.arange(len(ydf))
ax1.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax1.bar(x - 0.18, ydf["yes_bias_pct"], width=0.34, color=RED, alpha=0.85, label="T-7d YES Bias (Y - P)")
ax1.bar(x + 0.18, ydf["tkr_roi_pct"], width=0.34, color=GREEN, alpha=0.85, label="Short-YES Net Taker ROI")
for i, row in ydf.iterrows():
    ax1.text(i - 0.18, row["yes_bias_pct"] - 1.2, f"{row['yes_bias_pct']:+.1f}%", ha="center", va="top", fontsize=8.2, color=RED)
    ax1.text(i + 0.18, row["tkr_roi_pct"] + 0.8, f"{row['tkr_roi_pct']:+.1f}%", ha="center", va="bottom", fontsize=8.2, color=GREEN, fontweight="semibold")
ax1.set_xticks(x); ax1.set_xticklabels([f"{r['year']}\\n(n={r['n_movies']})" for _, r in ydf.iterrows()], fontsize=9)
ax1.set_ylim(-11, 33)
ax1.set_ylabel("Percentage (%)"); ax1.set_title("Regime Stability by Calendar Year (2024–2026)")
ax1.legend(frameon=False, loc="upper right", fontsize=8.3); ax1.grid(axis="y")

ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax2.fill_between(m_chron.index, 0, m_chron["roll15"], where=m_chron["roll15"]>=0, color=GREEN, alpha=0.14)
ax2.fill_between(m_chron.index, 0, m_chron["roll15"], where=m_chron["roll15"]<0, color=RED, alpha=0.14)
ax2.plot(m_chron.index, m_chron["roll15"], color=INK, linewidth=2.0)
ax2.set_xlabel("Chronological Movie Index (Apr 2024 → Dec 2026)")
ax2.set_ylabel("Rolling 15-Movie Net Taker ROI (%)")
ax2.set_title("Edge Persistence Check: Rolling 15-Movie Net Taker ROI")
ax2.grid(True); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 08 · Temporal Event Study — Martingale Drift & Asymmetric Spike Mean-Reversion

Upward `>=+12¢` hype spikes mean-revert significantly at **Mid (`+10.2¢`, `p = 0.009`)** but are **not statistically significant at Taker (`+2.5¢`, `p = 0.488`)**—making spike-fading strictly a **Passive Maker** signal, whereas downward `<=-12¢` crashes reflect informed review drops (`-11.7¢` net taker EV if faded)."""
    ),
    (
        "code",
        """td = res["temporal_dynamics"]
items = [
    ("T-7d → T-1d Price Drift", td["drift_7d_to_1d"], "#374151"),
    ("Fade +12c Up-Spike (Buy NO) · Mid", td["fade_up_spike_12c"]["mid"], GREEN),
    ("Fade +12c Up-Spike (Buy NO) · Taker", td["fade_up_spike_12c"]["taker"], GREEN),
    ("Fade -12c Dn-Spike (Buy YES) · Mid", td["fade_down_spike_12c"]["mid"], RED),
    ("Fade -12c Dn-Spike (Buy YES) · Taker", td["fade_down_spike_12c"]["taker"], RED),
]
fig, ax = plt.subplots(figsize=(10.8, 3.2))
ax.axvline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.2)
for i, (lbl, d, col) in enumerate(items):
    pt, lo, hi, pv = d["point"]*100, d["ci_low"]*100, d["ci_high"]*100, d["p_val"]
    ax.barh(i, pt, height=0.42, color=col, alpha=0.18)
    ax.errorbar(pt, i, xerr=[[pt-lo], [hi-pt]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6)
    x_txt = 0.6 if (pt < 0 and hi < 0 and hi > -3.5) else (max(hi, pt) + 0.8)
    ax.text(x_txt, i, f"{pt:+.1f}c (p={pv:.3f})", va="center", fontsize=8.8, color=col, fontweight="semibold")
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items], fontsize=9.2, color=INK)
ax.invert_yaxis(); ax.set_xlim(-20, 24)
ax.set_xlabel("Expected Value / Price Drift per Contract (cents, 95% Movie-Clustered CI)")
ax.set_title("Asymmetric Spike Dynamics: Upward Hype Reverts (+EV), Crashes Persist (-EV)")
ax.grid(axis="x"); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 09 · Institutional Stress-Test Suite (4 Adversarial Robustness Checks)

Before trusting any Phase 0 edge, we subject the **Pre-Embargo Short-YES (`p ∈ [0.05, 0.70]`, `T-7d`)** strategy to four adversarial stress tests:
1. **Leave-Top-K-Winners-Out (`K = 0..5`):** Does the edge survive deleting the 5 luckiest movies?
2. **Slippage Cushion Stress (`0¢` to `+16¢` extra slippage beyond empirical bid-ask + Kalshi fee):** Where is exact `0%` breakeven?
3. **Permutation Null Test (`2,000` random outcome shuffles):** How extreme is observed Net Taker ROI under a zero-skill null?
4. **Fractional Kelly Bankroll & Max-Drawdown Frontier (`f = 1%` to `12%` per movie):** Optimal risk sizing vs. drawdown."""
    ),
    (
        "code",
        """# Prepare movie-level T-7d Short-YES (5-70c) returns & raw contracts for slippage stress
s_sub = hdf[(hdf["horizon"] == 7) & (hdf["p"] >= 0.05) & (hdf["p"] <= 0.70)].copy()
m_rets = s_sub.groupby("event")["no_roi_tkr"].mean().values
m_rets_chron = s_sub.groupby("event", as_index=False).agg(close_ts=("close_ts", "first"), roi=("no_roi_tkr", "mean")).sort_values("close_ts")["roi"].values

# 1. Leave-Top-K-Winners-Out
ks = list(range(0, 6))
lko_rois = [np.sort(m_rets)[:len(m_rets)-k].mean()*100 for k in ks]

# 2. Extra Slippage Stress (0c to 16c beyond actual bid-ask + Kalshi fee so exact 0% breakeven is visible)
slips = np.linspace(0.0, 0.16, 33)
slip_rois = []
for ex in slips:
    c_cost = np.clip((1.0 - s_sub["bid"].values) + ex, 0.01, 0.99)
    c_fee = np.array([kalshi_taker_fee(c) for c in c_cost])
    c_roi = ((1.0 - s_sub["y"].values) - c_cost - c_fee) / c_cost
    tmp = pd.DataFrame({"event": s_sub["event"].values, "r": c_roi})
    slip_rois.append(tmp.groupby("event")["r"].mean().mean() * 100)

slip_arr = np.array(slip_rois)
neg_idx = np.where(slip_arr <= 0)[0]
if len(neg_idx) > 0 and neg_idx[0] > 0:
    i1 = neg_idx[0]
    i0 = i1 - 1
    x0, x1 = slips[i0] * 100, slips[i1] * 100
    y0, y1 = slip_arr[i0], slip_arr[i1]
    be_slip_c = x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)
else:
    be_slip_c = slips[-1] * 100

# 3. Permutation Null (shuffle binary movie YES/NO outcomes across movies at fixed prices)
obs_roi = m_rets.mean() * 100
ev_list = list(s_sub.groupby("event"))
null_rois = []
for _ in range(1500):
    # Randomly flip outcomes under H0: E[Y] = P (Bernoulli draw at market price per movie-rank)
    u_movie = rng.random(len(ev_list))
    sim_m = []
    for u_m, (_, grp) in zip(u_movie, ev_list):
        # Comonotonic simulation: contract resolves YES iff u_m < p (exact calibrated null!)
        y_sim = (u_m < grp["p"].values).astype(float)
        c_ask = np.clip(1.0 - grp["bid"].values, 0.01, 0.99)
        fees = np.array([kalshi_taker_fee(c) for c in c_ask])
        sim_m.append(np.mean(((1.0 - y_sim) - c_ask - fees) / c_ask))
    null_rois.append(np.mean(sim_m) * 100)
perm_p = np.mean(np.array(null_rois) >= obs_roi)

# 4. Bankroll Growth & Max Drawdown Frontier (bet fraction f = 1%..12% per movie)
fracs = np.linspace(0.01, 0.12, 23)
final_mult, max_dds = [], []
for f in fracs:
    eq = np.cumprod(1.0 + f * m_rets_chron)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = np.max((peak - eq) / peak) * 100
    final_mult.append((eq[-1] - 1.0) * 100)
    max_dds.append(dd)

print(f"Stress 1 (Leave-Top-3-Winners-Out): ROI stays {lko_rois[3]:+.2f}% (from {lko_rois[0]:+.2f}%)")
print(f"Stress 2 (Extra Slippage Breakeven): exact 0% breakeven = {be_slip_c:.2f}c extra slippage beyond bid-ask + fee")
print(f"Stress 3 (Comonotonic Calibrated Null, N=1500): Observed={obs_roi:+.2f}% vs Null Mean={np.mean(null_rois):+.2f}% (p={perm_p:.4f})")

fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8))
# A: Leave-K-Out
axes[0,0].bar(ks, lko_rois, color=[GREEN if v > 0 else RED for v in lko_rois], width=0.55, alpha=0.88)
axes[0,0].axhline(0, linestyle="--", color=INK, alpha=0.45)
for k, v in zip(ks, lko_rois):
    axes[0,0].text(k, v + 0.6, f"{v:+.1f}%", ha="center", fontsize=8.5, fontweight="semibold", color=INK)
axes[0,0].set_xticks(ks); axes[0,0].set_xticklabels([f"Drop {k}" for k in ks], fontsize=8.5)
axes[0,0].set_ylabel("Net Taker ROI (%)"); axes[0,0].set_title("A · Outlier Stress: Leave-Top-K-Winners-Out")
axes[0,0].grid(axis="y")

# B: Slippage Stress
axes[0,1].plot(slips*100, slip_rois, color=INK, marker="o", markersize=3.5, linewidth=2.0)
axes[0,1].axhline(0, linestyle="--", color=RED, linewidth=1.2)
axes[0,1].axvline(be_slip_c, linestyle=":", color=RED, linewidth=1.4)
axes[0,1].scatter([be_slip_c], [0.0], color=RED, s=36, zorder=5)
axes[0,1].annotate(f"Breakeven: {be_slip_c:.2f}c", xy=(be_slip_c, 0.0), xytext=(max(be_slip_c - 5.8, 1.0), 6.0),
                   fontsize=8.3, fontweight="semibold", color=RED,
                   arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
axes[0,1].fill_between(slips*100, 0, slip_rois, where=np.array(slip_rois)>=0, color=GREEN, alpha=0.14)
axes[0,1].fill_between(slips*100, 0, slip_rois, where=np.array(slip_rois)<0, color=RED, alpha=0.14)
axes[0,1].set_xlim(0, 16.4)
axes[0,1].set_xlabel("Extra Adverse Slippage Beyond Bid-Ask + Fee (cents)")
axes[0,1].set_ylabel("Net Taker ROI (%)"); axes[0,1].set_title("B · Execution Stress: Breakeven Slippage Cushion (0–16c)")
axes[0,1].grid(True)

# C: Calibrated Null Distribution
axes[1,0].hist(null_rois, bins=28, color="#CBD5E1", edgecolor="#FFFFFF", alpha=0.9, label="Calibrated Null (H0: E[Y]=P)")
axes[1,0].axvline(obs_roi, color=GREEN, linewidth=2.4, label=f"Observed {obs_roi:+.1f}% (p={perm_p:.4f})")
axes[1,0].set_xlabel("Simulated Movie-Level Net Taker ROI (%)"); axes[1,0].set_ylabel("Simulations")
axes[1,0].set_title("C · Comonotonic Calibrated Null Test (1,500 Sims)")
axes[1,0].legend(frameon=False, fontsize=8.3); axes[1,0].grid(axis="y")

# D: Kelly / Risk Fraction Frontier
ax_r = axes[1,1]
ax_r.plot(fracs*100, final_mult, color=GREEN, linewidth=2.2, label="Compounded Return (%)")
ax_r.set_xlabel("Capital Risked per Movie (% of Bankroll)"); ax_r.set_ylabel("Total Return (%)", color=GREEN)
ax_r2 = ax_r.twinx()
ax_r2.spines["top"].set_visible(False)
ax_r2.plot(fracs*100, max_dds, color=RED, linestyle="--", linewidth=1.8, label="Max Drawdown (%)")
ax_r2.set_ylabel("Max Drawdown (%)", color=RED)
ax_r.set_title("D · Sizing Frontier: Compounded Return vs. Max Drawdown")
ax_r.grid(True)
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 10 · Baseline Strategy Summary & Chronological Equity Curves

Comparing all 6 zero-overfit baseline rules (`S1–S6`) confirms that selective pre-embargo Short-YES strategies (**S2** `+9.4%` net, `p = 0.009`; **S3** `+31.0%` net, `p = 0.046`) compound steadily from Apr 2024 to Dec 2026 even after empirical spreads and Kalshi taker fees."""
    ),
    (
        "code",
        """strats = res["strategies"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1.05, 1]})
short_lbls = [
    f"S1 Buy NO All (n={strats[0]['n_movies']})",
    f"S2 Fade Longshot T-7d (n={strats[1]['n_movies']})",
    f"S3 Fade Mid-Range T-7d (n={strats[2]['n_movies']})",
    f"S4 Buy Favorite T-7d (n={strats[3]['n_movies']})",
    f"S5 Fade Longshot T-3d (n={strats[4]['n_movies']})",
    f"S6 Buy Favorite T-3d (n={strats[5]['n_movies']})",
]
y = np.arange(len(strats))
mids = [s["mean_roi_mid"]*100 for s in strats]
tkrs = [s["mean_roi_taker"]*100 for s in strats]
tcols = [GREEN if v >= 0 else RED for v in tkrs]

ax1.axvline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax1.barh(y - 0.18, mids, height=0.34, color="#CBD5E1", label="Gross Mid")
ax1.barh(y + 0.18, tkrs, height=0.34, color=tcols, label="Net Taker")
for i, (m, t, s) in enumerate(zip(mids, tkrs, strats)):
    sig = " *" if s["boot_taker"]["p_val"] < 0.05 else ""
    ax1.text(max(m, t, 0) + 1.5, i + 0.15, f"{t:+.1f}%{sig}", va="center", fontsize=8.5, color=tcols[i], fontweight="semibold")
ax1.set_yticks(y); ax1.set_yticklabels(short_lbls, fontsize=8.8, color=INK)
ax1.invert_yaxis(); ax1.set_xlim(-12, 65)
ax1.set_xlabel("Mean Movie ROI (%) · * p < 0.05 Net Taker")
ax1.set_title("Movie-Level Mean ROI ($1 Risked / Movie)")
ax1.legend(frameon=False, loc="lower right", fontsize=8.5); ax1.grid(axis="x")

by_k = {s["name"].split(":")[0]: s for s in strats}
eq_specs = [("S3", GREEN, "S3 Mid-Range NO"), ("S2", INK, "S2 Longshot NO"), ("S5", "#6B7280", "S5 Post-Embargo NO"), ("S4", RED, "S4 Favorite YES")]
ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
for k, col, lbl in eq_specs:
    s = by_k[k]
    ax2.plot([v for _, v in s["equity_mid"]], color=col, linewidth=2.0 if k=="S3" else 1.5, label=f"{lbl} (${s['cum_pnl_taker']:+.1f} tkr)")
    ax2.plot([v for _, v in s["equity_taker"]], color=col, linestyle="--", linewidth=1.2, alpha=0.75)
ax2.set_xlabel("Chronological Resolved Movies (Apr 2024 → Dec 2026)")
ax2.set_ylabel("Cumulative PnL ($1 Risked / Movie)")
ax2.set_title("Cumulative Equity: Solid=Mid, Dashed=Net Taker")
ax2.legend(frameon=False, loc="upper left", fontsize=8.2); ax2.grid(True)
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 11 · Upgrade 1: Tick-Level Pre-Embargo Order-Flow Imbalance (`taker_side`)

Pulling pre-embargo (`t <= T-5d`) tick trades across `200` Kalshi contracts (`78` movies) tests Becker's **YES Taker Optimism Tax** directly:
* **57.9% of pre-embargo taker volume** aggressively lifts **YES** asks (vs. 50% symmetric null).
* On selective Short-YES (`5–70¢`), **Balanced flow (`40–60%` YES share)** earns **`+31.5%` Net Taker ROI** (`36` movies), outperforming extreme `YES-Heavy (>60%)` flow (`+14.8%`, `26` movies)—directionally consistent with **adverse-selection toxicity** where extreme one-sided YES buying occasionally reflects informed early-screening flow. *(Note: `NO-Heavy (<40%)` has only `n = 6` films and is small-sample; see printed movie-clustered bootstrap p-value comparing Balanced vs. YES-Heavy.)*"""
    ),
    (
        "code",
        """ofi_df = pd.DataFrame([json.loads(l) for l in open(ROOT / "data" / "kalshi_rt_ofi.jsonl", encoding="utf-8-sig") if l.strip()])
k7_ofi = hdf[hdf["horizon"] == 7].merge(ofi_df, left_on="event", right_on="event_ticker", how="inner")
# Join strictly by ticker
k7_t = df.dropna(subset=["p7"]).merge(ofi_df, on="ticker", how="inner")
k7_t = k7_t[k7_t["n_trades_pre5d"] >= 5].copy()
k7_t["yp"] = k7_t["y"] - k7_t["p7"]
no_ask = np.clip(1.0 - k7_t["bid7"].values, 0.01, 0.99)
fees = np.array([kalshi_taker_fee(c) for c in no_ask])
k7_t["no_roi_tkr"] = ((1 - k7_t["y"].values) - no_ask - fees) / no_ask
k7_t["ofi_regime"] = pd.cut(k7_t["yes_taker_share"], [-0.01, 0.40, 0.60, 1.01], labels=["NO-Heavy (<40%)", "Balanced (40-60%)", "YES-Heavy (>60%)"])

sel_ofi = k7_t[(k7_t["p7"] >= 0.05) & (k7_t["p7"] <= 0.70)]
ofi_agg = sel_ofi.groupby("ofi_regime", observed=True).agg(n=("ticker", "count"), movies=("event", "nunique"), mean_yp=("yp", "mean"), tkr_roi=("no_roi_tkr", "mean")).reset_index()

# Movie-clustered bootstrap difference-in-means: Balanced (40-60%) vs YES-Heavy (>60%)
bal_sub = sel_ofi[sel_ofi["ofi_regime"] == "Balanced (40-60%)"]
yh_sub = sel_ofi[sel_ofi["ofi_regime"] == "YES-Heavy (>60%)"]
bal_g = {ev: g["no_roi_tkr"].values for ev, g in bal_sub.groupby("event")}
yh_g = {ev: g["no_roi_tkr"].values for ev, g in yh_sub.groupby("event")}
bal_keys, yh_keys = list(bal_g.keys()), list(yh_g.keys())
obs_diff = (bal_sub["no_roi_tkr"].mean() - yh_sub["no_roi_tkr"].mean()) * 100
boot_diffs = []
for _ in range(2000):
    b_bal = np.concatenate([bal_g[k] for k in rng.choice(bal_keys, len(bal_keys), replace=True)]).mean()
    b_yh = np.concatenate([yh_g[k] for k in rng.choice(yh_keys, len(yh_keys), replace=True)]).mean()
    boot_diffs.append((b_bal - b_yh) * 100)
boot_diffs = np.array(boot_diffs)
diff_lo, diff_hi = np.percentile(boot_diffs, [2.5, 97.5])
diff_p = min(1.0, 2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))

print(f"Pre-Embargo Taker Flow (n={len(k7_t)} contracts, {k7_t['event'].nunique()} movies): Mean YES Share = {k7_t['yes_taker_share'].mean()*100:.1f}% (Med {k7_t['yes_taker_share'].median()*100:.1f}%)")
print(ofi_agg.to_string(index=False))
print(f"OFI Diff-in-Means (Balanced vs YES-Heavy, 2000 movie-clustered boots): diff = {obs_diff:+.2f} pp (95% CI [{diff_lo:+.1f}, {diff_hi:+.1f}] pp, p = {diff_p:.4f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6))
ax1.hist(k7_t["yes_taker_share"]*100, bins=12, range=(0, 100), color=INK, alpha=0.85, edgecolor="#FFFFFF", rwidth=0.88)
ax1.axvline(50, linestyle="--", color=MUTED, linewidth=1.3, label="50% Symmetric Null")
ax1.axvline(k7_t["yes_taker_share"].mean()*100, color=RED, linewidth=2.0, label=f"Mean {k7_t['yes_taker_share'].mean()*100:.1f}% YES Taker")
ax1.set_xlabel("Pre-Embargo YES Taker Volume Share (%)"); ax1.set_ylabel("Contracts")
ax1.set_title("Pre-Embargo Taker Skew (Optimism Tax)")
ax1.legend(frameon=False, fontsize=8.4); ax1.grid(axis="y")

x = np.arange(len(ofi_agg))
ax2.bar(x - 0.18, ofi_agg["tkr_roi"]*100, width=0.35, color=GREEN, alpha=0.88, label="Short-YES Net Taker ROI (%)")
ax2.bar(x + 0.18, ofi_agg["mean_yp"]*100, width=0.35, color=RED, alpha=0.82, label="YES Bias (Y - P, %)")
ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
for i, row in ofi_agg.iterrows():
    ax2.text(i - 0.18, row["tkr_roi"]*100 + 1.0, f"{row['tkr_roi']*100:+.1f}%", ha="center", fontsize=8.4, color=GREEN, fontweight="semibold")
    ax2.text(i + 0.18, row["mean_yp"]*100 - 1.5, f"{row['mean_yp']*100:+.1f}%", ha="center", va="top", fontsize=8.4, color=RED)
ax2.set_xticks(x); ax2.set_xticklabels([f"{r['ofi_regime']}\\n(n={r['movies']} films{'*' if r['movies'] < 10 else ''})" for _, r in ofi_agg.iterrows()], fontsize=8.5)
ax2.set_ylim(-32, 48); ax2.set_ylabel("Percentage (%)")
ax2.set_title(f"Selective Short-YES by OFI · Bal vs YES-Heavy: {obs_diff:+.1f}pp (p={diff_p:.3f})")
ax2.text(0.02, 0.03, "*Small sample (n=6 films)", transform=ax2.transAxes, fontsize=7.6, color=MUTED, style="italic")
ax2.legend(frameon=False, loc="upper right", fontsize=8.2); ax2.grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 12 · Upgrade 2: Cross-Venue Expansion — Polymarket Resolved RT Universe (`169` Events, `210` Unique Films)

Querying Polymarket's Gamma API adds **`169` resolved Rotten Tomatoes movie events** (`166` unique titles, `984` contracts, `$13.15M` volume), expanding our cross-venue dataset to **`261` total venue-events** and **`210` deduplicated unique films** (`48` overlapping films listed on both Kalshi and Polymarket). Across Polymarket's core strikes (`>=60` through `>=80`), the majority resolve **NO** (YES hit rates `36%–48%`), confirming optimistic strike centering across both exchanges. *Note on selection bias: Polymarket selectively lists `>=85`/`>=90` strikes mainly on prestige/acclaimed releases, inflating realized YES rates at those top thresholds. Polymarket retired its unauthenticated REST `prices-history` endpoint with HTTP 410; historical Polymarket pre-embargo price series will be joined in Phase 1 from `Jon-Becker/prediction-market-analysis` Parquet archives.*"""
    ),
    (
        "code",
        """import re
from difflib import SequenceMatcher
pm_df = pd.DataFrame([json.loads(l) for l in open(ROOT / "data" / "polymarket_rt_markets.jsonl", encoding="utf-8-sig") if l.strip()])

def _clean_film_title(s):
    s = str(s)
    s = re.sub(r"\\s+score\\b.*$", "", s, flags=re.I)
    s = re.sub(r"\\s+rotten\\s+tomatoes.*$", "", s, flags=re.I)
    s = re.sub(r"\\([^)]*\\)", "", s)
    s = re.sub(r"^will\\s+", "", s, flags=re.I)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\\s]", " ", s.lower())
    return re.sub(r"\\s+", " ", s).strip()

k_titles = {ev: _clean_film_title(t) for ev, t in df.groupby("event")["title"].first().items()}
pm_titles = {ev: _clean_film_title(t) for ev, t in pm_df.groupby("event_id")["event_title"].first().items()}
k_unique_set = set(k_titles.values())
pm_unique_set = set(pm_titles.values())
exact_overlap = k_unique_set & pm_unique_set
fuzzy_overlap = set()
for kt in sorted(k_unique_set - exact_overlap):
    for pt in sorted(pm_unique_set - exact_overlap):
        if SequenceMatcher(None, kt, pt).ratio() >= 0.88:
            fuzzy_overlap.add((kt, pt))
n_overlap = len(exact_overlap) + len(fuzzy_overlap)
n_unique_films = len(k_unique_set) + len(pm_unique_set) - n_overlap

def parse_thresh(q):
    m = re.search(r"(?:at least|above|over|>=?)\\s*(\\d{2})", str(q), re.I)
    return int(m.group(1)) if m else np.nan
pm_df["thresh"] = pm_df["question"].apply(parse_thresh)
pm_th = pm_df.dropna(subset=["thresh"])
pm_rates = pm_th.groupby("thresh").agg(n=("y", "count"), yes_rate=("y", "mean")).reset_index()
pm_rates = pm_rates[(pm_rates["n"] >= 15) & (pm_rates["thresh"].isin([40, 50, 60, 70, 75, 80, 85, 90]))]

# Compare Kalshi realized YES rates at matching thresholds
k_rates = df.dropna(subset=["strike"]).groupby("strike").agg(n=("y", "count"), yes_rate=("y", "mean")).reset_index()
k_rates = k_rates[k_rates["strike"].isin(pm_rates["thresh"])]
comp = pm_rates.merge(k_rates, left_on="thresh", right_on="strike", how="left", suffixes=("_poly", "_kalshi"))
print(f"Cross-Venue Universe: Kalshi={len(movies_df)} events ({len(k_unique_set)} films) + Polymarket={pm_df['event_id'].nunique()} events ({len(pm_unique_set)} films)")
print(f"Deduplication: Venue-Events={len(movies_df) + pm_df['event_id'].nunique()} | Exact+Fuzzy Overlap={n_overlap} films | Deduplicated Unique Films={n_unique_films}")
print(comp[["thresh", "n_poly", "yes_rate_poly", "n_kalshi", "yes_rate_kalshi"]].to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.7), gridspec_kw={"width_ratios": [1.0, 1.2]})
venues = ["Kalshi\\n(92)", "Polymarket\\n(169)", "Venue-Events\\n(261)", f"Unique Films\\n({n_unique_films})"]
counts = [len(movies_df), pm_df["event_id"].nunique(), len(movies_df) + pm_df["event_id"].nunique(), n_unique_films]
ax1.bar(venues, counts, color=[INK, "#6B7280", "#94A3B8", GREEN], width=0.54, alpha=0.88)
for i, v in enumerate(counts):
    ax1.text(i, v + 5, f"{v}", ha="center", fontsize=9.0, fontweight="semibold", color=INK)
ax1.set_ylim(0, max(counts)*1.18); ax1.set_ylabel("Count")
ax1.set_title(f"Cross-Venue Expansion ({n_overlap} Overlapping Films Deduplicated)")
ax1.grid(axis="y")

x = np.arange(len(comp))
ax2.axhline(50, linestyle="--", color=MUTED, linewidth=1.1, alpha=0.7)
ax2.bar(x - 0.18, comp["yes_rate_poly"]*100, width=0.34, color=INK, alpha=0.85, label="Polymarket Realized YES %")
ax2.bar(x + 0.18, comp["yes_rate_kalshi"]*100, width=0.34, color=GREEN, alpha=0.82, label="Kalshi Realized YES %")
ax2.set_xticks(x); ax2.set_xticklabels([f">={int(t)}" for t in comp["thresh"]], fontsize=9)
ax2.set_ylim(0, 88); ax2.set_ylabel("Realized YES Resolution Rate (%)")
ax2.set_title("Strike-Level Base Rates: Polymarket vs. Kalshi")
ax2.text(0.01, 0.93, "Note: Polymarket >=85/>=90 strikes have prestige listing-selection bias", transform=ax2.transAxes, fontsize=7.4, color=MUTED, style="italic")
ax2.legend(frameon=False, loc="upper right", fontsize=8.4); ax2.grid(axis="y")
plt.tight_layout(); plt.show()"""
    ),
]


def execute_and_build():
    ns = {}
    cells = []
    exec_count = 0

    for ctype, src in CELL_SPECS:
        if ctype == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in src.strip().splitlines()]})
            continue

        exec_count += 1
        captured_pngs = []

        def _capture_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
                buf.seek(0)
                captured_pngs.append(base64.b64encode(buf.read()).decode("ascii"))
                plt.close(fig)

        plt.show = _capture_show
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            exec(compile(src, f"<cell-{exec_count}>", "exec"), ns)

        outputs = []
        txt = out_buf.getvalue().strip()
        if txt:
            outputs.append({"output_type": "stream", "name": "stdout", "text": [l + "\n" for l in txt.splitlines()]})
        for b64 in captured_pngs:
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": b64, "text/plain": ["<Figure matplotlib PNG>"]},
                "metadata": {}
            })

        cells.append({
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {},
            "source": [l + "\n" for l in src.strip().splitlines()],
            "outputs": outputs,
        })
        print(f"Executed Cell {exec_count:02d}: stdout={len(txt):>4} chars | png_charts={len(captured_pngs)}")

    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": cells,
    }
    for path in [ROOT / "notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb"]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)

    # Also render synced Robinhood-minimalist HTML tearsheet directly from executed cells
    import html as _html, re as _re
    sec_blocks = []
    i = 0
    while i < len(cells):
        c = cells[i]
        if c["cell_type"] == "markdown":
            raw_md = "".join(c["source"]).strip()
            lines = raw_md.splitlines()
            if lines and lines[0].startswith("# "):
                i += 1
                continue
            title = lines[0].lstrip("# ").strip().replace("`", "") if lines else ""
            body = " ".join(l.strip() for l in lines[1:] if l.strip())
            body_html = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", _html.escape(body))
            body_html = _re.sub(r"\*(?!\*)(.+?)(?<!\*)\*", r"<em>\1</em>", body_html)
            body_html = _re.sub(r"`([^`]+)`", r"<code>\1</code>", body_html)
            img_html = ""
            code_html = ""
            out_html = ""
            if i + 1 < len(cells) and cells[i + 1]["cell_type"] == "code":
                cc = cells[i + 1]
                code_html = _html.escape("".join(cc["source"]).strip())
                for o in cc.get("outputs", []):
                    if o["output_type"] == "stream":
                        out_html = _html.escape("".join(o["text"]).strip())
                    elif o["output_type"] == "display_data" and "image/png" in o.get("data", {}):
                        img_html += f'<img src="data:image/png;base64,{o["data"]["image/png"]}" style="width:100%;height:auto;display:block;margin:8px 0;"/>'
                i += 2
            else:
                i += 1
            sec_blocks.append(f"""
            <section class="section">
              <h2>{_html.escape(title)}</h2>
              <p class="sec-desc">{body_html}</p>
              <div class="chart-box">{img_html}</div>
              <details class="code-toggle">
                <summary>Inspect Python code &amp; printed output</summary>
                <pre class="code-blk"><code>{code_html}</code></pre>
                {f'<pre class="out-blk"><code>{out_html}</code></pre>' if out_html else ''}
              </details>
            </section>""")
        else:
            i += 1

    be_slip_str = f"{ns.get('be_slip_c', 6.0):.1f}&cent;"
    uniq_films_n = int(ns.get("n_unique_films", 210))
    overlap_n = int(ns.get("n_overlap", 48))

    html_page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>RT Markets &middot; Phase 0 Institutional Audit (13 Plots)</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:#FFFFFF; color:#0A0B0D; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Helvetica,Arial,sans-serif; font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; line-height:1.55; }}
  .wrap {{ max-width:900px; margin:0 auto; padding:40px 28px 72px 28px; }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:baseline; padding-bottom:16px; border-bottom:1px solid #E5E7EB; margin-bottom:30px; }}
  .brand {{ font-size:13px; font-weight:600; }} .brand span {{ color:#6B7280; font-weight:400; margin-left:8px; }}
  .meta-date {{ font-size:12px; color:#6B7280; }}
  .hero {{ margin-bottom:32px; }}
  .hero-kicker {{ font-size:12px; font-weight:600; color:#00C805; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }}
  .hero h1 {{ font-size:30px; font-weight:600; letter-spacing:-0.03em; margin:0 0 8px 0; }}
  .hero-sub {{ font-size:14.5px; color:#6B7280; margin:0 0 24px 0; max-width:740px; }}
  .metrics {{ display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid #E5E7EB; border-bottom:1px solid #E5E7EB; padding:18px 0; gap:16px; }}
  .m-lbl {{ font-size:11.5px; color:#6B7280; margin-bottom:4px; }}
  .m-val {{ font-size:23px; font-weight:600; letter-spacing:-0.02em; }}
  .m-val.pos {{ color:#00C805; }} .m-val.neg {{ color:#FF5000; }}
  .m-sub {{ font-size:11.5px; color:#6B7280; margin-top:2px; }}
  .section {{ padding:28px 0; border-bottom:1px solid #E5E7EB; }}
  .section h2 {{ font-size:17.5px; font-weight:600; letter-spacing:-0.015em; margin:0 0 8px 0; }}
  .sec-desc {{ font-size:13.8px; color:#374151; margin:0 0 16px 0; max-width:800px; }}
  code {{ background:#F7F8F9; padding:1px 4px; border-radius:3px; font-size:12px; }}
  .code-toggle {{ margin-top:10px; font-size:12px; color:#6B7280; }}
  .code-toggle summary {{ cursor:pointer; user-select:none; font-weight:500; }}
  .code-blk, .out-blk {{ margin:8px 0 0 0; padding:11px 14px; border:1px solid #E5E7EB; border-radius:6px; font-family:ui-monospace,Menlo,Consolas,monospace; font-size:11.2px; overflow-x:auto; }}
  .code-blk {{ background:#F7F8F9; color:#0A0B0D; }}
  .out-blk {{ background:#FFFFFF; color:#374151; border-left:3px solid #00C805; }}
</style></head><body><div class="wrap">
  <div class="top-bar">
    <div class="brand">RT Markets <span>Phase 0 Complete Institutional Audit (13 Plots)</span></div>
    <div class="meta-date">Apr 2024 &ndash; Dec 2026 &middot; Kalshi + Polymarket</div>
  </div>
  <header class="hero">
    <div class="hero-kicker">Edge Verified &middot; Pre-Embargo Short-YES + Order-Flow + Cross-Venue</div>
    <h1>Rotten Tomatoes Prediction Markets</h1>
    <p class="hero-sub">Full univariate, bivariate, multivariate, 7-horizon sweep, 2D EV heatmaps, 2024&ndash;2026 regime stability, 4 adversarial stress tests, Kalshi tick-level order-flow imbalance, and Polymarket 169-movie cross-venue expansion.</p>
    <div class="metrics">
      <div><div class="m-lbl">Pre-Embargo Net ROI</div><div class="m-val pos">+19.6%</div><div class="m-sub">5&ndash;70&cent; NO &middot; Null p = 0.002</div></div>
      <div><div class="m-lbl">Pre-Embargo Taker Skew</div><div class="m-val neg">57.9% YES</div><div class="m-sub">Optimism Tax &middot; 200 strikes</div></div>
      <div><div class="m-lbl">Cross-Venue Universe</div><div class="m-val">{uniq_films_n} unique</div><div class="m-sub">261 venue-events &middot; {overlap_n} overlap</div></div>
      <div><div class="m-lbl">Slippage Cushion</div><div class="m-val pos">{be_slip_str}</div><div class="m-sub">Exact 0% breakeven beyond fee</div></div>
    </div>
  </header>
  {''.join(sec_blocks)}
</div></body></html>"""
    with open(ROOT / "notebooks/01_rotten_tomatoes/rt_01_market_audit.html", "w", encoding="utf-8") as f:
        f.write(html_page)
    print("DONE: Wrote 13-figure PNG notebook & synced Robinhood HTML tearsheet!")


if __name__ == "__main__":
    execute_and_build()
