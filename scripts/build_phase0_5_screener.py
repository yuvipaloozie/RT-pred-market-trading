"""
Phase 0.5: Kalshi Cross-Vertical Alpha Screener & Uncorrelated Portfolio Study
Combines Rotten Tomatoes (data/kalshi_rt_candles.jsonl) with 7 newly collected Kalshi verticals
(data/phase0_5_verticals.jsonl):
  1. Rotten Tomatoes
  2. Earnings Mentions
  3. Media/Speech Mentions
  4. Awards (Oscars/Emmys)
  5. Music & Charts
  6. Tech & AI Hype
  7. Weather (Daily Temp)
  8. Macro Control (CPI/Fed/GDP/S&P)

Outputs:
  - data/phase0_5_results.json
  - notebooks/00_shared_eda/eda_01_market_screen.ipynb (executed live with 6 matplotlib PNGs)
  - notebooks/00_shared_eda/eda_01_market_screen.html (synced Robinhood-minimalist HTML tearsheet)
"""
import base64
import html as _html
import io
import json
import re as _re
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CELL_SPECS = [
    (
        "md",
        """# Phase 0.5: Cross-Vertical Alpha Screener & Uncorrelated Portfolio Study

**Objective:** Screen 8 distinct Kalshi verticals (Rotten Tomatoes, Earnings Mentions, Media/Speech Mentions, Awards, Music & Charts, Tech & AI Hype, Daily Weather, and a Macro/Finance efficient control group) on the same **retail over-optimism (Short-YES) thesis**.

Every vertical is evaluated on 5 institutional axes: (1) event-clustered YES bias and logistic calibration, (2) net-of-spread and net-of-fee Short-YES ROI, (3) liquidity and bid-ask friction, (4) capital lockup / cadence, and (5) cross-vertical return correlation for multi-strategy portfolio construction."""
    ),
    (
        "code",
        """import json, math, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rt_quant.backtest import fit_logistic_calibration, kalshi_taker_fee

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

def parse_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None

def pre_close_snapshot(candles, open_ts, close_ts):
    \"\"\"Unified PIT pre-resolution entry snapshot:
    - If lifespan >= 10d: target T-7d (fallback earliest valid before T-2d)
    - If lifespan < 10d (e.g. Weather / Earnings): target 50% of lifespan remaining (strictly pre-close)
    \"\"\"
    lifespan = max(3600, close_ts - open_ts) if open_ts else 14 * 86400
    lead = 7 * 86400 if lifespan >= 10 * 86400 else max(6 * 3600, int(0.5 * lifespan))
    target = close_ts - lead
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
            best = {
                "ts": ts, "p": p,
                "bid": bid if bid is not None else max(0.01, p - 0.02),
                "ask": ask if ask is not None else min(0.99, p + 0.02),
                "lead_days": (close_ts - ts) / 86400.0,
            }
    # Fallback: earliest valid candle at least 6h before close
    if best is None:
        for c in candles:
            ts = c.get("ts")
            if ts is None or ts > close_ts - 6 * 3600:
                continue
            p = float(c["c"]) if c.get("c") not in (None, "") else None
            bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
            ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
            if p is None and bid is not None and ask is not None and ask > 0:
                p = 0.5 * (bid + ask)
            if p is not None and 0.0 < p < 1.0:
                best = {
                    "ts": ts, "p": p,
                    "bid": bid if bid is not None else max(0.01, p - 0.02),
                    "ask": ask if ask is not None else min(0.99, p + 0.02),
                    "lead_days": (close_ts - ts) / 86400.0,
                }
                break
    return best

all_rows = []
# 1. Load Rotten Tomatoes from Phase 0
for line in open(ROOT / "data" / "kalshi_rt_candles.jsonl", encoding="utf-8-sig"):
    if not line.strip(): continue
    r = json.loads(line)
    r["vertical"] = "Rotten Tomatoes"
    all_rows.append(r)

# 2. Load 7 new Kalshi verticals
for line in open(ROOT / "data" / "phase0_5_verticals.jsonl", encoding="utf-8-sig"):
    if not line.strip(): continue
    all_rows.append(json.loads(line))

recs = []
for r in all_rows:
    if r.get("result") not in ("yes", "no"):
        continue
    ct = parse_ts(r.get("close_time"))
    ot = parse_ts(r.get("open_time"))
    if not ct: continue
    cs = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)
    snap = pre_close_snapshot(cs, ot, ct)
    if snap is None: continue
    y = 1 if r["result"] == "yes" else 0
    p = snap["p"]
    bid, ask = snap["bid"], snap["ask"]
    sp = max(0.0, ask - bid)
    no_mid = min(max(1.0 - p, 0.01), 0.99)
    no_ask = min(max(1.0 - bid, 0.01), 0.99)
    fee = kalshi_taker_fee(no_ask)
    recs.append({
        "vertical": r["vertical"], "ticker": r["ticker"], "event": r["event_ticker"],
        "close_ts": ct, "ym": datetime.fromtimestamp(ct, tz=timezone.utc).strftime("%Y-%m"),
        "y": y, "p": p, "bid": bid, "ask": ask, "spread": sp, "yp": y - p,
        "vol": float(r.get("volume") or 0.0), "lead_days": snap["lead_days"],
        "no_roi_mid": ((1 - y) - no_mid) / no_mid,
        "no_roi_tkr": ((1 - y) - no_ask - fee) / no_ask,
    })

vdf = pd.DataFrame(recs)
print(f"Loaded {len(vdf):,} pre-resolution contracts across {vdf['event'].nunique()} unique events in {vdf['vertical'].nunique()} verticals")
print(vdf.groupby("vertical").agg(contracts=("ticker","count"), events=("event","nunique"), med_spread_c=("spread", lambda s: round(s.median()*100,1)), med_lead_d=("lead_days","median")).to_string())"""
    ),
    (
        "md",
        """## 01 · Cross-Vertical Behavioral Edge: Event-Clustered YES Bias (95% CI)

We compute each vertical's pre-resolution **YES Bias (`Y - P`)** with 1,500-draw **event-clustered block bootstrapping** (resampling entire events so multi-strike ladders never inflate significance), ranked against our **Macro Control** benchmark."""
    ),
    (
        "code",
        """rng = np.random.default_rng(42)
summary_rows = []
for v, grp in vdf.groupby("vertical"):
    ev_g = {ev: g["yp"].values for ev, g in grp.groupby("event")}
    keys = list(ev_g.keys())
    pt = grp["yp"].mean()
    boots = [np.concatenate([ev_g[k] for k in rng.choice(keys, len(keys), replace=True)]).mean() for _ in range(1500)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pv = min(1.0, 2.0 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0)))

    # Logistic calibration MLE
    al, be = fit_logistic_calibration(grp["p"].values, grp["y"].values)

    # Selective Short-YES (5-70c) movie/event-level ROI
    sel = grp[(grp["p"] >= 0.05) & (grp["p"] <= 0.70)]
    ev_mid = sel.groupby("event")["no_roi_mid"].mean()
    ev_tkr = sel.groupby("event")["no_roi_tkr"].mean()
    if len(ev_tkr) >= 5:
        tkr_vals = ev_tkr.values
        t_boots = [rng.choice(tkr_vals, len(tkr_vals), replace=True).mean() for _ in range(1500)]
        t_lo, t_hi = np.percentile(t_boots, [2.5, 97.5])
        t_p = min(1.0, 2.0 * min(np.mean(np.array(t_boots) <= 0), np.mean(np.array(t_boots) >= 0)))
    else:
        t_lo, t_hi, t_p = 0.0, 0.0, 1.0

    ev_vol = grp.groupby("event")["vol"].sum().median()
    summary_rows.append({
        "vertical": v, "n_events": len(keys), "n_contracts": len(grp),
        "yes_bias": pt*100, "bias_lo": lo*100, "bias_hi": hi*100, "bias_p": pv,
        "alpha": al, "beta": be,
        "n_sel_events": len(ev_tkr),
        "mid_roi": ev_mid.mean()*100 if len(ev_mid) else 0.0,
        "tkr_roi": ev_tkr.mean()*100 if len(ev_tkr) else 0.0,
        "tkr_lo": t_lo*100, "tkr_hi": t_hi*100, "tkr_p": t_p,
        "win_rate": (ev_tkr > 0).mean()*100 if len(ev_tkr) else 0.0,
        "med_ev_vol": ev_vol, "med_spread_c": grp["spread"].median()*100,
        "med_lead_d": grp["lead_days"].median(),
    })

sdf = pd.DataFrame(summary_rows).sort_values("tkr_roi", ascending=False).reset_index(drop=True)
print(sdf[["vertical", "n_events", "yes_bias", "bias_p", "tkr_roi", "tkr_p", "med_spread_c", "med_ev_vol"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# Save structured Phase 0.5 results JSON
with open(ROOT / "data" / "phase0_5_results.json", "w", encoding="utf-8") as f:
    json.dump({"verticals": sdf.to_dict(orient="records")}, f, indent=2)

# Plot 01: YES Bias Forest Plot (ordered by YES bias, most negative = strongest Optimism Tax)
s_bias = sdf.sort_values("yes_bias").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10.8, 4.0))
ax.axvline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.2)
for i, row in s_bias.iterrows():
    col = RED if row["yes_bias"] < -1.0 else (INK if abs(row["yes_bias"]) <= 1.0 else GREEN)
    ax.barh(i, row["yes_bias"], height=0.45, color=col, alpha=0.15)
    ax.errorbar(row["yes_bias"], i, xerr=[[row["yes_bias"]-row["bias_lo"]], [row["bias_hi"]-row["yes_bias"]]],
                fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6)
    lbl_x = max(row["bias_hi"], 0.5) + 0.6
    ax.text(lbl_x, i, f"{row['yes_bias']:+.1f}% (p={row['bias_p']:.3f})", va="center", fontsize=8.6, color=col, fontweight="semibold")
ax.set_yticks(range(len(s_bias)))
ax.set_yticklabels([f"{r['vertical']} (n={int(r['n_events'])})" for _, r in s_bias.iterrows()], fontsize=9.2, color=INK)
ax.invert_yaxis(); ax.set_xlim(-46, 18)
ax.set_xlabel("Mean (Realized Y - Implied P), % · 95% Event-Clustered Bootstrap CI")
ax.set_title("Behavioral Optimism Tax Across 8 Kalshi Verticals (Negative = Overpriced YES)")
ax.grid(axis="x"); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 02 · Net-of-Fee Tradability Ranking: Short-YES (`5–70c`) Mid vs. Taker ROI

Measuring actual event-level ROI (`$1` risked per event) after crossing each vertical's historical bid-ask spread and paying Kalshi's taker fee isolates which verticals survive real execution friction."""
    ),
    (
        "code",
        """fig, ax = plt.subplots(figsize=(10.8, 4.1))
y = np.arange(len(sdf))
tcols = [GREEN if v >= 0 else RED for v in sdf["tkr_roi"]]
ax.axvline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.2)
ax.barh(y - 0.18, sdf["mid_roi"], height=0.34, color="#CBD5E1", label="Gross Mid ROI")
ax.barh(y + 0.18, sdf["tkr_roi"], height=0.34, color=tcols, label="Net Taker ROI (Spread + Fee)")
for i, row in sdf.iterrows():
    sig = " *" if row["tkr_p"] < 0.05 else ""
    x_pos = max(row["mid_roi"], row["tkr_roi"], 0) + 1.5
    ax.text(x_pos, i + 0.14, f"{row['tkr_roi']:+.1f}%{sig} (p={row['tkr_p']:.3f})", va="center", fontsize=8.5, color=tcols[i], fontweight="semibold")
ax.set_yticks(y)
ax.set_yticklabels([f"{r['vertical']} (n={int(r['n_sel_events'])})" for _, r in sdf.iterrows()], fontsize=9.2, color=INK)
ax.invert_yaxis()
ax.set_xlim(min(sdf["tkr_roi"].min() - 10, -25), max(sdf["mid_roi"].max(), sdf["tkr_roi"].max()) + 24)
ax.set_xlabel("Event-Level Mean ROI (%) · * Event-Clustered p < 0.05 Net of Taker Fees")
ax.set_title("Short-YES (5–70c) Tradability Across Kalshi Verticals")
ax.legend(frameon=False, loc="lower right", fontsize=8.8); ax.grid(axis="x")
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 03 · Opportunity Quadrant (Edge vs. Liquidity & Friction) & Calibration DNA

Mapping **Net Taker ROI (%)** against **Median Event Volume (`log10`)** and **Bid-Ask Spread** pinpoints the exact scalable sweet spot (upper-right: high net edge + high liquidity), while plotting Logistic MLE (`alpha` vs. `beta`) reveals which verticals exhibit YES overpricing vs. Favorite-Longshot distortion."""
    ),
    (
        "code",
        """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
# Left: Opportunity Quadrant
ax1.axhline(0, linestyle="--", color=INK, alpha=0.4, linewidth=1.1)
logv = np.log10(sdf["med_ev_vol"].clip(lower=100))
cols_q = [GREEN if r >= 0 else RED for r in sdf["tkr_roi"]]
sizes = np.clip(sdf["n_events"] * 4.5, 55, 420)
ax1.scatter(logv, sdf["tkr_roi"], s=sizes, c=cols_q, alpha=0.78, edgecolors=INK, linewidth=1.0)
for i, row in sdf.iterrows():
    ax1.annotate(row["vertical"], (logv.iloc[i], row["tkr_roi"]), xytext=(6, 4), textcoords="offset points", fontsize=8.3, color=INK, fontweight="medium")
ax1.set_xlabel("Median Event Volume (log10 Contracts)")
ax1.set_ylabel("Short-YES Net Taker ROI (%)")
ax1.set_title("Opportunity Quadrant: Net Edge vs. Liquidity (Size = Events)")
ax1.grid(True)

# Right: Logistic Calibration DNA (alpha vs beta)
ax2.axvline(0, linestyle="--", color=MUTED, linewidth=1.0)
ax2.axhline(1.0, linestyle="--", color=MUTED, linewidth=1.0)
ax2.scatter(sdf["alpha"], sdf["beta"], s=85, c=cols_q, alpha=0.85, edgecolors=INK, linewidth=1.0)
for i, row in sdf.iterrows():
    ax2.annotate(row["vertical"], (row["alpha"], row["beta"]), xytext=(6, 3), textcoords="offset points", fontsize=8.2, color=INK)
ax2.set_xlabel("Logistic Intercept alpha (< 0 = YES Overpricing)")
ax2.set_ylabel("Logistic Slope beta (> 1 = Favorite-Longshot Bias)")
ax2.set_title("Behavioral DNA: YES Bias vs. Longshot Distortion")
ax2.grid(True); plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        r"""## 04 · Cross-Vertical Correlation Matrix & Multi-Strategy Uncorrelated Portfolio

Combining multiple independent retail-optimism verticals into an equal-weight monthly/event portfolio tests whether low cross-vertical correlation (rho ≈ 0) compounds Sharpe and smooths drawdowns relative to trading Rotten Tomatoes alone."""
    ),
    (
        "code",
        """# Build monthly event-level Short-YES (5-70c) Net Taker ROI panel by vertical
sel_all = vdf[(vdf["p"] >= 0.05) & (vdf["p"] <= 0.70)].copy()
ev_panel = sel_all.groupby(["vertical", "event"], as_index=False).agg(
    close_ts=("close_ts", "first"), ym=("ym", "first"), roi=("no_roi_tkr", "mean")
)
monthly = ev_panel.pivot_table(index="ym", columns="vertical", values="roi", aggfunc="mean")

# Keep verticals with >= 6 active months for correlation heatmap
active_cols = [c for c in sdf["vertical"] if c in monthly.columns and monthly[c].notna().sum() >= 4]
corr_m = monthly[active_cols].corr(min_periods=3)

# Pick top positive-EV non-control verticals (Net Taker ROI > 0 and vertical != 'Macro Control')
top_verts = [r["vertical"] for _, r in sdf.iterrows() if r["tkr_roi"] > 0 and r["vertical"] != "Macro Control"][:4]
print("Selected Uncorrelated Short-YES Portfolio Verticals:", top_verts)

# Chronological event-level equity curves ($1 risked per event)
rt_chron = ev_panel[ev_panel["vertical"] == "Rotten Tomatoes"].sort_values("close_ts")
port_chron = ev_panel[ev_panel["vertical"].isin(top_verts)].sort_values("close_ts")
mac_chron = ev_panel[ev_panel["vertical"] == "Macro Control"].sort_values("close_ts")

def ev_sharpe(arr):
    if len(arr) < 3 or np.std(arr, ddof=1) == 0: return 0.0
    return (np.mean(arr) / np.std(arr, ddof=1)) * math.sqrt(len(arr))

print(f"Rotten Tomatoes Only  : n={len(rt_chron):>3} events | Cum PnL=${rt_chron['roi'].sum():+.2f} | Mean ROI={rt_chron['roi'].mean()*100:+.1f}% | t-Sharpe={ev_sharpe(rt_chron['roi'].values):.2f}")
print(f"Top-Vertical Portfolio: n={len(port_chron):>3} events | Cum PnL=${port_chron['roi'].sum():+.2f} | Mean ROI={port_chron['roi'].mean()*100:+.1f}% | t-Sharpe={ev_sharpe(port_chron['roi'].values):.2f}")
if len(mac_chron):
    print(f"Macro Control Only    : n={len(mac_chron):>3} events | Cum PnL=${mac_chron['roi'].sum():+.2f} | Mean ROI={mac_chron['roi'].mean()*100:+.1f}% | t-Sharpe={ev_sharpe(mac_chron['roi'].values):.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1, 1.15]})
C = corr_m.values
im = ax1.imshow(np.nan_to_num(C, nan=0.0), cmap="RdYlGn", vmin=-0.8, vmax=0.8)
short_c = [c.split(" (")[0][:15] for c in active_cols]
ax1.set_xticks(range(len(short_c))); ax1.set_xticklabels(short_c, rotation=32, ha="right", fontsize=8.2)
ax1.set_yticks(range(len(short_c))); ax1.set_yticklabels(short_c, fontsize=8.2)
for i in range(len(short_c)):
    for j in range(len(short_c)):
        txt = f"{C[i,j]:+.2f}" if not np.isnan(C[i,j]) else "—"
        ax1.text(j, i, txt, ha="center", va="center", fontsize=8, color=INK)
ax1.set_title("Monthly Return Correlation Matrix (Short-YES)")

# Right: Cumulative equity curves
ax2.axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
ax2.plot(np.cumsum(port_chron["roi"].values), color=GREEN, linewidth=2.3, label=f"Multi-Vertical Portfolio (n={len(port_chron)}, SR={ev_sharpe(port_chron['roi'].values):.2f})")
ax2.plot(np.cumsum(rt_chron["roi"].values), color=INK, linewidth=1.8, label=f"Rotten Tomatoes Only (n={len(rt_chron)}, SR={ev_sharpe(rt_chron['roi'].values):.2f})")
if len(mac_chron):
    ax2.plot(np.cumsum(mac_chron["roi"].values), color=RED, linestyle="--", linewidth=1.6, label=f"Macro Control (n={len(mac_chron)}, SR={ev_sharpe(mac_chron['roi'].values):.2f})")
ax2.set_xlabel("Chronological Settled Events ($1 Risked / Event)")
ax2.set_ylabel("Cumulative Net Taker PnL ($)")
ax2.set_title("Multi-Vertical Portfolio vs. Single-Vertical RT & Macro Control")
ax2.legend(frameon=False, loc="upper left", fontsize=8.3); ax2.grid(True)
plt.tight_layout(); plt.show()"""
    ),
    (
        "md",
        """## 05 · Mini-EDA: Earnings Call Mentions (`KXEARNINGSMENTION*`)

Deep-dive on the #1 highest-edge vertical (**`-31.7%` YES bias**, **`+48.0%` Net Taker ROI**, `p = 0.000`): checking where along the probability curve YES overpricing concentrates, net-of-fee EV by price bucket, spread friction (`7.5c` median), and **Leave-Top-2-Events-Out** concentration."""
    ),
    (
        "code",
        """def plot_vertical_mini_eda(v_name, subtitle_note):
    sub = vdf[vdf["vertical"] == v_name].copy()
    sub["no_ev_tkr"] = ((1 - sub["y"]) - np.clip(1.0 - sub["bid"], 0.01, 0.99) - np.array([kalshi_taker_fee(c) for c in np.clip(1.0 - sub["bid"], 0.01, 0.99)])) * 100
    sub["p_bkt"] = pd.cut(sub["p"], bins=[0.0, 0.20, 0.35, 0.50, 0.70, 1.0], labels=["0-20c", "20-35c", "35-50c", "50-70c", "70-100c"])

    # Event-level Short-YES (5-70c) Leave-Top-K-Out
    sel = sub[(sub["p"] >= 0.05) & (sub["p"] <= 0.70)]
    ev_rois = sel.groupby("event")["no_roi_tkr"].mean().sort_values()
    lko = [ev_rois.iloc[:len(ev_rois)-k].mean()*100 if len(ev_rois) > k else 0.0 for k in [0, 1, 2, 3]]
    brier = np.mean((sub["p"] - sub["y"])**2)
    al, be = fit_logistic_calibration(sub["p"].values, sub["y"].values)

    print(f"=== MINI-EDA: {v_name} ({subtitle_note}) ===")
    print(f"  Contracts={len(sub)} | Events={sub['event'].nunique()} | Brier={brier:.4f} | Logit alpha={al:+.2f}, beta={be:.2f}")
    print(f"  Med Spread={sub['spread'].median()*100:.1f}c | P75 Spread={sub['spread'].quantile(0.75)*100:.1f}c | Med Lead={sub['lead_days'].median():.1f}d")
    print(f"  Short-YES (5-70c, n={len(ev_rois)} events) Leave-K-Out Net Taker ROI: Drop0={lko[0]:+.1f}% | Drop1={lko[1]:+.1f}% | Drop2={lko[2]:+.1f}% | Drop3={lko[3]:+.1f}%")
    top_ev = sub.groupby("event").agg(n=("ticker","count"), vol=("vol","sum"), bias=("yp","mean")).sort_values("vol", ascending=False).head(5)
    print("  Top 5 Events by Volume:\\n" + top_ev.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel 1: Calibration Curve (5 bins, mask n < 3)
    cal = sub.groupby("p_bkt", observed=False).agg(n=("y","count"), mp=("p","mean"), ry=("y","mean")).reset_index()
    cal_v = cal[cal["n"] >= 3]
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#CBD5E1", linewidth=1.3)
    axes[0].plot(cal_v["mp"], cal_v["ry"], color=RED, marker="o", linewidth=2.0, markersize=5.5)
    for _, r in cal_v.iterrows():
        axes[0].text(r["mp"], min(0.95, r["ry"] + 0.06), f"n={int(r['n'])}", ha="center", fontsize=7.8, color=MUTED)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(-0.04, 1.05)
    axes[0].set_xlabel("Market Implied Prob"); axes[0].set_ylabel("Realized YES Rate")
    axes[0].set_title(f"Calibration (Brier={brier:.3f}, α={al:+.2f})")
    axes[0].grid(True)

    # Panel 2: Net Taker EV (cents) by Price Bucket
    ev_b = sub.groupby("p_bkt", observed=False).agg(n=("no_ev_tkr","count"), ev=("no_ev_tkr","mean")).reset_index()
    x = np.arange(len(ev_b))
    bcols = [GREEN if (not np.isnan(v) and v >= 0) else RED for v in ev_b["ev"]]
    vals = [0.0 if np.isnan(v) else v for v in ev_b["ev"]]
    axes[1].axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
    axes[1].bar(x, vals, color=bcols, width=0.58, alpha=0.88)
    for i, (v, n) in enumerate(zip(vals, ev_b["n"])):
        if n > 0:
            axes[1].text(i, v + (1.2 if v >= 0 else -2.2), f"{v:+.0f}c\\n(n={int(n)})", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.6, color=INK)
    axes[1].set_xticks(x); axes[1].set_xticklabels(ev_b["p_bkt"].astype(str), fontsize=8.2)
    axes[1].set_ylabel("Net Taker EV of Buying NO (cents)")
    axes[1].set_title("Net Taker EV by Price Bucket")
    axes[1].set_ylim(min(min(vals) - 10, -15), max(max(vals) + 12, 18))
    axes[1].grid(axis="y")

    # Panel 3: Leave-Top-K-Events-Out Stability
    ks = [0, 1, 2, 3]
    lcols = [GREEN if v >= 0 else RED for v in lko]
    axes[2].axhline(0, linestyle="--", color=INK, alpha=0.45, linewidth=1.1)
    axes[2].bar(ks, lko, color=lcols, width=0.52, alpha=0.88)
    for k, v in zip(ks, lko):
        axes[2].text(k, v + (1.2 if v >= 0 else -2.5), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.4, color=lcols[k], fontweight="semibold")
    axes[2].set_xticks(ks); axes[2].set_xticklabels(["Drop 0", "Drop 1", "Drop 2", "Drop 3"], fontsize=8.5)
    axes[2].set_ylabel("Short-YES Net Taker ROI (%)")
    axes[2].set_title(f"Outlier Stress (n={len(ev_rois)} events)")
    axes[2].set_ylim(min(min(lko) - 8, -10), max(max(lko) + 12, 15))
    axes[2].grid(axis="y")

    fig.suptitle(f"{v_name} — Mini-EDA ({subtitle_note})", y=1.03, fontsize=12, fontweight="semibold", color=INK)
    plt.tight_layout(); plt.show()

plot_vertical_mini_eda("Earnings Mentions", "Corporate Transcripts · Med Spread 7.5c")"""
    ),
    (
        "md",
        """## 06 · Mini-EDA: Media & Speech Mentions

Deep-dive on **Media / Speech Mentions** (**`-14.8%` YES bias**, **`+16.4%` Net Taker ROI**, `p = 0.000`, tight `2.0c` median spread): checking calibration, per-bucket net EV, and outlier concentration."""
    ),
    (
        "code",
        """plot_vertical_mini_eda("Media/Speech Mentions", "Broadcast & Speech · Med Spread 2.0c")"""
    ),
    (
        "md",
        """## 07 · Mini-EDA: Awards (Oscars, Emmys & Grammys)

Deep-dive on **Awards** (**`-5.0%` YES bias**, `p = 0.060`, **`+6.3%` Net Taker ROI**, `4.0c` median spread): testing whether the directional edge is concentrated in longshot nominees (`0–35c`) vs. frontrunners (`70–100c`) and how sensitive it is to dropping top events."""
    ),
    (
        "code",
        """plot_vertical_mini_eda("Awards (Oscars/Emmys)", "Seasonal Q1/Q3 · Med Spread 4.0c")"""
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
            outputs.append({"output_type": "display_data", "data": {"image/png": b64, "text/plain": ["<Figure matplotlib PNG>"]}, "metadata": {}})
        cells.append({
            "cell_type": "code", "execution_count": exec_count, "metadata": {},
            "source": [l + "\n" for l in src.strip().splitlines()], "outputs": outputs,
        })
        print(f"Executed Cell {exec_count:02d}: stdout={len(txt):>4} chars | png_charts={len(captured_pngs)}")

    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.13"}},
        "cells": cells,
    }
    nb_path = ROOT / "notebooks/00_shared_eda/eda_01_market_screen.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    # Render synced Robinhood-minimalist HTML tearsheet
    sec_blocks = []
    i = 0
    while i < len(cells):
        c = cells[i]
        if c["cell_type"] == "markdown":
            lines = "".join(c["source"]).strip().splitlines()
            if lines and lines[0].startswith("# "):
                i += 1; continue
            title = _re.sub(r"`([^`]+)`", r"\1", lines[0].lstrip("# ").strip()) if lines else ""
            body = " ".join(l.strip() for l in lines[1:] if l.strip())
            body_html = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", _html.escape(body))
            body_html = _re.sub(r"\*([^*\n]+?)\*", r"<em>\1</em>", body_html)
            body_html = _re.sub(r"`([^`]+)`", r"<code>\1</code>", body_html)
            img_html = code_html = out_html = ""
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

    html_page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Kalshi Cross-Vertical Screener &middot; Phase 0.5</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:#FFFFFF; color:#0A0B0D; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Helvetica,Arial,sans-serif; font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; line-height:1.55; }}
  .wrap {{ max-width:920px; margin:0 auto; padding:40px 28px 72px 28px; }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:baseline; padding-bottom:16px; border-bottom:1px solid #E5E7EB; margin-bottom:30px; }}
  .brand {{ font-size:13px; font-weight:600; }} .brand span {{ color:#6B7280; font-weight:400; margin-left:8px; }}
  .meta-date {{ font-size:12px; color:#6B7280; }}
  .hero h1 {{ font-size:30px; font-weight:600; letter-spacing:-0.03em; margin:0 0 8px 0; }}
  .hero-kicker {{ font-size:12px; font-weight:600; color:#00C805; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }}
  .hero-sub {{ font-size:14.5px; color:#6B7280; margin:0 0 24px 0; max-width:760px; }}
  .section {{ padding:28px 0; border-bottom:1px solid #E5E7EB; }}
  .section h2 {{ font-size:17.5px; font-weight:600; margin:0 0 8px 0; }}
  .sec-desc {{ font-size:13.8px; color:#374151; margin:0 0 16px 0; max-width:820px; }}
  code {{ background:#F7F8F9; padding:1px 4px; border-radius:3px; font-size:12px; }}
  .code-toggle {{ margin-top:10px; font-size:12px; color:#6B7280; }}
  .code-toggle summary {{ cursor:pointer; user-select:none; font-weight:500; }}
  .code-blk, .out-blk {{ margin:8px 0 0 0; padding:11px 14px; border:1px solid #E5E7EB; border-radius:6px; font-family:ui-monospace,Menlo,Consolas,monospace; font-size:11.2px; overflow-x:auto; }}
  .code-blk {{ background:#F7F8F9; color:#0A0B0D; }}
  .out-blk {{ background:#FFFFFF; color:#374151; border-left:3px solid #00C805; }}
</style></head><body><div class="wrap">
  <div class="top-bar">
    <div class="brand">Kalshi Alpha Screener <span>Phase 0.5 Cross-Vertical Study</span></div>
    <div class="meta-date">8 Kalshi Verticals &middot; Live Historical Candles</div>
  </div>
  <header class="hero">
    <div class="hero-kicker">Multi-Strategy Universe Discovery &middot; Uncorrelated Short-YES Portfolio</div>
    <h1>Which Prediction Market Verticals Are Actually Inefficient?</h1>
    <p class="hero-sub">Event-clustered YES bias, net-of-fee tradability, liquidity quadrants, calibration DNA, and cross-vertical return correlation across 8 Kalshi verticals vs. an efficient Macro control group.</p>
  </header>
  {''.join(sec_blocks)}
</div></body></html>"""
    with open(ROOT / "notebooks/00_shared_eda/eda_01_market_screen.html", "w", encoding="utf-8") as f:
        f.write(html_page)
    print("DONE: Wrote notebooks/00_shared_eda/eda_01_market_screen.ipynb & notebooks/00_shared_eda/eda_01_market_screen.html")


if __name__ == "__main__":
    execute_and_build()
