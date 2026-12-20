#!/usr/bin/env python3
"""
Build & execute Phase 0.5b — Companion Verticals Institutional Deep Audit
(~80% of Phase 0 RT Audit depth across Earnings Mentions, Media/Speech Mentions, and Awards).

Outputs:
  - notebooks/phase0_5b_companion_verticals_eda.ipynb
  - phase0_5b_companion_verticals_eda.html
  - data/phase0_5b_results.json
  - <artifact_dir>/phase0_5b_plots/p05b_01..09.png
"""
import base64
import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYLIBS = os.path.join(ROOT, ".pylibs")
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import nbformat
from nbclient import NotebookClient

NB_PATH = os.path.join(ROOT, "notebooks", "phase0_5b_companion_verticals_eda.ipynb")
HTML_PATH = os.path.join(ROOT, "phase0_5b_companion_verticals_eda.html")
ARTIFACT_PLOTS = r"C:\Users\tripayuv\.gemini\antigravity\brain\bdb93319-7c6a-452d-8df4-eaaa7a136637\phase0_5b_plots"

CELLS = []


def add_md(text: str):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def add_code(code: str):
    CELLS.append(nbformat.v4.new_code_cell(code.strip()))


# ==============================================================================
# INTRO
# ==============================================================================
add_md(
    """
# Phase 0.5b · Companion Verticals Institutional Deep Audit

Phase 0.5 screened 8 Kalshi verticals (`1,106` pre-resolution contracts across `262` events) and identified three non-RT verticals exhibiting a negative YES bias (retail over-optimism): **Earnings Call Mentions**, **Media/Speech Mentions**, and **Awards (Oscars/Emmys/Grammys)**.

Before allocating research or engineering cycles to build a second-vertical fundamental model, each candidate must pass the same institutional-grade quantitative audit we ran on Rotten Tomatoes in Phase 0:

1. **Univariate EDA** — Volume concentration, implied price skew, lifespan, and YES base rate
2. **Microstructure Friction** — Bid-ask spreads vs. Kalshi's parabolic taker fee ($0.07 \\cdot p(1-p)$)
3. **Horizon Term-Structure Sweep** — Pre-resolution Short-YES ROI across each vertical's native trading clock
4. **2D EV Mismatch Heatmaps** — Isolating exact Net Taker EV across `(Horizon × Entry Price)`
5. **Calibration Curves & Logistic MLE** — Empirical reliability vs. 45° efficiency, Brier score, and logit $(\\alpha, \\beta)$
6. **Multivariate Event-Clustered OLS** — 5-factor regression testing what drives signed calibration error $(y - p)$
7. **Temporal Event Study** — Pre-resolution martingale drift & asymmetric hype-spike mean-reversion
8. **4-Way Adversarial Stress-Test Suite** — Event-clustered bootstrap CI, Leave-K-Out outlier stress, liquidity filters, and execution-mode stress
9. **Chronological Equity Curves & Go/No-Go Scorecard** — Cumulative event PnL, `t`-Sharpe, max drawdown, and profit factor
"""
)

# ==============================================================================
# CELL 1: SETUP & DATA LOADING
# ==============================================================================
add_code(
    r"""
import os, sys, json, math, warnings
from datetime import datetime, timezone
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
PYLIBS = os.path.join(ROOT, ".pylibs")
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats, optimize
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# Minimalist Robinhood-inspired palette
GREEN = "#00C805"
GREEN_DARK = "#009904"
RED = "#FF5000"
INK = "#0A0B0D"
MUTED = "#6B7280"
BORDER = "#E5E7EB"
BG = "#FFFFFF"
SOFT = "#F8FAFC"
BLUE = "#2563EB"
AMBER = "#D97706"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#F1F5F9",
    "grid.linewidth": 0.8,
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

VERTICALS = ["Earnings Mentions", "Media/Speech Mentions", "Awards (Oscars/Emmys)"]
SHORT_NAMES = {
    "Earnings Mentions": "Earnings Mentions",
    "Media/Speech Mentions": "Media / Speech Mentions",
    "Awards (Oscars/Emmys)": "Awards (Oscars/Emmys)",
}
# Native pre-resolution horizons (in hours) tailored to each vertical's candle cadence
HORIZONS_HRS = {
    "Earnings Mentions": [21*24, 14*24, 10*24, 7*24, 5*24, 3*24, 1*24],
    "Media/Speech Mentions": [36, 24, 18, 12, 6, 3, 1],
    "Awards (Oscars/Emmys)": [30*24, 21*24, 14*24, 10*24, 7*24, 3*24, 1*24],
}
HORIZON_LABELS = {
    "Earnings Mentions": ["T-21d", "T-14d", "T-10d", "T-7d", "T-5d", "T-3d", "T-1d"],
    "Media/Speech Mentions": ["T-36h", "T-24h", "T-18h", "T-12h", "T-6h", "T-3h", "T-1h"],
    "Awards (Oscars/Emmys)": ["T-30d", "T-21d", "T-14d", "T-10d", "T-7d", "T-3d", "T-1d"],
}
# Default anchor horizon for cross-sectional snapshot (T-3d for daily, T-6h for hourly media)
ANCHOR_HRS = {
    "Earnings Mentions": 3*24,
    "Media/Speech Mentions": 6,
    "Awards (Oscars/Emmys)": 7*24,
}

def parse_ts(s):
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

def kalshi_fee(p):
    # Parabolic Kalshi taker fee: ceil(0.07 * p * (1 - p) * 100) / 100 approx continuous 0.07*p*(1-p)
    return 0.07 * p * (1.0 - p)

def short_yes_pnl(y, p_mid, spread=0.0, mode="taker_mid"):
    # Buy NO (Short YES) for 1 contract; returns (net_pnl, cost_basis).
    no_mid = 1.0 - p_mid
    if mode == "maker":
        entry = no_mid
        fee = 0.0
    elif mode == "taker_mid":
        entry = no_mid
        fee = kalshi_fee(p_mid)
    elif mode == "taker_spread":
        entry = min(0.99, no_mid + 0.5 * spread)
        fee = kalshi_fee(1.0 - entry)
    else:
        raise ValueError(mode)
    cost = max(0.01, entry + fee)
    payout = 1.0 if y == 0 else 0.0
    return payout - cost, cost

def candle_price_spread(c):
    # Extract (mid_price_0_1, spread_0_1) from Kalshi candle (already in dollars [0, 1]).
    bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
    ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
    close = float(c["c"]) if c.get("c") not in (None, "") else None
    spread = (ask - bid) if (bid is not None and ask is not None and ask >= bid) else np.nan
    if close is not None and 0.0 < close < 1.0:
        p = close
    elif bid is not None and ask is not None and ask >= bid and (bid + ask) > 0:
        p = 0.5 * (bid + ask)
    else:
        return None, np.nan
    return p, spread

def candle_at_horizon(candles, close_ts, target_hrs):
    # Return last valid candle with ts <= close_ts - target_hrs*3600, or None.
    target_ts = close_ts - target_hrs * 3600.0
    pre = [c for c in candles if c["ts"] < close_ts - 600 and candle_price_spread(c)[0] is not None]
    if not pre:
        return None
    eligible = [c for c in pre if c["ts"] <= target_ts]
    if eligible:
        return eligible[-1]
    return None

def anchor_candle(candles, close_ts, vertical):
    # Get pre-resolution anchor candle near vertical native anchor, fallback to midpoint pre-close.
    c = candle_at_horizon(candles, close_ts, ANCHOR_HRS[vertical])
    if c is not None:
        return c
    pre = [x for x in candles if x["ts"] < close_ts - 600 and candle_price_spread(x)[0] is not None]
    if not pre:
        return None
    return pre[len(pre) // 2]

def fit_logistic_mle(q, y):
    q = np.clip(np.asarray(q, dtype=float), 0.01, 0.99)
    y = np.asarray(y, dtype=float)
    logit_q = np.log(q / (1.0 - q))
    def nll(params):
        a, b = params
        z = np.clip(a + b * logit_q, -20, 20)
        p = 1.0 / (1.0 + np.exp(-z))
        return -np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    res = optimize.minimize(nll, [0.0, 1.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])

def event_clustered_boot_ci(ev_rois, n_boot=2000, seed=42):
    arr = np.asarray(ev_rois, dtype=float)
    if len(arr) < 2:
        m = float(np.mean(arr)) if len(arr) else 0.0
        return m, m, m, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value against 0
    p_val = 2.0 * min(np.mean(means <= 0), np.mean(means >= 0))
    return float(arr.mean()), float(lo), float(hi), float(min(1.0, p_val))

raw_path = os.path.join(ROOT, "data", "phase0_5_verticals.jsonl")
raw_rows = []
with open(raw_path, "r", encoding="utf-8-sig") as f:
    for line in f:
        if line.strip():
            obj = json.loads(line)
            if obj.get("vertical") in VERTICALS:
                raw_rows.append(obj)

# Build anchor snapshot dataframe + retain full candle trajectories
snap_records = []
markets_by_v = defaultdict(list)

for r in raw_rows:
    v = r["vertical"]
    res_str = str(r.get("result", "")).lower()
    if res_str not in ("yes", "no"):
        continue
    y = 1 if res_str == "yes" else 0
    ct = parse_ts(r.get("close_time"))
    ot = parse_ts(r.get("open_time"))
    cs = r.get("candles") or []
    if not ct or not cs:
        continue
    ac = anchor_candle(cs, ct, v)
    if ac is None:
        continue
    p, spread = candle_price_spread(ac)
    if p is None or not (0.01 <= p <= 0.99):
        continue
    lifespan_d = (ct - ot) / 86400.0 if ot else np.nan
    lead_d = (ct - ac["ts"]) / 86400.0
    vol = float(r.get("volume") or 0.0)
    markets_by_v[v].append({
        "vertical": v, "ticker": r["ticker"], "event_ticker": r["event_ticker"],
        "series_ticker": r.get("series_ticker", ""), "title": r.get("title", ""),
        "y": y, "volume": vol, "close_ts": ct, "open_ts": ot, "candles": cs,
        "interval": r.get("interval", 1440),
    })
    snap_records.append({
        "vertical": v, "ticker": r["ticker"], "event_ticker": r["event_ticker"],
        "series_ticker": r.get("series_ticker", ""), "title": r.get("title", ""),
        "y": y, "p": p, "spread": spread, "volume": vol,
        "lifespan_d": lifespan_d, "lead_d": lead_d,
        "close_ts": ct, "close_dt": datetime.fromtimestamp(ct, tz=timezone.utc),
        "n_candles": len(cs),
    })

df = pd.DataFrame(snap_records)
# Add event market count (how many sibling contracts share the same event)
ev_counts = df.groupby(["vertical", "event_ticker"])["ticker"].transform("count")
df["ev_mkts"] = ev_counts
# Impute missing spread with vertical median for execution stress only (keep raw for spread plots)
df["spread_med_imp"] = df.groupby("vertical")["spread"].transform(lambda s: s.fillna(s.median()).fillna(0.04))

summary_rows = []
for v in VERTICALS:
    sub = df[df["vertical"] == v]
    summary_rows.append({
        "Vertical": v,
        "Contracts": len(sub),
        "Events": sub["event_ticker"].nunique(),
        "YES Rate": f"{sub['y'].mean():.1%}",
        "Avg Implied p": f"{sub['p'].mean():.1%}",
        "YES Bias": f"{(sub['y'].mean() - sub['p'].mean()):+.1%}",
        "Med Vol": f"{sub['volume'].median():,.0f}",
        "Med Spread": f"{sub['spread'].median()*100:.1f}c",
        "Med Lifespan": f"{sub['lifespan_d'].median():.1f}d",
    })
display(pd.DataFrame(summary_rows))
"""
)

# ==============================================================================
# SECTION 01: UNIVARIATE EDA
# ==============================================================================
add_md(
    """
## 01 · Univariate EDA — Price Skew, Volume Concentration & Lifespan

Before testing trading rules, we inspect the raw structural distributions of each vertical: where contracts trade on the `[0, 100¢]` probability scale, how concentrated liquidity is (Pareto / whale dominance), and how long contracts stay open before resolution.
"""
)

add_code(
    r"""
fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.5))
fig.suptitle("01 · Univariate EDA Across Companion Verticals (Anchor Pre-Resolution Snapshot)", fontsize=13, fontweight="bold", y=0.98)

for row_i, v in enumerate(VERTICALS):
    sub = df[df["vertical"] == v]

    # Col 0: Implied Price Distribution + YES rate vertical line
    ax = axes[row_i, 0]
    ax.hist(sub["p"] * 100, bins=np.linspace(0, 100, 16), color=INK, alpha=0.82, edgecolor=BG, linewidth=0.8)
    ax.axvline(sub["p"].mean() * 100, color=RED, linestyle="--", linewidth=1.6, label=f"Mean p = {sub['p'].mean()*100:.1f}c")
    ax.axvline(sub["y"].mean() * 100, color=GREEN, linestyle="-", linewidth=1.8, label=f"Realized YES = {sub['y'].mean()*100:.1f}%")
    ax.set_title(f"{SHORT_NAMES[v]} · Implied Price (n={len(sub)})", pad=6)
    ax.set_xlabel("Market Implied YES Price (cents)")
    ax.set_ylabel("Contracts")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Col 1: Log10 Volume Distribution + Top-3 Event Share
    ax = axes[row_i, 1]
    logv = np.log10(np.maximum(sub["volume"], 1.0))
    ax.hist(logv, bins=14, color=BLUE, alpha=0.78, edgecolor=BG, linewidth=0.8)
    med_v = sub["volume"].median()
    ev_vols = sub.groupby("event_ticker")["volume"].sum().sort_values(ascending=False)
    top3_share = ev_vols.iloc[:3].sum() / max(ev_vols.sum(), 1.0)
    ax.axvline(np.log10(max(med_v, 1.0)), color=INK, linestyle="--", linewidth=1.4)
    ax.set_title(f"Log10 Volume · Med={med_v:,.0f} · Top-3 Ev={top3_share:.0%}", pad=6)
    ax.set_xlabel("log10(Contract Volume)")
    ax.set_ylabel("Contracts")

    # Col 2: Contract Lifespan Distribution
    ax = axes[row_i, 2]
    ls = sub["lifespan_d"].dropna()
    if v == "Media/Speech Mentions":
        ls_plot = np.clip(ls * 24.0, 0, 120)
        ax.hist(ls_plot, bins=14, color=AMBER, alpha=0.80, edgecolor=BG, linewidth=0.8)
        ax.axvline(ls.median() * 24.0, color=INK, linestyle="--", linewidth=1.4)
        ax.set_title(f"Contract Lifespan · Med={ls.median()*24:.1f}h (capped 120h)", pad=6)
        ax.set_xlabel("Open-to-Close Lifespan (hours)")
    else:
        ax.hist(ls, bins=14, color=AMBER, alpha=0.80, edgecolor=BG, linewidth=0.8)
        ax.axvline(ls.median(), color=INK, linestyle="--", linewidth=1.4)
        ax.set_title(f"Contract Lifespan · Med={ls.median():.1f}d (Max={ls.max():.0f}d)", pad=6)
        ax.set_xlabel("Open-to-Close Lifespan (days)")
    ax.set_ylabel("Contracts")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
"""
)

# ==============================================================================
# SECTION 02: MICROSTRUCTURE FRICTION
# ==============================================================================
add_md(
    """
## 02 · Microstructure Friction — Bid-Ask Spreads vs. Kalshi Taker Fee

A theoretical calibration edge is worthless if crossing the bid-ask spread plus Kalshi's parabolic taker fee ($0.07 \\cdot p(1-p)$) consumes the entire mismatch. Here we plot realized bid-ask spreads across price levels against the theoretical taker fee curve to determine whether each vertical requires **passive maker execution** or survives **aggressive taker entry**.
"""
)

add_code(
    r"""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
fig.suptitle("02 · Microstructure Friction — Observed Bid-Ask Spread vs. Kalshi Taker Fee", fontsize=12.5, fontweight="bold", y=1.01)

p_grid = np.linspace(0.01, 0.99, 200)
fee_grid = kalshi_fee(p_grid) * 100.0

for i, v in enumerate(VERTICALS):
    ax = axes[i]
    sub = df[(df["vertical"] == v) & df["spread"].notna()].copy()
    sp_c = sub["spread"] * 100.0
    half_sp = sp_c / 2.0
    tot_fric = half_sp + kalshi_fee(sub["p"]) * 100.0

    ax.scatter(sub["p"] * 100, sp_c, s=26, color=INK, alpha=0.55, edgecolors="none", label="Observed Full Spread")
    ax.plot(p_grid * 100, fee_grid, color=RED, linewidth=2.0, linestyle="--", label="Kalshi Taker Fee (max 1.75c)")
    ax.axhline(sp_c.median(), color=BLUE, linewidth=1.4, linestyle=":", label=f"Med Spread = {sp_c.median():.1f}c")

    ax.set_title(f"{SHORT_NAMES[v]}\nMed Half-Spread+Fee = {tot_fric.median():.1f}c (P75={tot_fric.quantile(0.75):.1f}c)", pad=8)
    ax.set_xlabel("Market Implied YES Price (cents)")
    if i == 0:
        ax.set_ylabel("Friction (cents / contract)")
    ax.set_ylim(-0.5, min(32, max(18, sp_c.quantile(0.95) + 4)))
    ax.legend(frameon=False, fontsize=8, loc="upper right")

plt.tight_layout()
plt.show()
"""
)

# ==============================================================================
# SECTION 03: HORIZON TERM-STRUCTURE SWEEP
# ==============================================================================
add_md(
    """
## 03 · Horizon Term-Structure Sweep (Native Trading Clocks)

Just as Phase 0 swept Rotten Tomatoes from `T-14d` to `T-1d`, we sweep each vertical across its **native pre-resolution trading clock**:
- **Earnings Mentions:** `T-21d` → `T-1d` (daily cadence)
- **Media/Speech Mentions:** `T-36h` → `T-1h` (hourly cadence)
- **Awards (Oscars/Emmys):** `T-30d` → `T-1d` (daily cadence)

At every horizon, we restrict strictly to contracts trading in the `5–70¢` Short-YES target zone and compute the **event-clustered mean Net Taker ROI** and **95% bootstrap confidence interval** (2,000 event-level resamples).
"""
)

add_code(
    r"""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
fig.suptitle("03 · Horizon Term-Structure Sweep — Short-YES (5–70c) Net Taker ROI & 95% Event-Clustered CI", fontsize=12.5, fontweight="bold", y=1.01)

term_results = {}
for i, v in enumerate(VERTICALS):
    ax = axes[i]
    hrs_list = HORIZONS_HRS[v]
    lbls = HORIZON_LABELS[v]
    means, los, his, ns = [], [], [], []
    term_results[v] = []

    for h, lbl in zip(hrs_list, lbls):
        ev_pnls = defaultdict(lambda: [0.0, 0.0])
        for m in markets_by_v[v]:
            c = candle_at_horizon(m["candles"], m["close_ts"], h)
            if c is None:
                continue
            p, _ = candle_price_spread(c)
            if p is None or not (0.05 <= p <= 0.70):
                continue
            pnl, cost = short_yes_pnl(m["y"], p, mode="taker_mid")
            ev_pnls[m["event_ticker"]][0] += pnl
            ev_pnls[m["event_ticker"]][1] += cost
        ev_rois = [x[0] / x[1] * 100.0 for x in ev_pnls.values() if x[1] > 0]
        mean_r, lo_r, hi_r, pval = event_clustered_boot_ci(ev_rois)
        means.append(mean_r)
        los.append(lo_r)
        his.append(hi_r)
        ns.append(len(ev_rois))
        term_results[v].append({"horizon": lbl, "events": len(ev_rois), "roi": round(mean_r, 2), "ci_lo": round(lo_r, 2), "ci_hi": round(hi_r, 2), "p_val": round(pval, 4)})

    x = np.arange(len(lbls))
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    ax.fill_between(x, los, his, color=GREEN if np.nanmean(means) > 5 else RED, alpha=0.14)
    line_col = GREEN if np.nanmean(means) > 5 else RED
    ax.plot(x, means, marker="o", linewidth=2.2, markersize=6, color=line_col)
    for xi, yi, ni in zip(x, means, ns):
        off = 3.2 if yi >= 0 else -4.8
        ax.text(xi, yi + off, f"{yi:+.0f}%\n(n={ni})", ha="center", va="bottom" if yi >= 0 else "top", fontsize=7.8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_title(f"{SHORT_NAMES[v]}", pad=8)
    ax.set_xlabel("Lead Time Before Close")
    if i == 0:
        ax.set_ylabel("Event-Mean Net Taker ROI (%)")
    ymin = min(min(los), -15) - 8
    ymax = max(max(his), 20) + 12
    ax.set_ylim(ymin, ymax)

plt.tight_layout()
plt.show()
"""
)

# ==============================================================================
# SECTION 04: 2D EV MISMATCH HEATMAPS (HORIZON x PRICE BUCKET)
# ==============================================================================
add_md(
    """
## 04 · Isolating the EV Mismatch in 2D (`Horizon × Entry Price Bucket`)

Where in the `(Time, Price)` plane does the Short-YES edge actually concentrate? Each cell below reports the **average Net Taker EV (in cents per \$1 contract)** of buying NO, along with contract count `(n)`. Green cells mark positive expected value after Kalshi taker fees; orange-red cells mark negative EV.
"""
)

add_code(
    r"""
price_bins = [(0.05, 0.20, "5–20c"), (0.20, 0.35, "20–35c"), (0.35, 0.50, "35–50c"), (0.50, 0.70, "50–70c"), (0.70, 0.95, "70–95c")]

fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
fig.suptitle("04 · 2D Net Taker EV Heatmaps — Buying NO (cents / contract) across Horizon × Price Bucket", fontsize=12.5, fontweight="bold", y=1.01)

cmap = matplotlib.colors.LinearSegmentedColormap.from_list("rh_div", [RED, "#FFF5F0", "#FFFFFF", "#ECFDF5", GREEN])

for i, v in enumerate(VERTICALS):
    ax = axes[i]
    # Use 5 representative horizons per vertical for clean readability
    h_idx = [0, 1, 3, 5, 6]
    hrs_sel = [HORIZONS_HRS[v][j] for j in h_idx]
    lbls_sel = [HORIZON_LABELS[v][j] for j in h_idx]

    mat = np.full((len(price_bins), len(hrs_sel)), np.nan)
    cnt = np.zeros((len(price_bins), len(hrs_sel)), dtype=int)

    for ci, h in enumerate(hrs_sel):
        for ri, (lo, hi, _) in enumerate(price_bins):
            vals = []
            for m in markets_by_v[v]:
                c = candle_at_horizon(m["candles"], m["close_ts"], h)
                if c is None:
                    continue
                p, _ = candle_price_spread(c)
                if p is not None and lo <= p < hi:
                    pnl, _ = short_yes_pnl(m["y"], p, mode="taker_mid")
                    vals.append(pnl * 100.0)
            cnt[ri, ci] = len(vals)
            if len(vals) >= 2:
                mat[ri, ci] = float(np.mean(vals))

    im = ax.imshow(mat, cmap=cmap, vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(np.arange(len(lbls_sel)))
    ax.set_xticklabels(lbls_sel)
    ax.set_yticks(np.arange(len(price_bins)))
    ax.set_yticklabels([b[2] for b in price_bins])
    ax.set_title(f"{SHORT_NAMES[v]}", pad=8)
    ax.set_xlabel("Horizon")
    if i == 0:
        ax.set_ylabel("YES Entry Price Bucket")

    for ri in range(len(price_bins)):
        for ci in range(len(hrs_sel)):
            n_val = cnt[ri, ci]
            val = mat[ri, ci]
            if np.isnan(val):
                txt = f"—\n(n={n_val})"
                col = MUTED
            else:
                txt = f"{val:+.0f}c\n(n={n_val})"
                col = "#FFFFFF" if abs(val) > 22 else INK
            ax.text(ci, ri, txt, ha="center", va="center", fontsize=8.0, fontweight="bold" if not np.isnan(val) else "normal", color=col)

    ax.grid(False)

plt.tight_layout()
plt.show()
"""
)

# ==============================================================================
# SECTION 05: CALIBRATION CURVES & LOGISTIC MLE
# ==============================================================================
add_md(
    """
## 05 · Calibration Curves & Logistic MLE ($\\text{logit}(p) = \\alpha + \\beta \\cdot \\text{logit}(q)$)

In a well-calibrated market, $\\alpha = 0$ and $\\beta = 1$. A strongly negative intercept ($\\alpha \\ll 0$) proves systematic **retail over-optimism** (YES contracts resolve YES far less often than priced). We also compute Brier Score and Brier Skill Score relative to naive market pricing.
"""
)

add_code(
    r"""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True)
fig.suptitle("05 · Empirical Calibration & Logistic MLE Fit (Anchor Snapshot)", fontsize=12.5, fontweight="bold", y=1.01)

cal_stats = {}
for i, v in enumerate(VERTICALS):
    ax = axes[i]
    sub = df[df["vertical"] == v].copy()
    a_mle, b_mle = fit_logistic_mle(sub["p"], sub["y"])
    brier = float(np.mean((sub["y"] - sub["p"]) ** 2))
    # Fitted logistic curve
    q_grid = np.linspace(0.02, 0.98, 200)
    p_fit = 1.0 / (1.0 + np.exp(-(a_mle + b_mle * np.log(q_grid / (1.0 - q_grid)))))
    brier_cal = float(np.mean((sub["y"] - (1.0 / (1.0 + np.exp(-(a_mle + b_mle * np.log(sub["p"] / (1.0 - sub["p"]))))))) ** 2))
    bss = 1.0 - brier_cal / max(brier, 1e-9)
    cal_stats[v] = {"alpha": round(a_mle, 3), "beta": round(b_mle, 3), "brier": round(brier, 4), "bss_recal": round(bss, 3)}

    ax.plot([0, 1], [0, 1], linestyle="--", color="#CBD5E1", linewidth=1.3, label="Perfect Calibration (45°)")
    ax.plot(q_grid, p_fit, color=RED, linewidth=2.0, alpha=0.85, label=f"Logistic MLE (α={a_mle:.2f}, β={b_mle:.2f})")

    edges = [0.0, 0.20, 0.35, 0.50, 0.70, 1.01]
    bx, by, bn = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = sub[(sub["p"] >= lo) & (sub["p"] < hi)]
        if len(b) >= 2:
            bx.append(b["p"].mean())
            by.append(b["y"].mean())
            bn.append(len(b))
    ax.scatter(bx, by, s=[min(140, 25 + 2.2 * n) for n in bn], color=INK, zorder=5, label="Empirical Bin Mean")
    for x0, y0, n0 in zip(bx, by, bn):
        ax.text(x0, min(0.95, y0 + 0.055), f"n={n0}", ha="center", fontsize=8, color=MUTED)

    ax.set_title(f"{SHORT_NAMES[v]}\nBrier={brier:.3f} · Recal Skill={bss:+.1%}", pad=8)
    ax.set_xlabel("Market Implied Probability (q)")
    if i == 0:
        ax.set_ylabel("Realized YES Resolution Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

plt.tight_layout()
plt.show()
"""
)

# ==============================================================================
# SECTION 06: MULTIVARIATE ANALYSIS — EVENT-CLUSTERED OLS
# ==============================================================================
add_md(
    """
## 06 · Multivariate Analysis — 5-Factor Event-Clustered OLS

What structural features predict signed calibration error $e_i = y_i - p_i$ (where $e_i < 0$ means YES was overpriced)? We estimate a 5-factor OLS model with **event-clustered standard errors** (accounting for sibling contracts within the same earnings call, broadcast, or awards ceremony) using standardized predictors:
- `Implied Price (p)` — Does overpricing intensify on mid/high-priced favorites?
- `Log Volume` — Do heavily traded contracts become more efficient (positive slope)?
- `Bid-Ask Spread` — Do wider-spread illiquid markets carry larger retail bias?
- `Lead Time (days)` — Does earlier entry capture larger pre-event hype?
- `Sibling Count` — Do multi-contract mention ladders exhibit stronger over-optimism?
"""
)

add_code(
    r"""
features = ["p", "log_vol", "spread_med_imp", "lead_d", "ev_mkts"]
feat_labels = ["Implied Price (p)", "Log10 Volume", "Bid-Ask Spread", "Lead Time (days)", "Event Siblings"]

df["log_vol"] = np.log10(np.maximum(df["volume"], 1.0))
df["err"] = df["y"] - df["p"]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True)
fig.suptitle("06 · Event-Clustered 5-Factor OLS Predicting Signed Calibration Error (y − p)", fontsize=12.5, fontweight="bold", y=1.01)

ols_summary = {}
for i, v in enumerate(VERTICALS):
    ax = axes[i]
    sub = df[df["vertical"] == v].dropna(subset=features + ["err"]).copy()
    X = sub[features].copy()
    # Standardize predictors (z-score) so betas are directly comparable in probability points per 1 SD
    for col in features:
        sd = X[col].std()
        X[col] = (X[col] - X[col].mean()) / (sd if sd > 1e-9 else 1.0)
    X = sm.add_constant(X)
    model = sm.OLS(sub["err"], X).fit(cov_type="cluster", cov_kwds={"groups": sub["event_ticker"]})

    coefs = [float(model.params[f]) * 100.0 for f in features]
    ses = [float(model.bse[f]) * 100.0 for f in features]
    pvals = [float(model.pvalues[f]) for f in features]
    ols_summary[v] = {
        "r2": round(float(model.rsquared), 3),
        "n": len(sub),
        "clusters": int(sub["event_ticker"].nunique()),
        "factors": {f: {"beta_pp": round(c, 2), "se_pp": round(s, 2), "p": round(pv, 4)} for f, c, s, pv in zip(features, coefs, ses, pvals)},
    }

    y_pos = np.arange(len(features))
    ax.axvline(0, color=MUTED, linestyle="--", linewidth=1.0)
    for yi, c, s, pv in zip(y_pos, coefs, ses, pvals):
        col = GREEN if (c < 0 and pv < 0.10) else (RED if (c > 0 and pv < 0.10) else INK)
        ax.errorbar(c, yi, xerr=1.96 * s, fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6.5)
        sig = "**" if pv < 0.05 else ("*" if pv < 0.10 else "")
        ax.text(c, yi + 0.22, f"{c:+.1f}pp{sig}", ha="center", va="bottom", fontsize=8.0, color=col, fontweight="bold" if sig else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_labels)
    ax.invert_yaxis()
    ax.set_title(f"{SHORT_NAMES[v]}\nR²={model.rsquared:.2f} · n={len(sub)} ({sub['event_ticker'].nunique()} clusters)", pad=8)
    ax.set_xlabel("Effect on (y − p) per +1 SD (percentage points)\n← Stronger YES Overpricing | More Efficient →")

plt.tight_layout()
plt.show()
"""
)

# ==============================================================================
# SECTION 07: TEMPORAL EVENT STUDY — MARTINGALE DRIFT & SPIKE MEAN-REVERSION
# ==============================================================================
add_md(
    """
## 07 · Temporal Event Study — Martingale Drift & Asymmetric Spike Mean-Reversion

Under an efficient martingale, the average contract price should drift flatly into resolution ($\\mathbb{E}[p_{t+\\Delta} - p_t] = 0$). Below we run two dynamic diagnostics:
- **Top Row (Martingale Drift):** Average normalized price change $(p_t - p_{\\text{start}})$ for contracts starting in the `20–70¢` zone as they approach resolution. A persistent downward drift confirms pre-close decay of retail hype.
- **Bottom Row (Asymmetric Spike Mean-Reversion):** Whenever a contract jumps by $\\ge +5\\text{¢}$ in a single candle ("Retail Hype Spike") vs. drops by $\\le -5\\text{¢}$ ("Selloff"), what is the average subsequent price move to resolution?
"""
)

add_code(
    r"""
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
fig.suptitle("07 · Temporal Event Study — Pre-Resolution Drift & Asymmetric Spike Mean-Reversion", fontsize=12.5, fontweight="bold", y=0.99)

spike_summary = {}
for i, v in enumerate(VERTICALS):
    # Top row: Normalized drift across native horizons
    ax_top = axes[0, i]
    hrs_list = HORIZONS_HRS[v]
    lbls = HORIZON_LABELS[v]
    drift_means, drift_ses = [], []
    for h in hrs_list:
        diffs = []
        for m in markets_by_v[v]:
            c_start = candle_at_horizon(m["candles"], m["close_ts"], hrs_list[0])
            c_now = candle_at_horizon(m["candles"], m["close_ts"], h)
            if c_start is None or c_now is None:
                continue
            p0_d, _ = candle_price_spread(c_start)
            pt_d, _ = candle_price_spread(c_now)
            if p0_d is None or pt_d is None:
                continue
            p0 = p0_d * 100.0
            pt = pt_d * 100.0
            if 15.0 <= p0 <= 75.0:
                diffs.append(pt - p0)
        if diffs:
            drift_means.append(float(np.mean(diffs)))
            drift_ses.append(float(np.std(diffs) / np.sqrt(len(diffs))))
        else:
            drift_means.append(0.0)
            drift_ses.append(0.0)

    x = np.arange(len(lbls))
    ax_top.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    col = RED if drift_means[-1] < 0 else BLUE
    ax_top.plot(x, drift_means, marker="o", linewidth=2.0, color=col)
    ax_top.fill_between(x, np.array(drift_means) - 1.96*np.array(drift_ses), np.array(drift_means) + 1.96*np.array(drift_ses), color=col, alpha=0.14)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(lbls)
    ax_top.set_title(f"{SHORT_NAMES[v]} · Pre-Close Price Drift (15–75c)", pad=6)
    if i == 0:
        ax_top.set_ylabel("Avg Price Change vs Start (cents)")

    # Bottom row: Forward move to resolution after +5c spike vs -5c drop
    ax_bot = axes[1, i]
    up_fwd, dn_fwd = [], []
    for m in markets_by_v[v]:
        cs = []
        for c in m["candles"]:
            if c["ts"] < m["close_ts"] - 600:
                p_d, _ = candle_price_spread(c)
                if p_d is not None:
                    cs.append(p_d * 100.0)
        if len(cs) < 3:
            continue
        res_c = 100.0 if m["y"] == 1 else 0.0
        for j in range(1, len(cs)):
            p_prev = cs[j-1]
            p_curr = cs[j]
            chg = p_curr - p_prev
            if 10.0 <= p_curr <= 85.0:
                if chg >= 5.0:
                    up_fwd.append(res_c - p_curr)
                elif chg <= -5.0:
                    dn_fwd.append(res_c - p_curr)

    up_m = float(np.mean(up_fwd)) if up_fwd else 0.0
    dn_m = float(np.mean(dn_fwd)) if dn_fwd else 0.0
    up_se = float(np.std(up_fwd) / np.sqrt(max(len(up_fwd), 1)))
    dn_se = float(np.std(dn_fwd) / np.sqrt(max(len(dn_fwd), 1)))
    spike_summary[v] = {"up_n": len(up_fwd), "up_fwd_c": round(up_m, 1), "dn_n": len(dn_fwd), "dn_fwd_c": round(dn_m, 1)}

    bars = ax_bot.bar([0, 1], [up_m, dn_m], width=0.52, color=[GREEN if up_m < 0 else RED, RED if dn_m < 0 else BLUE], alpha=0.88)
    ax_bot.errorbar([0, 1], [up_m, dn_m], yerr=[1.96*up_se, 1.96*dn_se], fmt="none", ecolor=INK, elinewidth=1.4, capsize=4)
    ax_bot.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    ax_bot.set_xticks([0, 1])
    ax_bot.set_xticklabels([f"+5c Hype Spike\n(n={len(up_fwd)})", f"−5c Selloff\n(n={len(dn_fwd)})"])
    ax_bot.set_title("Forward Move to Resolution (Res − p)", pad=6)
    if i == 0:
        ax_bot.set_ylabel("Avg Resolution − Entry (cents)")
    for xi, val, se in [(0, up_m, up_se), (1, dn_m, dn_se)]:
        y_txt = val - 1.96*se - 3.5 if val < 0 else val + 1.96*se + 2.5
        ax_bot.text(xi, y_txt, f"{val:+.1f}c", ha="center", va="top" if val < 0 else "bottom", fontsize=9, fontweight="bold", color=INK)
    ax_bot.set_ylim(min(up_m - 1.96*up_se, dn_m - 1.96*dn_se, -10) - 12, max(up_m + 1.96*up_se, dn_m + 1.96*dn_se, 10) + 12)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
"""
)

# ==============================================================================
# SECTION 08: INSTITUTIONAL 4-WAY STRESS-TEST SUITE
# ==============================================================================
add_md(
    """
## 08 · Institutional 4-Way Adversarial Stress-Test Suite

Every candidate vertical must survive four adversarial stress tests on the `5–70¢` Short-YES strategy (anchor snapshot):
1. **Leave-K-Out Event Outlier Stress** (`Drop 0` → `Drop 3` best events) — Does the edge survive removing the biggest winners?
2. **Liquidity & Spread Filter Stress** — Does the edge hold on tradeable contracts (`Vol >= 1K`, `Vol >= 5K`, `Spread <= 6c`)?
3. **Execution Friction Stress** — `Maker (0% fee)` vs. `Taker Mid` vs. `Taker Crossing Half-Spread + Fee`
4. **Event-Clustered Bootstrap Significance** — Does the 95% event-clustered CI clear `0%`?
"""
)

add_code(
    r"""
def eval_ev_rois(sub_df, mode="taker_mid"):
    ev_pnls = defaultdict(lambda: [0.0, 0.0])
    for _, r in sub_df.iterrows():
        pnl, cost = short_yes_pnl(r["y"], r["p"], spread=r["spread_med_imp"], mode=mode)
        ev_pnls[r["event_ticker"]][0] += pnl
        ev_pnls[r["event_ticker"]][1] += cost
    return [x[0] / x[1] * 100.0 for x in ev_pnls.values() if x[1] > 0]

fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.2))
fig.suptitle("08 · Institutional Stress-Test Suite — Outlier, Liquidity & Execution Friction", fontsize=13, fontweight="bold", y=0.98)

stress_summary = {}
for row_i, v in enumerate(VERTICALS):
    base = df[(df["vertical"] == v) & (df["p"] >= 0.05) & (df["p"] <= 0.70)].copy()
    ev_rois_sorted = sorted(eval_ev_rois(base, mode="taker_mid"), reverse=True)
    mean_b, lo_b, hi_b, p_b = event_clustered_boot_ci(ev_rois_sorted)

    # Col 0: Leave-K-Out Outlier Stress
    ax = axes[row_i, 0]
    ks = [0, 1, 2, 3]
    lko = [float(np.mean(ev_rois_sorted[k:])) if len(ev_rois_sorted) > k else 0.0 for k in ks]
    cols = [GREEN if x > 0 else RED for x in lko]
    ax.bar(ks, lko, width=0.55, color=cols, alpha=0.9)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    for k, val in zip(ks, lko):
        ax.text(k, val + (2.0 if val >= 0 else -2.5), f"{val:+.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, fontweight="bold", color=GREEN_DARK if val > 0 else RED)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"Drop {k}" for k in ks])
    ax.set_title(f"{SHORT_NAMES[v]} · Leave-K-Out (n={len(ev_rois_sorted)} ev, p={p_b:.3f})", pad=6)
    ax.set_ylabel("Net Taker ROI (%)")
    ax.set_ylim(min(min(lko), -8) - 8, max(max(lko), 15) + 12)

    # Col 1: Liquidity & Spread Filter Stress
    ax = axes[row_i, 1]
    filters = [
        ("All\n5–70c", base),
        ("Vol\n>=1K", base[base["volume"] >= 1000]),
        ("Vol\n>=5K", base[base["volume"] >= 5000]),
        ("Spread\n<=6c", base[base["spread_med_imp"] <= 0.06]),
    ]
    f_vals, f_ns = [], []
    for _, fdf in filters:
        r_list = eval_ev_rois(fdf, mode="taker_mid")
        f_vals.append(float(np.mean(r_list)) if r_list else 0.0)
        f_ns.append(len(r_list))
    ax.bar(np.arange(len(filters)), f_vals, width=0.55, color=[GREEN if x > 0 else RED for x in f_vals], alpha=0.9)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    for xi, (val, n_ev) in enumerate(zip(f_vals, f_ns)):
        ax.text(xi, val + (2.0 if val >= 0 else -2.5), f"{val:+.1f}%\n(n={n_ev})", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.0, fontweight="bold", color=INK)
    ax.set_xticks(np.arange(len(filters)))
    ax.set_xticklabels([f[0] for f in filters])
    ax.set_title("Liquidity & Spread Filter Stress", pad=6)
    ax.set_ylim(min(min(f_vals), -10) - 10, max(max(f_vals), 15) + 14)

    # Col 2: Execution Friction Stress
    ax = axes[row_i, 2]
    modes = [("Maker\n(0% Fee)", "maker"), ("Taker\n(Mid+Fee)", "taker_mid"), ("Taker\n(Cross+Fee)", "taker_spread")]
    m_vals = [float(np.mean(eval_ev_rois(base, mode=m))) for _, m in modes]
    ax.bar(np.arange(len(modes)), m_vals, width=0.52, color=[GREEN if x > 0 else RED for x in m_vals], alpha=0.9)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    for xi, val in enumerate(m_vals):
        ax.text(xi, val + (2.0 if val >= 0 else -2.5), f"{val:+.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, fontweight="bold", color=GREEN_DARK if val > 0 else RED)
    ax.set_xticks(np.arange(len(modes)))
    ax.set_xticklabels([m[0] for m in modes])
    ax.set_title("Execution Friction Stress", pad=6)
    ax.set_ylim(min(min(m_vals), -10) - 8, max(max(m_vals), 15) + 12)

    stress_summary[v] = {
        "n_events": len(ev_rois_sorted),
        "boot_mean": round(mean_b, 2), "boot_ci": [round(lo_b, 2), round(hi_b, 2)], "boot_p": round(p_b, 4),
        "drop3_roi": round(lko[-1], 2),
        "vol5k_roi": round(f_vals[2], 2),
        "maker_roi": round(m_vals[0], 2), "taker_mid_roi": round(m_vals[1], 2), "taker_spread_roi": round(m_vals[2], 2),
    }

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
"""
)

# ==============================================================================
# SECTION 09: CHRONOLOGICAL EQUITY CURVES & GO/NO-GO SCORECARD
# ==============================================================================
add_md(
    """
## 09 · Chronological Event Equity Curves & Institutional Go/No-Go Scorecard

Finally, we sort resolved events strictly chronologically (`$1` equal risk per event in the `5–70¢` Short-YES zone) and track cumulative PnL, event-level `t`-Sharpe ($\\bar{r} / (s / \\sqrt{N})$), max drawdown, and profit factor under both **Passive Maker** and **Realistic Taker (Spread + Fee)** execution.
"""
)

add_code(
    r"""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
fig.suptitle("09 · Chronological Event Equity Curves ($1 Risk/Event · 5–70c Short-YES)", fontsize=12.5, fontweight="bold", y=1.01)

scorecard = []
for i, v in enumerate(VERTICALS):
    ax = axes[i]
    base = df[(df["vertical"] == v) & (df["p"] >= 0.05) & (df["p"] <= 0.70)].copy()

    curves = {}
    metrics = {}
    for mode in ["maker", "taker_spread"]:
        ev_rows = []
        for ev, grp in base.groupby("event_ticker"):
            ct = grp["close_ts"].max()
            pnl_sum = 0.0
            cost_sum = 0.0
            for _, r in grp.iterrows():
                p_net, c_bas = short_yes_pnl(r["y"], r["p"], spread=r["spread_med_imp"], mode=mode)
                pnl_sum += p_net
                cost_sum += c_bas
            if cost_sum > 0:
                ev_rows.append((ct, pnl_sum / cost_sum))
        ev_rows.sort(key=lambda x: x[0])
        rets = np.array([x[1] for x in ev_rows], dtype=float)
        eq = np.concatenate([[0.0], np.cumsum(rets)])
        peak = np.maximum.accumulate(eq)
        dd = eq - peak
        max_dd = float(dd.min())
        t_sharpe = float(rets.mean() / (rets.std(ddof=1) / np.sqrt(len(rets)))) if len(rets) > 1 and rets.std(ddof=1) > 0 else 0.0
        wins = rets[rets > 0].sum()
        losses = abs(rets[rets < 0].sum())
        pf = float(wins / losses) if losses > 1e-9 else 99.0
        curves[mode] = eq
        metrics[mode] = {"cum": float(eq[-1]), "max_dd": max_dd, "t_sharpe": t_sharpe, "pf": pf, "n_ev": len(rets), "win_rate": float((rets > 0).mean()) if len(rets) else 0.0}

    x = np.arange(len(curves["maker"]))
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.0)
    ax.plot(x, curves["maker"], linewidth=2.2, color=GREEN, label=f"Maker: {metrics['maker']['cum']:+.2f}R (t={metrics['maker']['t_sharpe']:.2f})")
    ax.plot(x, curves["taker_spread"], linewidth=2.0, color=INK, linestyle="-", label=f"Taker+Spread: {metrics['taker_spread']['cum']:+.2f}R (t={metrics['taker_spread']['t_sharpe']:.2f})")
    ax.fill_between(x, curves["taker_spread"], 0, where=(curves["taker_spread"] >= 0), color=GREEN, alpha=0.08)
    ax.fill_between(x, curves["taker_spread"], 0, where=(curves["taker_spread"] < 0), color=RED, alpha=0.10)

    ax.set_title(f"{SHORT_NAMES[v]}\nTaker MaxDD={metrics['taker_spread']['max_dd']:.2f}R · PF={min(metrics['taker_spread']['pf'], 99):.1f}", pad=8)
    ax.set_xlabel("Chronological Event #")
    if i == 0:
        ax.set_ylabel("Cumulative Return (R = $1 Risk/Event)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    st = stress_summary[v]
    verdict = "GO (Pillar #2)" if (st["drop3_roi"] > 10 and st["taker_spread_roi"] > 10 and st["boot_p"] < 0.05) else ("WATCHLIST (Risk-Capped)" if st["drop3_roi"] > 0 and st["taker_spread_roi"] > 0 else "NO-GO (Needs Precursor ML)")
    scorecard.append({
        "Vertical": SHORT_NAMES[v],
        "Events": st["n_events"],
        "Maker ROI": f"{st['maker_roi']:+.1f}%",
        "Taker+Spread ROI": f"{st['taker_spread_roi']:+.1f}%",
        "Drop-3 ROI": f"{st['drop3_roi']:+.1f}%",
        "Boot p": f"{st['boot_p']:.3f}",
        "Taker t-Sharpe": f"{metrics['taker_spread']['t_sharpe']:.2f}",
        "Max DD": f"{metrics['taker_spread']['max_dd']:.2f}R",
        "Verdict": verdict,
    })

plt.tight_layout()
plt.show()

sc_df = pd.DataFrame(scorecard)
display(sc_df)

# Persist machine-readable JSON summary
out_json = {
    "scorecard": scorecard,
    "calibration": cal_stats,
    "ols": ols_summary,
    "spikes": spike_summary,
    "stress": stress_summary,
    "term_structure": term_results,
}
with open(os.path.join(ROOT, "data", "phase0_5b_results.json"), "w", encoding="utf-8") as f:
    json.dump(out_json, f, indent=2)
print("Saved data/phase0_5b_results.json")
"""
)


def md_to_html(md_text: str) -> str:
    """Minimal clean markdown-to-HTML converter for notebook narrative cells."""
    lines = md_text.splitlines()
    out = []
    in_ul = False
    in_ol = False
    for raw in lines:
        line = raw.strip()
        if not line:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if in_ol:
                out.append("</ol>")
                in_ol = False
            continue
        if line.startswith("## "):
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("- "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_fmt(line[2:])}</li>")
        elif len(line) > 3 and line[0].isdigit() and line[1:3] == ". ":
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_fmt(line[3:])}</li>")
        else:
            if in_ul: out.append("</ul>"); in_ul = False
            if in_ol: out.append("</ol>"); in_ol = False
            out.append(f"<p>{inline_fmt(line)}</p>")
    if in_ul: out.append("</ul>")
    if in_ol: out.append("</ol>")
    return "\n".join(out)


def inline_fmt(s: str) -> str:
    import re
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    # Clean display of simple inline LaTeX snippets
    s = s.replace("$0.07 \\cdot p(1-p)$", "<code>0.07 × p(1−p)</code>")
    s = s.replace("$\\text{logit}(p) = \\alpha + \\beta \\cdot \\text{logit}(q)$", "<code>logit(p) = α + β · logit(q)</code>")
    s = s.replace("$\\alpha = 0$", "<code>α = 0</code>").replace("$\\beta = 1$", "<code>β = 1</code>")
    s = s.replace("$\\alpha \\ll 0$", "<code>α ≪ 0</code>")
    s = s.replace("$e_i = y_i - p_i$", "<code>e = y − p</code>").replace("$e_i < 0$", "<code>e &lt; 0</code>")
    s = s.replace("$\\mathbb{E}[p_{t+\\Delta} - p_t] = 0$", "<code>E[p(t+Δ) − p(t)] = 0</code>")
    s = s.replace("$(p_t - p_{\\text{start}})$", "<code>(p_t − p_start)</code>")
    s = s.replace("$\\ge +5\\text{¢}$", "<code>≥ +5¢</code>").replace("$\\le -5\\text{¢}$", "<code>≤ −5¢</code>")
    s = s.replace("$\\bar{r} / (s / \\sqrt{N})$", "<code>mean(r) / (sd / √N)</code>")
    s = s.replace("\\$", "$")
    return s


def export_html_and_pngs(nb):
    os.makedirs(ARTIFACT_PLOTS, exist_ok=True)
    body_parts = []
    fig_idx = 0

    for cell in nb.cells:
        if cell.cell_type == "markdown":
            body_parts.append(f'<section class="md-block">{md_to_html(cell.source)}</section>')
        elif cell.cell_type == "code":
            outputs_html = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "image/png" in data:
                        fig_idx += 1
                        b64 = data["image/png"]
                        if isinstance(b64, list):
                            b64 = "".join(b64)
                        b64_clean = b64.strip()
                        png_path = os.path.join(ARTIFACT_PLOTS, f"p05b_{fig_idx:02d}.png")
                        with open(png_path, "wb") as pf:
                            pf.write(base64.b64decode(b64_clean))
                        outputs_html.append(f'<div class="chart-wrap"><img src="data:image/png;base64,{b64_clean}" alt="Figure {fig_idx:02d}" /></div>')
                    elif "text/html" in data:
                        h = data["text/html"]
                        if isinstance(h, list):
                            h = "".join(h)
                        outputs_html.append(f'<div class="table-wrap">{h}</div>')
                elif otype == "stream":
                    txt = out.get("text", "")
                    if isinstance(txt, list):
                        txt = "".join(txt)
                    if txt.strip():
                        outputs_html.append(f'<pre class="stream-out">{html.escape(txt.strip())}</pre>')

            code_escaped = html.escape(cell.source)
            body_parts.append(
                f"""
                <div class="cell-block">
                  {''.join(outputs_html)}
                  <details class="code-toggle">
                    <summary>Show Python code</summary>
                    <pre><code>{code_escaped}</code></pre>
                  </details>
                </div>
                """
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phase 0.5b · Companion Verticals Institutional Deep Audit</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --surface: #F8FAFC;
    --ink: #0A0B0D;
    --muted: #6B7280;
    --border: #E5E7EB;
    --green: #00C805;
    --red: #FF5000;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 15px;
    line-height: 1.6;
    font-variant-numeric: tabular-nums;
  }}
  .page {{
    max-width: 1180px;
    margin: 0 auto;
    padding: 36px 28px 80px;
  }}
  .topbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 16px;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
    font-size: 12.5px;
    color: var(--muted);
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }}
  .pill {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    background: #ECFDF5;
    color: #008A04;
    font-weight: 600;
    font-size: 11.5px;
  }}
  h1 {{
    font-size: 28px;
    letter-spacing: -0.02em;
    margin: 0 0 12px;
    line-height: 1.2;
  }}
  h2 {{
    font-size: 19px;
    letter-spacing: -0.015em;
    margin: 40px 0 10px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
  }}
  p {{ margin: 0 0 12px; color: #374151; }}
  ul, ol {{ margin: 0 0 14px; padding-left: 20px; color: #374151; }}
  li {{ margin-bottom: 4px; }}
  code {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 12.5px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 5px;
    color: var(--ink);
  }}
  .chart-wrap {{
    margin: 14px 0 10px;
    padding: 14px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--bg);
  }}
  .chart-wrap img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .table-wrap {{
    overflow-x: auto;
    margin: 14px 0;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table.dataframe {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  table.dataframe th, table.dataframe td {{
    padding: 9px 12px;
    text-align: right;
    border-bottom: 1px solid var(--border);
  }}
  table.dataframe th:first-child, table.dataframe td:first-child,
  table.dataframe th:nth-child(2), table.dataframe td:nth-child(2) {{
    text-align: left;
  }}
  table.dataframe thead th {{
    background: var(--surface);
    color: var(--muted);
    font-weight: 600;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .code-toggle {{
    margin: 6px 0 18px;
  }}
  .code-toggle summary {{
    cursor: pointer;
    font-size: 12px;
    color: var(--muted);
    user-select: none;
  }}
  .code-toggle pre {{
    margin: 8px 0 0;
    padding: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow-x: auto;
    font-size: 12px;
    line-height: 1.45;
  }}
  .code-toggle pre code {{
    border: none;
    background: transparent;
    padding: 0;
  }}
  .stream-out {{
    font-size: 12px;
    color: var(--muted);
    background: var(--surface);
    padding: 8px 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }}
</style>
</head>
<body>
  <div class="page">
    <div class="topbar">
      <span>RT-Pred-Market-Trading · Phase 0.5b Deep Audit</span>
      <span class="pill">3 Companion Verticals · 9 Institutional Modules</span>
    </div>
    {''.join(body_parts)}
  </div>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"Wrote HTML ({len(html_doc):,} bytes) and exported {fig_idx} PNGs to {ARTIFACT_PLOTS}")


def main():
    import io
    import contextlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    print(f"Executing {len(nb.cells)} cells in-process...")
    ns = {}
    exec_count = 0

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        exec_count += 1
        cell.execution_count = exec_count
        outputs = []

        def _display(obj):
            if isinstance(obj, pd.DataFrame):
                outputs.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"text/html": obj.to_html(index=False, classes="dataframe"), "text/plain": str(obj)},
                        metadata={},
                    )
                )
            else:
                outputs.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"text/plain": str(obj)},
                        metadata={},
                    )
                )

        def _show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode("ascii")
                outputs.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"image/png": b64, "text/plain": "<Figure>"},
                        metadata={},
                    )
                )
            plt.close("all")

        ns["display"] = _display
        orig_show = plt.show
        plt.show = _show
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(cell.source, f"<cell-{idx}>", "exec"), ns)
        finally:
            plt.show = orig_show

        out_txt = stdout_buf.getvalue()
        if out_txt.strip():
            outputs.append(nbformat.v4.new_output(output_type="stream", name="stdout", text=out_txt))
        cell.outputs = outputs

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook: {NB_PATH}")
    export_html_and_pngs(nb)


if __name__ == "__main__":
    main()
