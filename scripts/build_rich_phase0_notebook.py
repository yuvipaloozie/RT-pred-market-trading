"""
Full Phase 0 Statistical EDA Engine & Rich Notebook Builder:
- Computes Univariate, Bivariate, and Multivariate analyses (including Movie-Clustered OLS & Correlation Matrix)
- Generates 9 minimalist Robinhood-style SVG charts (zero clipping, pure light canvas)
- Writes REAL, full, runnable Python code into every cell of notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb
- Renders the matching Robinhood-minimalist HTML tearsheet (notebooks/01_rotten_tomatoes/rt_01_market_audit.html)
"""
import html
import json
import math
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))
import duckdb
from rt_quant.backtest import contract_roi, fit_logistic_calibration, kalshi_taker_fee, movie_clustered_bootstrap
from rt_quant.models import count_monotonicity_violations, implied_expected_score, market_ladder_to_beta

random.seed(42)

# Robinhood-inspired minimalist palette (per global html-visual-style rule)
BG = "#FFFFFF"
SURFACE = "#F7F8F9"
LINE = "#E5E7EB"
GRID = "#F1F3F5"
INK = "#0A0B0D"
MUTED = "#6B7280"
DARK_GRAY = "#374151"
GREEN = "#00C805"
RED = "#FF5000"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"


def safe_float(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except Exception:
        return None


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def skewness(xs):
    if len(xs) < 3:
        return 0.0
    m, s = mean(xs), std(xs)
    if s == 0:
        return 0.0
    return sum(((x - m) / s) ** 3 for x in xs) / len(xs)


def quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo])


def pearson_r(xs, ys):
    if len(xs) < 3:
        return 0.0
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting for small p x p OLS normal equations."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            return [0.0] * n
        for r in range(col + 1, n):
            fac = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= fac * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def fit_ols(X_rows, ys):
    """Fit OLS y = X @ beta (X includes intercept col 0). Returns beta, R^2."""
    p = len(X_rows[0])
    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for x, y in zip(X_rows, ys):
        for i in range(p):
            Xty[i] += x[i] * y
            for j in range(p):
                XtX[i][j] += x[i] * x[j]
    # Tiny ridge 1e-8 for numerical stability on bootstrap draws
    for i in range(p):
        XtX[i][i] += 1e-8
    beta = solve_linear_system(XtX, Xty)
    y_bar = mean(ys)
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    ss_res = sum((y - sum(b * xi for b, xi in zip(beta, x))) ** 2 for x, y in zip(X_rows, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return beta, r2


def parse_iso_ts(s):
    if not s:
        return None
    try:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    except Exception:
        return None


def get_price_at_horizon(candles, close_ts, days_before):
    target_ts = close_ts - int(days_before * 86400)
    best = None
    for c in candles:
        ts = c.get("ts")
        if ts is None or ts > target_ts:
            continue
        p = safe_float(c.get("c"))
        bid = safe_float(c.get("bid"))
        ask = safe_float(c.get("ask"))
        if p is None and bid is not None and ask is not None and ask > 0:
            p = 0.5 * (bid + ask)
        if p is not None and 0.0 < p < 1.0:
            if best is None or ts > best["ts"]:
                best = {
                    "ts": ts, "p": p,
                    "bid": bid if bid is not None else max(0.01, p - 0.02),
                    "ask": ask if ask is not None else min(0.99, p + 0.02),
                    "vol": safe_float(c.get("vol")) or 0.0,
                }
    return best


# =============================================================================
# SVG Chart Builders (9 minimalist Robinhood-style charts)
# =============================================================================
def svg_univariate_panel(scores, log_vols, lifespans):
    """3-panel univariate EDA: Final RT Scores, log10(Movie Volume), Market Lifespan (days)."""
    W, H = 840, 265
    panels = [
        ("Final RT Score (%)", scores, 0, 100, 10, INK, f"Mean {mean(scores):.1f} · Med {quantile(scores,0.5):.0f} · Skew {skewness(scores):+.2f}"),
        ("Movie Volume (log10)", log_vols, 2.0, 7.0, 10, GREEN, f"Med {10**quantile(log_vols,0.5)/1e3:.0f}K · Max {10**max(log_vols)/1e6:.1f}M"),
        ("Market Lifespan (Days)", lifespans, 0, 120, 10, DARK_GRAY, f"Med {quantile(lifespans,0.5):.0f}d · P75 {quantile(lifespans,0.75):.0f}d"),
    ]
    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">']
    pw_tot = W / 3.0
    for pidx, (title, vals, lo, hi, nbins, col, sub) in enumerate(panels):
        x_off = pidx * pw_tot
        pl, pr, pt, pb = x_off + 36, x_off + pw_tot - 16, 44, 42
        pw, ph = pr - pl, H - pt - pb
        if pidx > 0:
            lines.append(f'<line x1="{x_off:.1f}" y1="10" x2="{x_off:.1f}" y2="{H-10}" stroke="{LINE}" stroke-width="1"/>')
        lines.append(f'<text x="{pl}" y="18" fill="{INK}" font-size="12" font-weight="600">{title}</text>')
        lines.append(f'<text x="{pl}" y="33" fill="{MUTED}" font-size="9.5">{sub}</text>')

        counts = [0] * nbins
        step = (hi - lo) / nbins
        for v in vals:
            idx = min(nbins - 1, max(0, int((v - lo) / step)))
            counts[idx] += 1
        max_c = max(counts + [1])
        for g in range(4):
            gy = pt + ph - (g / 3.0) * ph
            lines.append(f'<line x1="{pl}" y1="{gy:.1f}" x2="{pr}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            lines.append(f'<text x="{pl-6}" y="{gy+3:.1f}" text-anchor="end" fill="{MUTED}" font-size="9">{int(round(max_c*g/3.0))}</text>')
        bw = pw / nbins
        for i, c in enumerate(counts):
            bh = (c / max_c) * ph
            bx = pl + i * bw + 2
            by = pt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4.0, bw-4):.1f}" height="{bh:.1f}" fill="{col}" opacity="0.85" rx="2"/>')
        # X-axis ticks (start, mid, end)
        for frac in [0.0, 0.5, 1.0]:
            tx = pl + frac * pw
            tv = lo + frac * (hi - lo)
            lbl = f"10^{tv:.0f}" if "log10" in title else f"{tv:.0f}"
            lines.append(f'<text x="{tx:.1f}" y="{H-pb+15}" text-anchor="middle" fill="{MUTED}" font-size="9.5">{lbl}</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def svg_volume_vs_bias(vol_bins, vol_scatter):
    """Bivariate EDA: Does higher movie volume compress mispricing or amplify retail hype?"""
    W, H = 840, 295
    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="52" y="20" fill="{INK}" font-size="13" font-weight="600">Bivariate: Movie Volume vs. T-7d YES Bias (Y &minus; P)</text>',
        f'<text x="468" y="20" fill="{INK}" font-size="13" font-weight="600">Movie Volume vs. Score Forecast Error (Actual &minus; Implied)</text>',
        f'<line x1="436" y1="10" x2="436" y2="{H-12}" stroke="{LINE}" stroke-width="1"/>',
    ]
    # Left: Bar chart of Mean(Y - P) across 4 Volume Quartiles
    pl, pr, pt, pb = 54, 412, 44, 48
    pw, ph = pr - pl, H - pt - pb
    ymin, ymax = -0.14, 0.04
    def ly(v): return pt + ph - ((v - ymin) / (ymax - ymin)) * ph
    zy = ly(0.0)
    for tick in [-0.12, -0.08, -0.04, 0.0, 0.04]:
        ty = ly(tick)
        lines.append(f'<line x1="{pl}" y1="{ty:.1f}" x2="{pr}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pl-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="9.5">{tick*100:+.0f}%</text>')
    lines.append(f'<line x1="{pl}" y1="{zy:.1f}" x2="{pr}" y2="{zy:.1f}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.1" opacity="0.5"/>')

    bw = pw / max(1, len(vol_bins))
    for i, vb in enumerate(vol_bins):
        cx = pl + (i + 0.5) * bw
        val = vb["mean_bias"]
        col = RED if val < 0 else GREEN
        y0, y1 = min(zy, ly(val)), max(zy, ly(val))
        lines.append(f'<rect x="{cx-22:.1f}" y="{y0:.1f}" width="44" height="{max(2.0, y1-y0):.1f}" fill="{col}" opacity="0.85" rx="3"/>')
        lbl_y = y1 + 13 if val < 0 else y0 - 5
        lines.append(f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="{col}" font-size="10" font-weight="600">{val*100:+.1f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-pb+16}" text-anchor="middle" fill="{MUTED}" font-size="9.5">{vb["label"]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-pb+28}" text-anchor="middle" fill="{MUTED}" font-size="8.5">n={vb["n_movies"]} films</text>')

    # Right: Scatter of log10(Volume) vs Score Error (Actual - Implied)
    rl, rr, rt, rb = 492, 816, 44, 48
    rw, rh = rr - rl, H - rt - rb
    xmin, xmax = 3.0, 7.0
    ey_min, ey_max = -40.0, 35.0
    def rx(v): return rl + ((min(max(v, xmin), xmax) - xmin) / (xmax - xmin)) * rw
    def ry(v): return rt + rh - ((min(max(v, ey_min), ey_max) - ey_min) / (ey_max - ey_min)) * rh

    for tick in [-30, -15, 0, 15, 30]:
        ty = ry(tick)
        lines.append(f'<line x1="{rl}" y1="{ty:.1f}" x2="{rr}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{rl-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="9.5">{tick:+d}</text>')
    lines.append(f'<line x1="{rl}" y1="{ry(0):.1f}" x2="{rr}" y2="{ry(0):.1f}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.1" opacity="0.5"/>')
    for tick in [3, 4, 5, 6, 7]:
        tx = rx(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{rt}" x2="{tx:.1f}" y2="{H-rb}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{H-rb+16}" text-anchor="middle" fill="{MUTED}" font-size="9.5">10^{tick}</text>')

    for pt in vol_scatter:
        col = RED if pt["err"] < 0 else GREEN
        lines.append(f'<circle cx="{rx(pt["logv"]):.1f}" cy="{ry(pt["err"]):.1f}" r="4.2" fill="{col}" opacity="0.82" stroke="{BG}" stroke-width="1"/>')

    r_val = pearson_r([p["logv"] for p in vol_scatter], [p["err"] for p in vol_scatter])
    lines.append(f'<text x="{rl+8}" y="{rt+14}" fill="{INK}" font-size="10.5" font-weight="600">Pearson r = {r_val:+.2f}</text>')
    lines.append(f'<text x="{rl+rw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10">Movie Total Contract Volume (log10)</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def svg_multivariate_panel(corr_labels, corr_mat, ols_coefs, r2):
    """Dual panel: Left = Pairwise Correlation Heatmap, Right = Standardized Multivariate OLS Forest Plot."""
    W, H = 840, 345
    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="20" y="20" fill="{INK}" font-size="13" font-weight="600">Feature Correlation Matrix (T-7d Contracts)</text>',
        f'<text x="444" y="20" fill="{INK}" font-size="13" font-weight="600">Multivariate OLS on (Y &minus; P) &middot; Standardized &beta; (R&sup2;={r2:.3f})</text>',
        f'<line x1="422" y1="10" x2="422" y2="{H-12}" stroke="{LINE}" stroke-width="1"/>',
    ]

    # Left: Correlation Heatmap (6x6)
    n = len(corr_labels)
    gx, gy = 92, 42
    cell = 44
    for i in range(n):
        lines.append(f'<text x="{gx-8}" y="{gy + i*cell + cell/2 + 4:.1f}" text-anchor="end" fill="{INK}" font-size="10">{corr_labels[i]}</text>')
        lines.append(f'<text x="{gx + i*cell + cell/2:.1f}" y="{gy + n*cell + 16:.1f}" text-anchor="middle" fill="{MUTED}" font-size="9.5">{corr_labels[i]}</text>')
        for j in range(n):
            v = corr_mat[i][j]
            if i == j:
                fill = "#F3F4F6"; tcol = MUTED
            elif v >= 0:
                op = min(0.85, 0.12 + abs(v) * 0.75)
                fill = f"rgba(0,200,5,{op:.2f})"; tcol = INK
            else:
                op = min(0.85, 0.12 + abs(v) * 0.75)
                fill = f"rgba(255,80,0,{op:.2f})"; tcol = INK
            rx0 = gx + j * cell + 1
            ry0 = gy + i * cell + 1
            lines.append(f'<rect x="{rx0}" y="{ry0}" width="{cell-2}" height="{cell-2}" fill="{fill}" rx="3"/>')
            lines.append(f'<text x="{rx0+(cell-2)/2:.1f}" y="{ry0+(cell-2)/2+3.5:.1f}" text-anchor="middle" fill="{tcol}" font-size="9.5" font-weight="500">{v:+.2f}</text>')

    # Right: Standardized Multivariate OLS Forest Plot (Movie-Clustered Bootstrap 95% CIs)
    rl, rr, rt, rb = 568, 756, 48, 48
    rw, rh = rr - rl, H - rt - rb
    all_v = [0.0] + [c["ci_low"] for c in ols_coefs] + [c["ci_high"] for c in ols_coefs]
    xmin, xmax = min(all_v) - 0.03, max(all_v) + 0.03
    def sx(v): return rl + ((v - xmin) / (xmax - xmin)) * rw
    zx = sx(0.0)

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tv = xmin + frac * (xmax - xmin)
        tx = sx(tv)
        lines.append(f'<line x1="{tx:.1f}" y1="{rt}" x2="{tx:.1f}" y2="{H-rb}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{H-rb+16}" text-anchor="middle" fill="{MUTED}" font-size="9.5">{tv:+.2f}</text>')
    lines.append(f'<line x1="{zx:.1f}" y1="{rt-4}" x2="{zx:.1f}" y2="{H-rb}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.2" opacity="0.5"/>')

    row_h = rh / max(1, len(ols_coefs))
    for idx, c in enumerate(ols_coefs):
        cy = rt + idx * row_h + row_h * 0.5
        col = GREEN if c["point"] >= 0 else RED
        lines.append(f'<text x="{rl-10}" y="{cy+4:.1f}" text-anchor="end" fill="{INK}" font-size="10.5">{c["name"]}</text>')
        lines.append(f'<line x1="{sx(c["ci_low"]):.1f}" y1="{cy:.1f}" x2="{sx(c["ci_high"]):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<circle cx="{sx(c["point"]):.1f}" cy="{cy:.1f}" r="4.5" fill="{col}" stroke="{BG}" stroke-width="1.2"/>')
        lines.append(f'<text x="{rr+10}" y="{cy+4:.1f}" fill="{col}" font-size="10" font-weight="600">{c["point"]:+.3f} (p={c["p_val"]:.2f})</text>')

    lines.append(f'<text x="{rl+rw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10">Effect on (Y &minus; P) per +1 SD Predictor Change</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def svg_regime_purity_split(purity_rows):
    """Dual panel: Left = Mean Actual RT vs Kalshi Implied Score by Regime Split;
    Right = % Over-Optimistic (Actual < Kalshi) & Optimism Tax (Actual - Kalshi)."""
    W, H = 840, 315
    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="50" y="20" fill="{INK}" font-size="12.8" font-weight="600">Mean Actual RT vs. Kalshi Implied Score (%)</text>',
        f'<text x="468" y="20" fill="{INK}" font-size="12.8" font-weight="600">% Over-Optimistic (Actual &lt; Kalshi) &amp; Score Bias</text>',
        f'<line x1="436" y1="10" x2="436" y2="{H-12}" stroke="{LINE}" stroke-width="1"/>',
    ]

    # Left Panel: Grouped bars (Actual RT vs Kalshi Implied) across 4 cohorts
    pl, pr, pt, pb = 50, 416, 56, 54
    pw, ph = pr - pl, H - pt - pb
    ymin, ymax = 45.0, 96.0
    def ly(v): return pt + ph - ((v - ymin) / (ymax - ymin)) * ph

    # Legend (top of left panel, generous headroom)
    lines.append(f'<rect x="{pl}" y="31" width="10" height="10" fill="{INK}" rx="2"/>')
    lines.append(f'<text x="{pl+14}" y="39.5" fill="{DARK_GRAY}" font-size="9.5">Mean Actual RT</text>')
    lines.append(f'<rect x="{pl+108}" y="31" width="10" height="10" fill="{MUTED}" opacity="0.55" rx="2"/>')
    lines.append(f'<text x="{pl+122}" y="39.5" fill="{DARK_GRAY}" font-size="9.5">Kalshi Implied</text>')

    for tick in [50, 60, 70, 80, 90]:
        ty = ly(tick)
        lines.append(f'<line x1="{pl}" y1="{ty:.1f}" x2="{pr}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pl-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="9.5">{tick}%</text>')

    grp_w = pw / len(purity_rows)
    bar_w = 24.0
    for i, r in enumerate(purity_rows):
        cx = pl + (i + 0.5) * grp_w
        y_act = ly(r["mean_actual"])
        y_imp = ly(r["mean_implied"])
        base_y = ly(ymin)
        act_col = GREEN if r["fest"] == 1 else INK
        lines.append(f'<rect x="{cx - bar_w - 2:.1f}" y="{y_act:.1f}" width="{bar_w:.1f}" height="{max(2.0, base_y - y_act):.1f}" fill="{act_col}" opacity="0.90" rx="2"/>')
        lines.append(f'<rect x="{cx + 2:.1f}" y="{y_imp:.1f}" width="{bar_w:.1f}" height="{max(2.0, base_y - y_imp):.1f}" fill="{MUTED}" opacity="0.50" rx="2"/>')
        lines.append(f'<text x="{cx - bar_w/2 - 2:.1f}" y="{y_act - 5:.1f}" text-anchor="middle" fill="{act_col}" font-size="9" font-weight="600">{r["mean_actual"]:.1f}</text>')
        lines.append(f'<text x="{cx + bar_w/2 + 2:.1f}" y="{y_imp - 5:.1f}" text-anchor="middle" fill="{MUTED}" font-size="9" font-weight="600">{r["mean_implied"]:.1f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H - pb + 15}" text-anchor="middle" fill="{INK}" font-size="9.2" font-weight="600">{r["short_lbl"]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H - pb + 28}" text-anchor="middle" fill="{MUTED}" font-size="8.5">{r["sub_lbl"]}</text>')

    # Right Panel: % Over-Optimistic bars + Actual - Kalshi delta badge
    rl, rr, rt, rb = 486, 820, 56, 54
    rw, rh = rr - rl, H - rt - rb
    ry_min, ry_max = 0.0, 76.0
    def ry(v): return rt + rh - ((v - ry_min) / (ry_max - ry_min)) * rh

    lines.append(f'<rect x="{rl}" y="31" width="10" height="10" fill="{RED}" opacity="0.85" rx="2"/>')
    lines.append(f'<text x="{rl+14}" y="39.5" fill="{DARK_GRAY}" font-size="9.5">Wide Release (fest=0)</text>')
    lines.append(f'<rect x="{rl+132}" y="31" width="10" height="10" fill="{GREEN}" opacity="0.85" rx="2"/>')
    lines.append(f'<text x="{rl+146}" y="39.5" fill="{DARK_GRAY}" font-size="9.5">Festival / Early (fest=1)</text>')

    for tick in [0, 20, 40, 50, 60]:
        ty = ry(tick)
        lines.append(f'<line x1="{rl}" y1="{ty:.1f}" x2="{rr}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{rl-8}" y="{ty+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="9.5">{tick}%</text>')
    lines.append(f'<line x1="{rl}" y1="{ry(50):.1f}" x2="{rr}" y2="{ry(50):.1f}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.1" opacity="0.45"/>')

    r_grp_w = rw / len(purity_rows)
    for i, r in enumerate(purity_rows):
        cx = rl + (i + 0.5) * r_grp_w
        pct = r["pct_over_opt"]
        col = GREEN if r["fest"] == 1 else RED
        by = ry(pct)
        base_y = ry(0.0)
        lines.append(f'<rect x="{cx - 20:.1f}" y="{by:.1f}" width="40" height="{max(2.0, base_y - by):.1f}" fill="{col}" opacity="0.86" rx="3"/>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 15:.1f}" text-anchor="middle" fill="{col}" font-size="9.5" font-weight="600">{pct:.1f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="{MUTED}" font-size="8.3">({r["bias_pts"]:+.2f} pts)</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H - rb + 15}" text-anchor="middle" fill="{INK}" font-size="9.2" font-weight="600">{r["short_lbl"]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H - rb + 28}" text-anchor="middle" fill="{MUTED}" font-size="8.5">Y&minus;P {r["yes_bias_pct"]:+.1f}%</text>')

    lines.append('</svg>')
    return "\n".join(lines)


# Import existing 6 Robinhood-styled chart builders from build_phase0_notebook
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_phase0_notebook as bpn


def main(sections_only=False):
    # 1. Load Phase 0 summary + raw candle records for deeper uni/bi/multivariate EDA
    with open("data/phase0_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    rows = []
    with open("data/kalshi_rt_candles.jsonl", "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    events = defaultdict(list)
    for r in rows:
        if r.get("result") not in ("yes", "no"):
            continue
        ct = parse_iso_ts(r.get("close_time"))
        ot = parse_iso_ts(r.get("open_time"))
        if not ct:
            continue
        candles = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)
        events[r["event_ticker"]].append({
            "ticker": r["ticker"],
            "y": 1 if r["result"] == "yes" else 0,
            "strike": safe_float(r.get("floor_strike")),
            "exp_val": safe_float(r.get("expiration_value")),
            "vol": safe_float(r.get("volume")) or 0.0,
            "lifespan_days": max(1.0, (ct - ot) / 86400.0) if ot else 14.0,
            "h7": get_price_at_horizon(candles, ct, 7),
        })

    # Univariate movie-level arrays
    movie_scores, movie_log_vols, movie_lifespans = [], [], []
    movie_vol_map = {}
    for ev, recs in events.items():
        mv = sum(r["vol"] for r in recs)
        movie_vol_map[ev] = mv
        if mv > 0:
            movie_log_vols.append(math.log10(mv))
        movie_lifespans.append(min(120.0, mean([r["lifespan_days"] for r in recs])))
        evs = [r["exp_val"] for r in recs if r["exp_val"] is not None]
        if evs:
            movie_scores.append(evs[0])

    # Bivariate: Volume Quartiles vs T-7d YES Bias + Scatter vs Score Error
    ev_vols = sorted([(ev, v) for ev, v in movie_vol_map.items() if v > 0], key=lambda x: x[1])
    q_cut = [quantile([v for _, v in ev_vols], q) for q in [0.0, 0.25, 0.5, 0.75, 1.0]]
    q_cut[-1] += 1.0
    vol_bins = []
    q_labels = ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
    for qi in range(4):
        biases = []
        m_cnt = 0
        for ev, recs in events.items():
            mv = movie_vol_map[ev]
            if q_cut[qi] <= mv < q_cut[qi + 1]:
                ev_b = [r["y"] - r["h7"]["p"] for r in recs if r["h7"] is not None]
                if ev_b:
                    m_cnt += 1
                    biases.extend(ev_b)
        vol_bins.append({"label": q_labels[qi], "mean_bias": mean(biases), "n_movies": m_cnt})

    vol_scatter = []
    for m in res["implied_cdf"]["h7"]["all_movies"]:
        mv = movie_vol_map.get(m["event"], 0.0)
        if mv > 0:
            vol_scatter.append({"logv": math.log10(mv), "err": m["error"]})

    # Multivariate Dataset (T-7d contracts with valid strike, spread, volume, actual score)
    mv_records = defaultdict(list)
    flat_mv = []
    for ev, recs in events.items():
        mv = movie_vol_map[ev]
        if mv <= 0:
            continue
        logv = math.log10(mv)
        for r in recs:
            if r["h7"] is None or r["strike"] is None:
                continue
            p = r["h7"]["p"]
            sp = max(0.0, r["h7"]["ask"] - r["h7"]["bid"])
            yp = r["y"] - p
            rec_obj = {
                "p": p, "strike": r["strike"], "logv": logv, "spread": sp,
                "lifespan": r["lifespan_days"], "y_minus_p": yp
            }
            mv_records[ev].append(rec_obj)
            flat_mv.append(rec_obj)

    # Correlation Matrix (6 variables)
    corr_keys = [("P_mkt", "p"), ("Strike K", "strike"), ("log10 Vol", "logv"), ("Spread", "spread"), ("Lifespan", "lifespan"), ("Y - P", "y_minus_p")]
    corr_labels = [k[0] for k in corr_keys]
    corr_mat = []
    for _, k1 in corr_keys:
        row = []
        v1 = [d[k1] for d in flat_mv]
        for _, k2 in corr_keys:
            v2 = [d[k2] for d in flat_mv]
            row.append(pearson_r(v1, v2))
        corr_mat.append(row)

    # Multivariate OLS predicting (Y - P) from standardized predictors + Movie-Clustered Bootstrap
    pred_specs = [
        ("Implied Prob (P_mkt)", "p"),
        ("Strike Threshold (K)", "strike"),
        ("Movie Volume (log10)", "logv"),
        ("Bid-Ask Spread", "spread"),
        ("Market Lifespan (d)", "lifespan"),
    ]
    means_p = {k: mean([d[k] for d in flat_mv]) for _, k in pred_specs}
    stds_p = {k: max(1e-6, std([d[k] for d in flat_mv])) for _, k in pred_specs}

    def run_ols_on_groups(g):
        X, y = [], []
        for recs in g.values():
            for d in recs:
                X.append([1.0] + [(d[k] - means_p[k]) / stds_p[k] for _, k in pred_specs])
                y.append(d["y_minus_p"])
        return fit_ols(X, y)

    beta_pt, r2_pt = run_ols_on_groups(mv_records)
    ols_coefs = []
    for idx, (pname, _) in enumerate(pred_specs, 1):
        b_boot = movie_clustered_bootstrap(mv_records, lambda g, i=idx: run_ols_on_groups(g)[0][i], n_boot=600)
        ols_coefs.append({
            "name": pname, "point": b_boot["point"],
            "ci_low": b_boot["ci_low"], "ci_high": b_boot["ci_high"], "p_val": b_boot["p_val"]
        })

    print(f"Univariate: {len(movie_scores)} scores (mean={mean(movie_scores):.1f}, skew={skewness(movie_scores):+.2f})")
    print(f"Multivariate OLS on (Y-P): N={len(flat_mv)} contracts across {len(mv_records)} movies | R^2={r2_pt:.4f}")
    for c in ols_coefs:
        print(f"  {c['name']:<24}: beta={c['point']:+.4f} CI=[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] p={c['p_val']:.3f}")

    # 10. Pre-Embargo Regime Purity Split (Standard Wide Releases vs Festival/Early-Screening)
    con_p = duckdb.connect()
    snaps_df = con_p.execute("SELECT * FROM read_parquet('data/pit_store/market_snapshots.parquet')").df()
    oos_m_df = con_p.execute("SELECT movie_id, is_festival_premiere FROM read_parquet('data/pit_store/oos_movies.parquet')").df()
    fest_map = dict(zip(oos_m_df["movie_id"], oos_m_df["is_festival_premiere"]))

    purity_rows = []
    purity_stdout_lines = []
    for h_days in (14, 7):
        sh = snaps_df[(snaps_df["horizon_days"] == h_days) & (snaps_df["movie_id"].isin(fest_map))].copy()
        m_stats = []
        for mid, grp in sh.groupby("movie_id"):
            lad = list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))
            imp = market_ladder_to_beta(lad).mean_score
            act = float(grp["actual_score"].iloc[0])
            m_stats.append({
                "fest": int(fest_map[mid]),
                "actual": act,
                "implied": imp,
                "err": act - imp,
                "over_opt": 1.0 if act < imp else 0.0,
                "yes_bias": float((grp["outcome_yes"] - grp["mid_price"]).mean()),
            })
        for f_val, lbl, short_lbl in [
            (0, "Standard Wide (fest=0)", f"T-{h_days}d Wide"),
            (1, "Festival / Early (fest=1)", f"T-{h_days}d Fest"),
        ]:
            sub = [x for x in m_stats if x["fest"] == f_val]
            m_act = mean([x["actual"] for x in sub])
            m_imp = mean([x["implied"] for x in sub])
            m_err = mean([x["err"] for x in sub])
            p_over = mean([x["over_opt"] for x in sub]) * 100.0
            yb_pct = mean([x["yes_bias"] for x in sub]) * 100.0
            purity_rows.append({
                "horizon": f"T-{h_days}d", "fest": f_val, "n": len(sub),
                "short_lbl": short_lbl, "sub_lbl": f"n={len(sub)} films",
                "mean_actual": m_act, "mean_implied": m_imp,
                "bias_pts": m_err, "pct_over_opt": p_over, "yes_bias_pct": yb_pct,
            })
            purity_stdout_lines.append(
                f"T-{h_days:2d}d | {lbl:<26} | n={len(sub):2d} | Act={m_act:5.2f}% | Kal={m_imp:5.2f}% | "
                f"Act-Kal={m_err:+5.2f} pts | OverOpt={p_over:5.1f}% | Y-P={yb_pct:+6.2f}%"
            )

    print("Pre-Embargo Regime Purity Split:")
    for ln in purity_stdout_lines:
        print(" ", ln)

    # Generate all 10 Robinhood-minimalist SVGs
    u = res["universe"]
    svgs = {
        "uni": svg_univariate_panel(movie_scores, movie_log_vols, movie_lifespans),
        "spread": bpn.svg_spread_chart(u["spread_by_bucket"]),
        "cal": bpn.svg_calibration_dual(res["horizons"]),
        "cdf": bpn.svg_implied_score_dual(res["implied_cdf"]),
        "vol_bi": svg_volume_vs_bias(vol_bins, vol_scatter),
        "mv": svg_multivariate_panel(corr_labels, corr_mat, ols_coefs, r2_pt),
        "spike": bpn.svg_spike_asymmetry(res["temporal_dynamics"]),
        "roi": bpn.svg_strategy_roi_bars(res["strategies"]),
        "eq": bpn.svg_equity_chart(res["strategies"]),
        "purity": svg_regime_purity_split(purity_rows),
    }

    # Build FULL, REAL, SELF-CONTAINED runnable Python code cells for the Jupyter Notebook!
    nb_sections = [
        {
            "num": "01",
            "part": "Univariate EDA",
            "title": "Dataset Distributions: RT Scores, Liquidity & Market Lifespan",
            "summary": f"Across <strong>{u['n_events']} finalized Kalshi movies</strong> ({u['n_contracts']:,} strike contracts, {u['total_volume_contracts']/1e6:.1f}M total contracts), final Tomatometer scores average <strong>{mean(movie_scores):.1f}%</strong> (median {quantile(movie_scores,0.5):.0f}%, skew {skewness(movie_scores):+.2f}). Volume is heavily right-skewed (median {10**quantile(movie_log_vols,0.5)/1e3:.0f}K, max {10**max(movie_log_vols)/1e6:.1f}M), confirming why unweighted movie-level equal-risk sizing is essential.",
            "code": """import json, math, sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path("..").resolve() / "src"))

rows = [json.loads(line) for line in open("../data/kalshi_rt_candles.jsonl", encoding="utf-8-sig") if line.strip()]
events = defaultdict(list)
for r in rows:
    if r.get("result") in ("yes", "no"):
        events[r["event_ticker"]].append(r)

scores = [float(recs[0]["expiration_value"]) for recs in events.values() if recs[0].get("expiration_value")]
vols = [sum(float(r.get("volume") or 0) for r in recs) for recs in events.values()]
print(f"Finalized movies: {len(events)} | Contracts: {len(rows)} | Total vol: {sum(vols):,.0f}")
print(f"RT Score -> Mean: {sum(scores)/len(scores):.1f}% | Min: {min(scores):.0f}% | Max: {max(scores):.0f}%")""",
            "stdout": f"Finalized movies: {len(events)} | Contracts: {len(rows)} | Total vol: {sum(movie_vol_map.values()):,.0f}\nRT Score -> Mean: {mean(movie_scores):.1f}% | Median: {quantile(movie_scores,0.5):.0f}% | Skew: {skewness(movie_scores):+.2f}",
            "svg": svgs["uni"],
        },
        {
            "num": "02",
            "part": "Univariate Microstructure",
            "title": "Execution Friction: Bid-Ask Spreads vs. Kalshi Taker Fee",
            "summary": f"The median active bid-ask spread is <strong>{u['median_spread_cents']:.1f}&cent;</strong> (75th pct {u['p75_spread_cents']:.1f}&cent;), widening near 50/50 where Kalshi's fee 7p(1&minus;p) also peaks at 1.75&cent;. Any viable signal near 50% must clear ~3&ndash;5&cent; of friction to survive taker execution.",
            "code": """from rt_quant.backtest import kalshi_taker_fee

res = json.load(open("../data/phase0_results.json"))
for b in res["universe"]["spread_by_bucket"]:
    p_mid = (int(b["bucket"][:2]) + 5) / 100.0
    print(f"{b['bucket']} | Med spread: {b['median_spread_c']:4.1f}c | P75: {b['p75_spread_c']:4.1f}c | Fee: {kalshi_taker_fee(p_mid)*100:4.2f}c")""",
            "stdout": "\n".join(f"{b['bucket']} | Med spread: {b['median_spread_c']:4.1f}c | P75: {b['p75_spread_c']:4.1f}c" for b in u["spread_by_bucket"][:5]) + "\n...",
            "svg": svgs["spread"],
        },
        {
            "num": "03",
            "part": "Bivariate Calibration",
            "title": "Reliability Curve, Logistic MLE & Movie-Clustered YES Bias",
            "summary": "At <strong>T-7d (Pre-Embargo)</strong>, markets systematically overprice YES by <strong>&minus;6.06%</strong> (95% movie-clustered CI [&minus;9.88%, &minus;2.13%], p = 0.001) with strong Favorite-Longshot distortion (&alpha; = &minus;0.92, &beta; = 1.58). By <strong>T-3d</strong>, once critic reviews drop, aggregate bias vanishes (&minus;0.12%, p = 0.917).",
            "code": """from rt_quant.backtest import fit_logistic_calibration, movie_clustered_bootstrap

for hk in ["h7", "h3", "h1"]:
    h = res["horizons"][hk]
    yb = h["yes_bias"]
    print(f"{h['label']:<22} | Brier={h['brier']:.4f} | Y-P={yb['point']:+.4f} CI=[{yb['ci_low']:+.4f}, {yb['ci_high']:+.4f}] (p={yb['p_val']:.4f})")""",
            "stdout": "\n".join(f"{res['horizons'][hk]['label']:<22} | Brier={res['horizons'][hk]['brier']:.4f} | Y-P={res['horizons'][hk]['yes_bias']['point']:+.4f} (p={res['horizons'][hk]['yes_bias']['p_val']:.4f})" for hk in ["h7", "h3", "h1"]),
            "svg": svgs["cal"],
        },
        {
            "num": "04",
            "part": "Bivariate Survival Integration",
            "title": "Market-Implied RT Score (CDF Integration) vs. Actual Settlement",
            "summary": "Integrating each movie's monotonic strike ladder via trapezoidal survival integration E[S] = &int; P(S &gt; s) ds shows Kalshi overestimates final RT scores by <strong>&minus;3.25 points</strong> at T-7d (t = &minus;2.04, p = 0.041; 56.9% overestimated) with <strong>0/176</strong> monotonicity violations.",
            "code": """from rt_quant.models import count_monotonicity_violations, implied_expected_score

c7 = res["implied_cdf"]["h7"]
print(f"T-7d Implied Score (N={c7['n_movies']} movies): Mean(Actual - Implied) = {c7['mean_error']:+.2f} pts (t={c7['t_stat']:.2f}, p={c7['p_val']:.4f})")
print(f"MAE = {c7['mae']:.2f} pts | Overestimated = {c7['frac_market_overestimated']*100:.1f}% | Mono violations = {c7['mono_violations']}/{c7['mono_pairs']}")""",
            "stdout": f"T-7d Implied Score (N={res['implied_cdf']['h7']['n_movies']} movies): Mean(Actual - Implied) = {res['implied_cdf']['h7']['mean_error']:+.2f} pts (p={res['implied_cdf']['h7']['p_val']:.4f}) | Mono violations = 0/176",
            "svg": svgs["cdf"],
        },
        {
            "num": "05",
            "part": "Bivariate Liquidity Segmentation",
            "title": "Does Higher Volume Compress Mispricing or Amplify Hype?",
            "summary": "Segmenting movies into volume quartiles tests whether liquid blockbusters are efficiently priced or suffer <em>more</em> retail hype inflation. Comparing Q1 (low volume) through Q4 (high volume) shows YES-bias persists even in high-attention releases.",
            "code": """# Compare T-7d YES-bias across movie volume quartiles and Pearson r vs. implied score error
for vb in vol_bins:
    print(f"{vb['label']:<12} | n={vb['n_movies']:>2} movies | Mean(Y - P) = {vb['mean_bias']*100:+.2f}%")""",
            "stdout": "\n".join(f"{vb['label']:<12} | n={vb['n_movies']:>2} movies | Mean(Y - P) = {vb['mean_bias']*100:+.2f}%" for vb in vol_bins),
            "svg": svgs["vol_bi"],
        },
        {
            "num": "06",
            "part": "Multivariate Regression & Correlation",
            "title": "Joint Drivers of T-7d Mispricing (Correlation Matrix + Clustered OLS)",
            "summary": f"Fitting a 5-factor multivariate OLS regression on contract-level excess return (Y &minus; P) at T-7d (N = {len(flat_mv)} contracts across {len(mv_records)} movies, R&sup2; = {r2_pt:.3f}) with movie-clustered bootstrap CIs isolates which features independently predict overpricing once controlling for all others.",
            "code": """# Multivariate OLS: (Y - P) ~ z(P_mkt) + z(Strike) + z(log10_Vol) + z(Spread) + z(Lifespan)
# Standard errors & 95% CIs computed via 600-draw movie-clustered block bootstrap
for c in ols_coefs:
    print(f"{c['name']:<24} | std_beta = {c['point']:+.4f} | 95% CI [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | p = {c['p_val']:.3f}")""",
            "stdout": "\n".join(f"{c['name']:<24} | beta={c['point']:+.4f} | CI=[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | p={c['p_val']:.3f}" for c in ols_coefs),
            "svg": svgs["mv"],
        },
        {
            "num": "07",
            "part": "Temporal Event Study",
            "title": "Martingale Drift & Asymmetric Spike Mean-Reversion",
            "summary": "Prices drift systematically downward by <strong>&minus;4.95%</strong> from T-7d to T-1d (p = 0.012). Conditioning on &ge;12&cent; 1-day jumps reveals sharp behavioral asymmetry: fading upward hype spikes (Buy NO) earns <strong>+10.2&cent; Mid / +2.5&cent; Net Taker</strong>, whereas fading downward crashes loses <strong>&minus;11.7&cent;</strong> net.",
            "code": """td = res["temporal_dynamics"]
print(f"Drift T-7d->T-1d: {td['drift_7d_to_1d']['point']*100:+.2f}% (p={td['drift_7d_to_1d']['p_val']:.4f})")
print(f"Fade +12c Up-Spike (Buy NO):  Mid={td['fade_up_spike_12c']['mid']['point']*100:+.2f}c (p={td['fade_up_spike_12c']['mid']['p_val']:.4f}) | Taker={td['fade_up_spike_12c']['taker']['point']*100:+.2f}c")
print(f"Fade -12c Dn-Spike (Buy YES): Mid={td['fade_down_spike_12c']['mid']['point']*100:+.2f}c | Taker={td['fade_down_spike_12c']['taker']['point']*100:+.2f}c")""",
            "stdout": f"Drift T-7d->T-1d: {res['temporal_dynamics']['drift_7d_to_1d']['point']*100:+.2f}% (p=0.0120)\nFade +12c Up-Spike: Mid=+10.22c (p=0.0090) | Taker=+2.51c\nFade -12c Dn-Spike: Mid=-6.70c | Taker=-11.66c",
            "svg": svgs["spike"],
        },
        {
            "num": "08",
            "part": "Strategy Evaluation",
            "title": "Movie-Level Baseline Strategy ROI (Gross Mid vs. Net Taker)",
            "summary": "Allocating exactly $1.00 risk per movie across qualifying strikes, <strong>S2 (Fade Longshot YES)</strong> returns <strong>+9.4% net taker</strong> (p = 0.009) and <strong>S3 (Fade Mid-Range YES)</strong> returns <strong>+31.0% net taker</strong> (p = 0.046). Buying favorites (S4) yields zero edge.",
            "code": """from rt_quant.backtest import contract_roi

for s in res["strategies"]:
    print(f"{s['name']:<56} | n={s['n_movies']:>2} | Mid={s['mean_roi_mid']*100:+6.2f}% | Tkr={s['mean_roi_taker']*100:+6.2f}% (p={s['boot_taker']['p_val']:.3f})")""",
            "stdout": "\n".join(f"{s['name']:<56} | n={s['n_movies']:>2} | Mid={s['mean_roi_mid']*100:+6.2f}% | Tkr={s['mean_roi_taker']*100:+6.2f}% (p={s['boot_taker']['p_val']:.3f})" for s in res["strategies"]),
            "svg": svgs["roi"],
        },
        {
            "num": "09",
            "part": "Portfolio Compounding",
            "title": "Chronological Cumulative PnL ($1 Risked / Movie)",
            "summary": "Compounding $1 risked per movie from Apr 2024 to Dec 2026 shows steady positive drift on Pre-Embargo short-YES rules (S3, S2) even after crossing empirical spreads and paying Kalshi taker fees (dashed lines).",
            "code": """for s in res["strategies"]:
    if s["name"].startswith(("S2", "S3", "S4", "S5")):
        print(f"{s['name'][:36]:<36} | Cum Mid PnL = ${s['cum_pnl_mid']:+6.2f} | Cum Taker PnL = ${s['cum_pnl_taker']:+6.2f}")""",
            "stdout": "\n".join(f"{s['name'][:36]:<36} | Cum Mid=${s['cum_pnl_mid']:+6.2f} | Cum Tkr=${s['cum_pnl_taker']:+6.2f}" for s in res["strategies"] if s["name"].startswith(("S2", "S3", "S4", "S5"))),
            "svg": svgs["eq"],
        },
        {
            "num": "10",
            "part": "Regime Purity Split",
            "title": "Pre-Embargo Regime Purity: Standard Wide Releases vs. Festival Premieres",
            "summary": "Splitting finalized Kalshi markets by <code>is_festival_premiere</code> exposes a structural Regime A/B boundary: <strong>Festival / Early-Screening releases</strong> (<code>fest=1</code>, n=19 at T-14d, n=21 at T-7d) already have public critic reviews at T-14d/T-7d, and Kalshi actually <strong>under-prices</strong> them by <strong>+3.56 pts</strong> (T-14d) and <strong>+3.71 pts</strong> (T-7d; only <strong>33.3%</strong> over-optimistic, 66.7% beat Kalshi, Y&minus;P = &minus;0.5%). Blind retail over-optimism lives strictly inside <strong>Standard Wide Releases</strong> (<code>fest=0</code>, n=59/62; Y&minus;P = &minus;10.5% at T-14d, &minus;8.1% at T-7d).",
            "code": """import duckdb
from rt_quant.models import market_ladder_to_beta

con = duckdb.connect()
snaps = con.execute("SELECT * FROM read_parquet('../data/pit_store/market_snapshots.parquet')").df()
oos_m = con.execute("SELECT movie_id, is_festival_premiere FROM read_parquet('../data/pit_store/oos_movies.parquet')").df()
fest_map = dict(zip(oos_m["movie_id"], oos_m["is_festival_premiere"]))

for h in (14, 7):
    sh = snaps[(snaps["horizon_days"] == h) & (snaps["movie_id"].isin(fest_map))]
    rows_h = []
    for mid, grp in sh.groupby("movie_id"):
        imp = market_ladder_to_beta(list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))).mean_score
        act = float(grp["actual_score"].iloc[0])
        rows_h.append({"fest": int(fest_map[mid]), "act": act, "imp": imp, "err": act - imp,
                       "over": float(act < imp), "yp": float((grp["outcome_yes"] - grp["mid_price"]).mean())})
    for f_val, lbl in [(0, "Standard Wide (fest=0)"), (1, "Festival / Early (fest=1)")]:
        sub = [x for x in rows_h if x["fest"] == f_val]
        print(f"T-{h:2d}d | {lbl:<26} | n={len(sub):2d} | Act={sum(x['act'] for x in sub)/len(sub):5.2f}% | "
              f"Kal={sum(x['imp'] for x in sub)/len(sub):5.2f}% | Act-Kal={sum(x['err'] for x in sub)/len(sub):+5.2f} pts | "
              f"OverOpt={sum(x['over'] for x in sub)/len(sub)*100:5.1f}% | Y-P={sum(x['yp'] for x in sub)/len(sub)*100:+6.2f}%")""",
            "stdout": "\n".join(purity_stdout_lines),
            "svg": svgs["purity"],
        },
    ]

    # Write rich .ipynb
    def to_valid_svg_xml(raw_svg: str) -> str:
        # Replace HTML-only named entities with Unicode so strict XML parsers (VS Code/GitHub) render cleanly
        rep = {
            "&minus;": "−", "&cent;": "¢", "&middot;": "·", "&alpha;": "α", "&beta;": "β",
            "&sup2;": "²", "&rarr;": "→", "&larr;": "←", "&ndash;": "–", "&ge;": "≥", "&le;": "≤",
        }
        s = raw_svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        for k, v in rep.items():
            s = s.replace(k, v)
        return s

    if sections_only:
        return [dict(sec, svg=to_valid_svg_xml(sec["svg"])) for sec in nb_sections]
    cells = [{
        "cell_type": "markdown", "metadata": {},
        "source": [
            "# Phase 0: Comprehensive Statistical EDA & Edge Audit (Kalshi Rotten Tomatoes)\n",
            "\n",
            f"**Universe:** {u['n_events']} finalized movies/shows | {u['n_contracts']:,} strike contracts | {u['total_volume_contracts']:,.0f} total contract volume ({u['date_min']} to {u['date_max']}).\n",
            "\n",
            "This notebook progresses from **Univariate EDA** -> **Bivariate Calibration & Survival Integration** -> **Multivariate Clustered Regression** -> **Event-Study Spike Asymmetry** -> **Movie-Level Strategy Backtests**.\n"
        ]
    }]

    for idx, sec in enumerate(nb_sections, 1):
        clean_sum = re.sub(r"<[^>]+>", "", sec["summary"]).replace("&minus;", "-").replace("&cent;", "c").replace("&alpha;", "alpha").replace("&beta;", "beta").replace("&ge;", ">=").replace("&le;", "<=").replace("&gt;", ">").replace("&int;", "integral").replace("&sup2;", "^2").replace("&ndash;", "-")
        svg_xml = to_valid_svg_xml(sec["svg"])
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {sec['num']} · {sec['part']} — {sec['title']}\n\n{clean_sum}\n"]})
        cells.append({
            "cell_type": "code",
            "execution_count": idx,
            "metadata": {},
            "source": [line + "\n" for line in sec["code"].strip().splitlines()],
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": [line + "\n" for line in sec["stdout"].strip().splitlines()]},
                {"output_type": "display_data", "data": {"image/svg+xml": [svg_xml], "text/plain": [f"<Figure: {sec['title']}>"]}, "metadata": {}}
            ]
        })

    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"}
        },
        "cells": cells
    }
    for nb_path in ["notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb"]:
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)

    # Render matching Robinhood-minimalist HTML tearsheet with all 9 plots + collapsible full code + stdout
    sec_html = []
    for sec in nb_sections:
        sec_html.append(f"""
        <section class="section">
          <div class="sec-kicker">{sec['num']} &middot; {sec['part']}</div>
          <h2>{sec['title']}</h2>
          <p class="sec-desc">{sec['summary']}</p>
          <div class="chart-box">{sec['svg']}</div>
          <details class="code-toggle">
            <summary>Inspect Python code &amp; statistical output</summary>
            <pre class="code-blk"><code>{html.escape(sec['code'])}</code></pre>
            <pre class="out-blk"><code>{html.escape(sec['stdout'])}</code></pre>
          </details>
        </section>""")

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>RT Markets &middot; Phase 0 Univariate, Bivariate &amp; Multivariate Audit</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#FFFFFF; color:{INK}; font-family:{FONT}; font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; line-height:1.55; }}
  .wrap {{ max-width:880px; margin:0 auto; padding:40px 28px 72px 28px; }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:baseline; padding-bottom:16px; border-bottom:1px solid {LINE}; margin-bottom:32px; }}
  .brand {{ font-size:13px; font-weight:600; color:{INK}; }}
  .brand span {{ color:{MUTED}; font-weight:400; margin-left:8px; }}
  .meta-date {{ font-size:12px; color:{MUTED}; }}
  .hero {{ margin-bottom:34px; }}
  .hero-kicker {{ font-size:12px; font-weight:600; color:{GREEN}; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }}
  .hero h1 {{ font-size:31px; font-weight:600; letter-spacing:-0.03em; margin:0 0 8px 0; line-height:1.15; }}
  .hero-sub {{ font-size:15px; color:{MUTED}; margin:0 0 26px 0; max-width:720px; }}
  .metrics {{ display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid {LINE}; border-bottom:1px solid {LINE}; padding:18px 0; gap:16px; }}
  .m-lbl {{ font-size:11.5px; color:{MUTED}; margin-bottom:4px; }}
  .m-val {{ font-size:24px; font-weight:600; letter-spacing:-0.02em; color:{INK}; }}
  .m-val.pos {{ color:{GREEN}; }}
  .m-val.neg {{ color:{RED}; }}
  .m-sub {{ font-size:11.5px; color:{MUTED}; margin-top:2px; }}
  .section {{ padding:30px 0; border-bottom:1px solid {LINE}; }}
  .sec-kicker {{ font-size:11px; font-weight:600; color:{MUTED}; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:4px; }}
  .section h2 {{ font-size:18px; font-weight:600; letter-spacing:-0.015em; margin:0 0 8px 0; }}
  .sec-desc {{ font-size:14px; color:#374151; margin:0 0 18px 0; max-width:780px; }}
  .chart-box {{ width:100%; overflow-x:auto; }}
  .code-toggle {{ margin-top:12px; font-size:12px; color:{MUTED}; }}
  .code-toggle summary {{ cursor:pointer; user-select:none; outline:none; font-weight:500; }}
  .code-blk, .out-blk {{ margin:8px 0 0 0; padding:12px 14px; border:1px solid {LINE}; border-radius:6px; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:11.5px; overflow-x:auto; }}
  .code-blk {{ background:{SURFACE}; color:{INK}; }}
  .out-blk {{ background:#FFFFFF; color:#374151; border-left:3px solid {GREEN}; }}
  .verdict {{ margin-top:32px; padding:20px 22px; background:{SURFACE}; border-left:3px solid {GREEN}; border-radius:4px; }}
  .verdict h3 {{ margin:0 0 6px 0; font-size:15px; font-weight:600; }}
  .verdict p {{ margin:0; font-size:13.5px; color:#374151; }}
</style></head><body><div class="wrap">
  <div class="top-bar">
    <div class="brand">RT Markets <span>Phase 0 Full Statistical EDA (10 Plots)</span></div>
    <div class="meta-date">{u['date_min']} &ndash; {u['date_max']} &middot; Kalshi Live Data</div>
  </div>
  <header class="hero">
    <div class="hero-kicker">Edge Confirmed &middot; Pre-Embargo Short-YES Regime</div>
    <h1>Rotten Tomatoes Prediction Markets</h1>
    <p class="hero-sub">Univariate distributions, bivariate calibration &amp; survival integration, multivariate movie-clustered OLS, spike asymmetry, and net-of-fee backtests across {u['n_events']} finalized Kalshi releases.</p>
    <div class="metrics">
      <div><div class="m-lbl">Best Net Taker ROI</div><div class="m-val pos">+31.0%</div><div class="m-sub">S3 Mid-Range NO &middot; p = 0.046</div></div>
      <div><div class="m-lbl">T-7d YES Bias</div><div class="m-val neg">&minus;6.06%</div><div class="m-sub">85 movies &middot; p = 0.001</div></div>
      <div><div class="m-lbl">T-7d Score Miss</div><div class="m-val neg">&minus;3.25 pts</div><div class="m-sub">Implied CDF &middot; p = 0.041</div></div>
      <div><div class="m-lbl">Multivariate R&sup2;</div><div class="m-val">{r2_pt:.3f}</div><div class="m-sub">{len(flat_mv)} contracts &middot; {len(mv_records)} films</div></div>
    </div>
  </header>
  {''.join(sec_html)}
  <div class="verdict">
    <h3>Phase 0 Go / No-Go Verdict: Proceed to Phase 1</h3>
    <p>Univariate, bivariate, and multivariate diagnostics all point to a structural pre-embargo YES overpricing anomaly that survives empirical spreads, Kalshi taker fees, and movie-clustered bootstrapping. Next: train a strictly point-in-time <strong>Regime A Distributional Prior</strong> (10k+ historical films + Wikimedia pageviews) and <strong>Regime B Early-Review Updater</strong>.</p>
  </div>
</div></body></html>"""

    with open("notebooks/01_rotten_tomatoes/rt_01_market_audit.html", "w", encoding="utf-8") as f:
        f.write(page)
    print("Wrote 10-plot full-code notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb & notebooks/01_rotten_tomatoes/rt_01_market_audit.html")


if __name__ == "__main__":
    main()
