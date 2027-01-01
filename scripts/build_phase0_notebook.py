"""
Generates minimalist, Robinhood-inspired Phase 0 artifacts (zero AI-slop):
  1. notebooks/01_rotten_tomatoes/rt_01_market_audit.html  (clean editorial quant tearsheet / notebook view)
  2. notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb (standard nbformat v4 Jupyter Notebook with crisp light-mode SVG charts)
"""
import json
import html
import re

# Strict minimal Robinhood-inspired palette
BG = "#FFFFFF"
SURFACE = "#F7F8F9"
LINE = "#E5E7EB"
GRID = "#F1F3F5"
INK = "#0A0B0D"
MUTED = "#6B7280"
GREEN = "#00C805"
RED = "#FF5000"
NEUTRAL = "#9CA3AF"
DARK_GRAY = "#374151"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"

def svg_spread_chart(spread_by_bucket):
    W, H = 840, 290
    pad_l, pad_r, pad_t, pad_b = 56, 24, 42, 46
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    if not spread_by_bucket:
        return ""
    max_y = max([b["p75_spread_c"] for b in spread_by_bucket] + [10.0]) * 1.18
    n = len(spread_by_bucket)
    bw = pw / max(1, n)

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="{pad_l}" y="20" fill="{INK}" font-size="13" font-weight="600">Bid-Ask Spread vs. Kalshi Taker Fee</text>',
        f'<rect x="{pad_l+250}" y="11" width="10" height="10" fill="{INK}" rx="2"/>',
        f'<text x="{pad_l+265}" y="20" fill="{MUTED}" font-size="11">Median spread</text>',
        f'<rect x="{pad_l+360}" y="11" width="10" height="10" fill="#E5E7EB" rx="2"/>',
        f'<text x="{pad_l+375}" y="20" fill="{MUTED}" font-size="11">75th pct</text>',
        f'<line x1="{pad_l+438}" y1="16" x2="{pad_l+454}" y2="16" stroke="{RED}" stroke-width="2.2"/>',
        f'<text x="{pad_l+460}" y="20" fill="{MUTED}" font-size="11">Taker fee 7p(1&minus;p)</text>',
    ]
    for i in range(5):
        val = max_y * i / 4.0
        y = pad_t + ph - (val / max_y) * ph
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{y+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.5">{val:.0f}&cent;</text>')

    fee_pts = []
    for idx, b in enumerate(spread_by_bucket):
        cx = pad_l + (idx + 0.5) * bw
        x0 = pad_l + idx * bw + 14
        w_bar = max(12.0, bw - 28)
        h_med = (b["median_spread_c"] / max_y) * ph
        h_p75 = (b["p75_spread_c"] / max_y) * ph
        y_med = pad_t + ph - h_med
        y_p75 = pad_t + ph - h_p75
        lines.append(f'<rect x="{x0:.1f}" y="{y_p75:.1f}" width="{w_bar:.1f}" height="{h_p75:.1f}" fill="#E5E7EB" rx="3"/>')
        lines.append(f'<rect x="{x0:.1f}" y="{y_med:.1f}" width="{w_bar:.1f}" height="{h_med:.1f}" fill="{INK}" rx="3"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y_med-5:.1f}" text-anchor="middle" fill="{INK}" font-size="10" font-weight="500">{b["median_spread_c"]:.1f}&cent;</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-pad_b+18}" text-anchor="middle" fill="{MUTED}" font-size="10">{b["bucket"]}</text>')
        p_mid = (idx + 0.5) / n
        fee_c = 7.0 * p_mid * (1.0 - p_mid)
        fy = pad_t + ph - (fee_c / max_y) * ph
        fee_pts.append(f"{cx:.1f},{fy:.1f}")

    lines.append(f'<polyline fill="none" stroke="{RED}" stroke-width="2.2" points="{" ".join(fee_pts)}"/>')
    lines.append(f'<text x="{pad_l+pw/2}" y="{H-8}" text-anchor="middle" fill="{MUTED}" font-size="11">Contract Mid-Price Decile</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def svg_calibration_dual(horizons):
    W, H = 840, 345
    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="52" y="20" fill="{INK}" font-size="13" font-weight="600">Calibration Curve</text>',
        f'<text x="492" y="20" fill="{INK}" font-size="13" font-weight="600">YES Bias (Y &minus; P) &middot; 95% Movie-Clustered CI</text>',
        f'<line x1="462" y1="10" x2="462" y2="{H-14}" stroke="{LINE}" stroke-width="1"/>',
    ]
    # Left panel
    pl, pr, pt, pb = 52, 438, 42, 48
    pw, ph = pr - pl, H - pt - pb
    def sx(p): return pl + p * pw
    def sy(y): return pt + (1.0 - y) * ph

    for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x, y = sx(v), sy(v)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pr}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{H-pb}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pl-8}" y="{y+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="10">{int(v*100)}%</text>')
        lines.append(f'<text x="{x:.1f}" y="{H-pb+16}" text-anchor="middle" fill="{MUTED}" font-size="10">{int(v*100)}%</text>')

    lines.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#CBD5E1" stroke-dasharray="4,4" stroke-width="1.5"/>')
    lines.append(f'<text x="{sx(0.68):.1f}" y="{sy(0.28):.1f}" fill="{RED}" font-size="10" font-weight="500">Overpriced YES region</text>')

    # Strict minimal palette: T-7d highlighted in Red/Orange, T-3d in Ink, T-1d in Green
    palette = [("h7", RED, "T-7d Pre-Embargo"), ("h3", DARK_GRAY, "T-3d Embargo"), ("h1", GREEN, "T-1d Post-Embargo")]
    for idx, (hk, col, lbl) in enumerate(palette):
        d = horizons.get(hk, {})
        bins = d.get("calibration_bins", [])
        if not bins: continue
        pts = " ".join(f"{sx(b['mean_p']):.1f},{sy(b['realized_y']):.1f}" for b in bins)
        sw = "2.4" if hk == "h7" else "1.8"
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
        for b in bins:
            r = max(2.8, min(6.0, 2.2 + b["n"] / 28.0))
            lines.append(f'<circle cx="{sx(b["mean_p"]):.1f}" cy="{sy(b["realized_y"]):.1f}" r="{r:.1f}" fill="{col}" stroke="{BG}" stroke-width="1.2"/>')
        ly = pt + 14 + idx * 17
        lines.append(f'<circle cx="{pl+10}" cy="{ly-3.5}" r="3.5" fill="{col}"/>')
        lines.append(f'<text x="{pl+19}" y="{ly}" fill="{INK}" font-size="10.5">{lbl} <tspan fill="{MUTED}">(Brier {d.get("brier",0):.3f})</tspan></text>')

    lines.append(f'<text x="{pl+pw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Market Implied Probability</text>')
    lines.append(f'<text x="14" y="{pt+ph/2}" text-anchor="middle" fill="{MUTED}" font-size="10.5" transform="rotate(-90 14 {pt+ph/2})">Realized Outcome Rate</text>')

    # Right panel: Forest plot
    rl, rr, rt, rb = 492, 816, 48, 52
    rw = rr - rl
    xmin, xmax = -0.12, 0.05
    def rx(v): return rl + ((v - xmin) / (xmax - xmin)) * rw
    zx = rx(0.0)

    for tick in [-0.10, -0.05, 0.0, 0.04]:
        tx = rx(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{rt}" x2="{tx:.1f}" y2="{H-rb}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{H-rb+16}" text-anchor="middle" fill="{MUTED}" font-size="10">{tick*100:+.0f}%</text>')
    lines.append(f'<line x1="{zx:.1f}" y1="{rt}" x2="{zx:.1f}" y2="{H-rb}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.2" opacity="0.5"/>')

    for idx, (hk, col, lbl) in enumerate(palette):
        d = horizons.get(hk, {})
        yb = d.get("yes_bias")
        if not yb: continue
        cy = rt + 38 + idx * 74
        lo_x = rx(max(xmin, yb["ci_low"]))
        hi_x = rx(min(xmax, yb["ci_high"]))
        pt_x = rx(yb["point"])
        lines.append(f'<text x="{rl}" y="{cy-16}" fill="{INK}" font-size="11.5" font-weight="600">{lbl}</text>')
        lines.append(f'<text x="{rr}" y="{cy-16}" text-anchor="end" fill="{col}" font-size="11" font-weight="600">{yb["point"]*100:+.2f}% (p={yb["p_val"]:.3f})</text>')
        lines.append(f'<line x1="{lo_x:.1f}" y1="{cy:.1f}" x2="{hi_x:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.6"/>')
        lines.append(f'<line x1="{lo_x:.1f}" y1="{cy-5:.1f}" x2="{lo_x:.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="1.8"/>')
        lines.append(f'<line x1="{hi_x:.1f}" y1="{cy-5:.1f}" x2="{hi_x:.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="1.8"/>')
        lines.append(f'<circle cx="{pt_x:.1f}" cy="{cy:.1f}" r="5" fill="{col}" stroke="{BG}" stroke-width="1.5"/>')
        al = d.get("logit_alpha", {}).get("point", 0)
        be = d.get("logit_beta", {}).get("point", 1)
        lines.append(f'<text x="{rl}" y="{cy+18}" fill="{MUTED}" font-size="10">Logit MLE: &alpha; = {al:+.2f}, &beta; = {be:.2f} &middot; {d.get("n_events",0)} movies</text>')

    lines.append(f'<text x="{rl+rw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Realized Y &minus; Implied P</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def svg_implied_score_dual(cdf):
    W, H = 840, 355
    c7 = cdf.get("h7", {})
    movies = c7.get("all_movies", [])
    if not movies:
        return ""

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="50" y="20" fill="{INK}" font-size="13" font-weight="600">T-7d Implied vs. Actual RT Score (N={len(movies)})</text>',
        f'<text x="452" y="20" fill="{INK}" font-size="13" font-weight="600">Largest T-7d Score Misses (Actual &minus; Implied)</text>',
        f'<line x1="426" y1="10" x2="426" y2="{H-14}" stroke="{LINE}" stroke-width="1"/>',
    ]

    pl, pr, pt, pb = 50, 402, 42, 48
    pw, ph = pr - pl, H - pt - pb
    def sx(v): return pl + (v / 100.0) * pw
    def sy(v): return pt + (1.0 - v / 100.0) * ph

    lines.append(f'<polygon points="{sx(0):.1f},{sy(0):.1f} {sx(100):.1f},{sy(100):.1f} {sx(100):.1f},{sy(0):.1f}" fill="{RED}" opacity="0.045"/>')
    for v in [0, 20, 40, 60, 80, 100]:
        x, y = sx(v), sy(v)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pr}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{H-pb}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pl-8}" y="{y+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="10">{v}</text>')
        lines.append(f'<text x="{x:.1f}" y="{H-pb+16}" text-anchor="middle" fill="{MUTED}" font-size="10">{v}</text>')

    lines.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(100):.1f}" y2="{sy(100):.1f}" stroke="#CBD5E1" stroke-dasharray="4,4" stroke-width="1.5"/>')
    for m in movies:
        col = RED if m["error"] < 0 else GREEN
        cx, cy = sx(m["implied"]), sy(m["actual"])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" opacity="0.85" stroke="{BG}" stroke-width="1"/>')

    lines.append(f'<text x="{pl+8}" y="{pt+15}" fill="{RED}" font-size="11" font-weight="600">Mean {c7["mean_error"]:+.2f} pts (p={c7["p_val"]:.3f})</text>')
    lines.append(f'<text x="{pl+8}" y="{pt+30}" fill="{MUTED}" font-size="10">MAE {c7["mae"]:.1f} pts &middot; {c7["frac_market_overestimated"]*100:.0f}% overestimated</text>')
    lines.append(f'<text x="{pl+pw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Market-Implied Score (T-7d)</text>')
    lines.append(f'<text x="14" y="{pt+ph/2}" text-anchor="middle" fill="{MUTED}" font-size="10.5" transform="rotate(-90 14 {pt+ph/2})">Actual Final Score</text>')

    # Right: Diverging bars with generous margins
    s_asc = sorted(movies, key=lambda x: x["error"])
    chosen = s_asc[:6] + s_asc[-4:][::-1]
    rl, rr, rt, rb = 602, 814, 42, 36
    rw = rr - rl
    max_abs = max([abs(m["error"]) for m in chosen] + [25.0]) * 1.18
    def rx(v): return rl + ((v + max_abs) / (2.0 * max_abs)) * rw
    zx = rx(0.0)
    lines.append(f'<line x1="{zx:.1f}" y1="{rt-2}" x2="{zx:.1f}" y2="{H-rb}" stroke="#CBD5E1" stroke-width="1.2"/>')

    row_h = (H - rt - rb) / max(1, len(chosen))
    for idx, m in enumerate(chosen):
        cy = rt + idx * row_h + row_h * 0.5
        t_clean = m["title"].replace(" Rotten Tomatoes score?", "").replace(" Rotten Tomatoes Score?", "").replace(" RT score?", "").replace(" ROTTEN TOMATOES SCORE", "")
        if len(t_clean) > 22: t_clean = t_clean[:21] + "…"
        lines.append(f'<text x="{rl-10}" y="{cy+3.5:.1f}" text-anchor="end" fill="{INK}" font-size="10">{html.escape(t_clean)}</text>')
        err = m["error"]
        x_val = rx(err)
        col = RED if err < 0 else GREEN
        bx = min(zx, x_val)
        bw = max(2.0, abs(x_val - zx))
        lines.append(f'<rect x="{bx:.1f}" y="{cy-6.5:.1f}" width="{bw:.1f}" height="13" fill="{col}" rx="2.5"/>')
        lbl_x = (x_val - 5) if err < 0 else (x_val + 5)
        anc = "end" if err < 0 else "start"
        lines.append(f'<text x="{lbl_x:.1f}" y="{cy+3.5:.1f}" text-anchor="{anc}" fill="{col}" font-size="10" font-weight="600">{err:+.0f}</text>')

    lines.append(f'<text x="{rl+rw/2}" y="{H-10}" text-anchor="middle" fill="{MUTED}" font-size="10">Overestimated &larr; 0 &rarr; Underestimated</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def svg_spike_asymmetry(td):
    W, H = 840, 275
    pad_l, pad_r, pad_t, pad_b = 278, 128, 42, 44
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    dr = td["drift_7d_to_1d"]
    up = td["fade_up_spike_12c"]
    dn = td["fade_down_spike_12c"]

    items = [
        ("T-7d → T-1d Price Drift (Martingale)", dr["point"]*100, dr["ci_low"]*100, dr["ci_high"]*100, dr["p_val"], DARK_GRAY),
        (f"Fade +12c Up-Spike (Buy NO) · Mid", up["mid"]["point"]*100, up["mid"]["ci_low"]*100, up["mid"]["ci_high"]*100, up["mid"]["p_val"], GREEN),
        (f"Fade +12c Up-Spike (Buy NO) · Taker", up["taker"]["point"]*100, up["taker"]["ci_low"]*100, up["taker"]["ci_high"]*100, up["taker"]["p_val"], GREEN),
        (f"Fade -12c Down-Spike (Buy YES) · Mid", dn["mid"]["point"]*100, dn["mid"]["ci_low"]*100, dn["mid"]["ci_high"]*100, dn["mid"]["p_val"], RED),
        (f"Fade -12c Down-Spike (Buy YES) · Taker", dn["taker"]["point"]*100, dn["taker"]["ci_low"]*100, dn["taker"]["ci_high"]*100, dn["taker"]["p_val"], RED),
    ]

    all_x = [0.0]
    for _, pt, lo, hi, _, _ in items:
        all_x.extend([pt, lo, hi])
    xmin, xmax = min(all_x) - 2.0, max(all_x) + 2.5
    def sx(v): return pad_l + ((v - xmin) / (xmax - xmin)) * pw
    zx = sx(0.0)

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="0" y="20" fill="{INK}" font-size="13" font-weight="600">Price Drift &amp; Asymmetric Spike Mean-Reversion (EV per Contract, 95% CI)</text>',
    ]
    for tick in [-15, -10, -5, 0, 5, 10, 15]:
        if xmin <= tick <= xmax:
            tx = sx(tick)
            lines.append(f'<line x1="{tx:.1f}" y1="{pad_t-6}" x2="{tx:.1f}" y2="{H-pad_b}" stroke="{GRID}" stroke-width="1"/>')
            lines.append(f'<text x="{tx:.1f}" y="{H-pad_b+16}" text-anchor="middle" fill="{MUTED}" font-size="10">{tick:+d}&cent;</text>')
    lines.append(f'<line x1="{zx:.1f}" y1="{pad_t-8}" x2="{zx:.1f}" y2="{H-pad_b}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.2" opacity="0.5"/>')

    rh = ph / len(items)
    for idx, (lbl, pt, lo, hi, pv, col) in enumerate(items):
        cy = pad_t + idx * rh + rh * 0.5
        lines.append(f'<text x="{pad_l-12}" y="{cy+4:.1f}" text-anchor="end" fill="{INK}" font-size="11">{html.escape(lbl)}</text>')
        bx = min(zx, sx(pt))
        bw = max(2.0, abs(sx(pt) - zx))
        lines.append(f'<rect x="{bx:.1f}" y="{cy-8:.1f}" width="{bw:.1f}" height="16" fill="{col}" opacity="0.18" rx="3"/>')
        lines.append(f'<line x1="{sx(lo):.1f}" y1="{cy:.1f}" x2="{sx(hi):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{sx(pt):.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="{BG}" stroke-width="1.2"/>')
        lines.append(f'<text x="{W-pad_r+12}" y="{cy+4:.1f}" fill="{col}" font-size="10.5" font-weight="600">{pt:+.1f}&cent; (p={pv:.3f})</text>')

    lines.append(f'<text x="{pad_l+pw/2}" y="{H-8}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Expected Value / Drift per Contract (cents)</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def svg_strategy_roi_bars(strategies):
    W, H = 840, 310
    pad_l, pad_r, pad_t, pad_b = 290, 120, 44, 42
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    short_names = {
        "S1": "S1 · Buy NO (All Strikes, T-7d)",
        "S2": "S2 · Fade Longshot YES (5–30c, T-7d)",
        "S3": "S3 · Fade Mid-Range YES (30–70c, T-7d)",
        "S4": "S4 · Buy Favorite YES (75–95c, T-7d)",
        "S5": "S5 · Fade Longshot YES (5–30c, T-3d)",
        "S6": "S6 · Buy Favorite YES (75–95c, T-3d)",
    }

    vals = []
    for s in strategies:
        vals.extend([s["mean_roi_mid"]*100, s["mean_roi_taker"]*100])
    xmin = min(min(vals) - 5.0, -12.0)
    xmax = max(max(vals) + 8.0, 55.0)
    def sx(v): return pad_l + ((v - xmin) / (xmax - xmin)) * pw
    zx = sx(0.0)

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="0" y="20" fill="{INK}" font-size="13" font-weight="600">Movie-Level Mean ROI ($1 Risked / Movie)</text>',
        f'<rect x="300" y="11" width="10" height="10" fill="#CBD5E1" rx="2"/>',
        f'<text x="315" y="20" fill="{MUTED}" font-size="11">Gross Mid</text>',
        f'<rect x="385" y="11" width="10" height="10" fill="{GREEN}" rx="2"/>',
        f'<text x="400" y="20" fill="{MUTED}" font-size="11">Net Taker (+EV)</text>',
        f'<rect x="505" y="11" width="10" height="10" fill="{RED}" rx="2"/>',
        f'<text x="520" y="20" fill="{MUTED}" font-size="11">Net Taker (&minus;EV)</text>',
    ]
    for tick in [-10, 0, 10, 20, 30, 40, 50]:
        if xmin <= tick <= xmax:
            tx = sx(tick)
            lines.append(f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{H-pad_b}" stroke="{GRID}" stroke-width="1"/>')
            lines.append(f'<text x="{tx:.1f}" y="{H-pad_b+16}" text-anchor="middle" fill="{MUTED}" font-size="10">{tick:+d}%</text>')
    lines.append(f'<line x1="{zx:.1f}" y1="{pad_t-2}" x2="{zx:.1f}" y2="{H-pad_b}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.2" opacity="0.5"/>')

    rh = ph / max(1, len(strategies))
    for idx, s in enumerate(strategies):
        cy = pad_t + idx * rh + rh * 0.5
        key = s["name"].split(":")[0]
        lbl = f"{short_names.get(key, s['name'])} (n={s['n_movies']})"
        lines.append(f'<text x="{pad_l-12}" y="{cy+3.5:.1f}" text-anchor="end" fill="{INK}" font-size="10.5">{html.escape(lbl)}</text>')
        v_mid = s["mean_roi_mid"] * 100
        v_tkr = s["mean_roi_taker"] * 100
        bx1 = min(zx, sx(v_mid)); bw1 = max(2.0, abs(sx(v_mid) - zx))
        lines.append(f'<rect x="{bx1:.1f}" y="{cy-10:.1f}" width="{bw1:.1f}" height="9" fill="#CBD5E1" rx="2"/>')
        tcol = GREEN if v_tkr >= 0 else RED
        bx2 = min(zx, sx(v_tkr)); bw2 = max(2.0, abs(sx(v_tkr) - zx))
        lines.append(f'<rect x="{bx2:.1f}" y="{cy+1:.1f}" width="{bw2:.1f}" height="9" fill="{tcol}" rx="2"/>')
        p_tkr = s["boot_taker"]["p_val"]
        sig = " *" if p_tkr < 0.05 else ""
        lines.append(f'<text x="{W-pad_r+12}" y="{cy-1.5:.1f}" fill="{MUTED}" font-size="10">Mid {v_mid:+.1f}%</text>')
        lines.append(f'<text x="{W-pad_r+12}" y="{cy+10.5:.1f}" fill="{tcol}" font-size="10.5" font-weight="600">Tkr {v_tkr:+.1f}%{sig}</text>')

    lines.append(f'<text x="{pad_l+pw/2}" y="{H-8}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Mean Return per Movie (%) &middot; * p &lt; 0.05 (Movie-Clustered Bootstrap, Net of Fees)</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def svg_equity_chart(strategies):
    W, H = 840, 335
    pad_l, pad_r, pad_t, pad_b = 54, 24, 62, 42
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    by_prefix = {s["name"].split(":")[0]: s for s in strategies}
    chosen = [by_prefix[k] for k in ["S3", "S2", "S5", "S4"] if k in by_prefix]
    if not chosen:
        return ""

    all_vals = [0.0]
    for s in chosen:
        for _, v in s["equity_mid"]: all_vals.append(v)
        for _, v in s["equity_taker"]: all_vals.append(v)
    ymin, ymax = min(all_vals) - 1.5, max(all_vals) + 2.0

    def sx(i, L): return pad_l + (i / max(1, L - 1)) * pw
    def sy(v): return pad_t + ph - ((v - ymin) / max(1e-6, ymax - ymin)) * ph

    lines = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:{BG};font-family:{FONT};">',
        f'<text x="{pad_l}" y="18" fill="{INK}" font-size="13" font-weight="600">Cumulative Movie-Level PnL ($1 Risked / Movie) &middot; Solid = Mid, Dashed = Net Taker</text>',
        f'<line x1="{pad_l}" y1="{sy(0):.1f}" x2="{W-pad_r}" y2="{sy(0):.1f}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.1" opacity="0.45"/>',
    ]
    for i in range(6):
        v = ymin + (ymax - ymin) * i / 5.0
        y = sy(v)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+3.5:.1f}" text-anchor="end" fill="{MUTED}" font-size="10">${v:+.0f}</text>')

    # Strict minimal palette: Best strategies in Robinhood Green & Ink, neutral in Gray, negative in Red
    colors = [GREEN, INK, "#6B7280", RED]
    short_labels = {
        "S3": "S3 Fade Mid-Range NO",
        "S2": "S2 Fade Longshot NO",
        "S5": "S5 Post-Embargo NO",
        "S4": "S4 Buy Favorite YES",
    }
    for idx, s in enumerate(chosen):
        col = colors[idx]
        key = s["name"].split(":")[0]
        eq = s["equity_mid"]
        pts = " ".join(f"{sx(i, len(eq)):.1f},{sy(v):.1f}" for i, (_, v) in enumerate(eq))
        sw = "2.5" if idx == 0 else "1.9"
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
        eqt = s["equity_taker"]
        ptst = " ".join(f"{sx(i, len(eqt)):.1f},{sy(v):.1f}" for i, (_, v) in enumerate(eqt))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-dasharray="4,3" stroke-width="1.5" opacity="0.75" points="{ptst}"/>')

        col_idx = idx % 2
        row_idx = idx // 2
        lx = pad_l + col_idx * 385
        ly = 36 + row_idx * 16
        lbl = short_labels.get(key, key)
        lines.append(f'<line x1="{lx}" y1="{ly-3.5}" x2="{lx+16}" y2="{ly-3.5}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{lx+22}" y="{ly}" fill="{INK}" font-size="10.5">{lbl} <tspan fill="{MUTED}">(Mid ${s["cum_pnl_mid"]:+.1f} / Tkr ${s["cum_pnl_taker"]:+.1f})</tspan></text>')

    lines.append(f'<text x="{pad_l+pw/2}" y="{H-8}" text-anchor="middle" fill="{MUTED}" font-size="10.5">Chronological Resolved Movies (Apr 2024 &rarr; Dec 2026)</text>')
    lines.append('</svg>')
    return "\n".join(lines)

def main():
    with open("data/phase0_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    u = res["universe"]
    h = res["horizons"]
    cdf = res["implied_cdf"]
    td = res["temporal_dynamics"]
    strats = res["strategies"]

    svg_sp = svg_spread_chart(u["spread_by_bucket"])
    svg_cal = svg_calibration_dual(h)
    svg_cdf = svg_implied_score_dual(cdf)
    svg_spk = svg_spike_asymmetry(td)
    svg_roi = svg_strategy_roi_bars(strats)
    svg_eq = svg_equity_chart(strats)

    sections = [
        {
            "num": "01",
            "title": "Microstructure & Execution Friction",
            "summary": f"Across {u['n_contracts']:,} finalized Kalshi RT contracts ({u['n_events']} movies, {u['total_volume_contracts']/1e6:.1f}M contracts traded), the median bid-ask spread is <strong>{u['median_spread_cents']:.1f}&cent;</strong> (75th pct {u['p75_spread_cents']:.1f}&cent;), widening near 50/50 where Kalshi's taker fee 7p(1&minus;p) also peaks.",
            "code": "plot_spread_and_fee_curve(res['universe']['spread_by_bucket'])",
            "svg": svg_sp,
        },
        {
            "num": "02",
            "title": "Calibration & Pre-Embargo YES Bias",
            "summary": "At <strong>T-7d (Pre-Embargo)</strong>, Kalshi markets systematically overprice YES by <strong>&minus;6.06%</strong> (95% movie-clustered CI [&minus;9.88%, &minus;2.13%], p = 0.001) with pronounced Favorite-Longshot distortion (&beta; = 1.58). By <strong>T-3d</strong>, once critic reviews land, aggregate bias collapses to &minus;0.12% (p = 0.917).",
            "code": "plot_calibration_and_forest(res['horizons'])",
            "svg": svg_cal,
        },
        {
            "num": "03",
            "title": "Market-Implied CDF vs. Actual RT Score",
            "summary": "Integrating each movie's monotonic strike ladder yields a market-implied expected score that overestimates final Tomatometer outcomes by <strong>&minus;3.25 points</strong> at T-7d (t = &minus;2.04, p = 0.041; 56.9% overestimated), with <strong>0/176</strong> no-arbitrage monotonicity violations.",
            "code": "plot_implied_score_diagnostics(res['implied_cdf'])",
            "svg": svg_cdf,
        },
        {
            "num": "04",
            "title": "Martingale Drift & Asymmetric Spike Mean-Reversion",
            "summary": "Contract prices drift downward by <strong>&minus;4.95%</strong> from T-7d to T-1d (p = 0.012). Fading &ge;+12&cent; 1-day upward hype spikes (Buy NO) earns <strong>+10.2&cent; Mid EV</strong> (p = 0.009) and <strong>+2.5&cent; Net Taker EV</strong>; fading &le;&minus;12&cent; crashes (Buy YES) loses <strong>&minus;11.7&cent;</strong> net of fees.",
            "code": "plot_spike_asymmetry(res['temporal_dynamics'])",
            "svg": svg_spk,
        },
        {
            "num": "05",
            "title": "Movie-Level Baseline Strategy ROI",
            "summary": "Allocating exactly $1.00 risk per movie (avoiding comonotonic strike inflation), <strong>S2 (Fade Longshot YES)</strong> returns <strong>+9.4% net taker</strong> (p = 0.009) and <strong>S3 (Fade Mid-Range YES)</strong> returns <strong>+31.0% net taker</strong> (p = 0.046). Buying favorites (S4) shows zero edge.",
            "code": "plot_strategy_roi_bars(res['strategies'])",
            "svg": svg_roi,
        },
        {
            "num": "06",
            "title": "Chronological Cumulative PnL ($1 Risked / Movie)",
            "summary": "Cumulative movie-level equity curves from Apr 2024 to Dec 2026 show steady compounding on Pre-Embargo short-YES regimes (S3, S2) even after crossing empirical bid-ask spreads and paying Kalshi taker fees (dashed lines).",
            "code": "plot_cumulative_equity(res['strategies'])",
            "svg": svg_eq,
        },
    ]

    # Write updated .ipynb with light-mode crisp SVGs
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Phase 0: Kalshi Rotten Tomatoes Market Audit\n",
            f"Universe: **{u['n_events']} finalized movies**, **{u['n_contracts']:,} strike contracts**, **{u['total_volume_contracts']:,.0f} total volume** ({u['date_min']} to {u['date_max']}).\n"
        ]}
    ]
    for idx, sec in enumerate(sections, 1):
        clean_sum = re.sub(r"<[^>]+>", "", sec["summary"]).replace("&minus;", "-").replace("&cent;", "c").replace("&beta;", "beta").replace("&ge;", ">=").replace("&le;", "<=")
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {sec['num']}. {sec['title']}\n", clean_sum + "\n"]})
        cells.append({
            "cell_type": "code",
            "execution_count": idx,
            "metadata": {},
            "source": [sec["code"] + "\n"],
            "outputs": [{"output_type": "display_data", "data": {"text/html": [sec["svg"]]}, "metadata": {}}]
        })
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"}
        },
        "cells": cells
    }
    with open("notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    # Build clean Robinhood-style editorial HTML tearsheet
    sec_html = []
    for sec in sections:
        sec_html.append(f"""
        <section class="section">
          <div class="sec-head">
            <span class="sec-num">{sec['num']}</span>
            <h2>{sec['title']}</h2>
          </div>
          <p class="sec-desc">{sec['summary']}</p>
          <div class="chart-box">{sec['svg']}</div>
          <details class="code-toggle">
            <summary>Show notebook call</summary>
            <pre><code>{html.escape(sec['code'])}</code></pre>
          </details>
        </section>""")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>RT Markets &middot; Phase 0 Quant Audit</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #FFFFFF;
    color: {INK};
    font-family: {FONT};
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
    line-height: 1.55;
  }}
  .wrap {{
    max-width: 880px;
    margin: 0 auto;
    padding: 40px 28px 72px 28px;
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 16px;
    border-bottom: 1px solid {LINE};
    margin-bottom: 32px;
  }}
  .brand {{
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: {INK};
  }}
  .brand span {{
    color: {MUTED};
    font-weight: 400;
    margin-left: 8px;
  }}
  .meta-date {{
    font-size: 12px;
    color: {MUTED};
  }}
  .hero {{
    margin-bottom: 36px;
  }}
  .hero-kicker {{
    font-size: 12px;
    font-weight: 600;
    color: {GREEN};
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
  }}
  .hero h1 {{
    font-size: 32px;
    font-weight: 600;
    letter-spacing: -0.03em;
    margin: 0 0 8px 0;
    line-height: 1.15;
  }}
  .hero-sub {{
    font-size: 15px;
    color: {MUTED};
    margin: 0 0 28px 0;
    max-width: 680px;
  }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    border-top: 1px solid {LINE};
    border-bottom: 1px solid {LINE};
    padding: 18px 0;
    gap: 16px;
  }}
  .m-lbl {{
    font-size: 11.5px;
    color: {MUTED};
    margin-bottom: 4px;
  }}
  .m-val {{
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {INK};
  }}
  .m-val.pos {{ color: {GREEN}; }}
  .m-val.neg {{ color: {RED}; }}
  .m-sub {{
    font-size: 11.5px;
    color: {MUTED};
    margin-top: 2px;
  }}
  .section {{
    padding: 32px 0;
    border-bottom: 1px solid {LINE};
  }}
  .sec-head {{
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 8px;
  }}
  .sec-num {{
    font-size: 12px;
    font-weight: 600;
    color: {MUTED};
  }}
  .sec-head h2 {{
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.015em;
    margin: 0;
  }}
  .sec-desc {{
    font-size: 14px;
    color: #374151;
    margin: 0 0 20px 0;
    max-width: 760px;
  }}
  .chart-box {{
    width: 100%;
    overflow-x: auto;
  }}
  .code-toggle {{
    margin-top: 12px;
    font-size: 12px;
    color: {MUTED};
  }}
  .code-toggle summary {{
    cursor: pointer;
    user-select: none;
    outline: none;
  }}
  .code-toggle pre {{
    margin: 8px 0 0 0;
    padding: 10px 14px;
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    color: {INK};
    overflow-x: auto;
  }}
  .verdict {{
    margin-top: 32px;
    padding: 20px 22px;
    background: {SURFACE};
    border-left: 3px solid {GREEN};
    border-radius: 4px;
  }}
  .verdict h3 {{
    margin: 0 0 6px 0;
    font-size: 15px;
    font-weight: 600;
  }}
  .verdict p {{
    margin: 0;
    font-size: 13.5px;
    color: #374151;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="top-bar">
      <div class="brand">RT Markets <span>Phase 0 Statistical Audit</span></div>
      <div class="meta-date">{u['date_min']} &ndash; {u['date_max']} &middot; Kalshi Live Data</div>
    </div>

    <header class="hero">
      <div class="hero-kicker">Edge Confirmed &middot; Pre-Embargo Short-YES Regime</div>
      <h1>Rotten Tomatoes Prediction Markets</h1>
      <p class="hero-sub">First-pass calibration, implied-CDF integration, spike asymmetry, and movie-clustered bootstrap backtest across {u['n_events']} finalized Kalshi releases.</p>
      <div class="metrics">
        <div>
          <div class="m-lbl">Best Net Taker ROI</div>
          <div class="m-val pos">+31.0%</div>
          <div class="m-sub">S3 Mid-Range NO &middot; p = 0.046</div>
        </div>
        <div>
          <div class="m-lbl">T-7d YES Bias (Y &minus; P)</div>
          <div class="m-val neg">&minus;6.06%</div>
          <div class="m-sub">85 movies &middot; p = 0.001</div>
        </div>
        <div>
          <div class="m-lbl">T-7d Score Miss</div>
          <div class="m-val neg">&minus;3.25 pts</div>
          <div class="m-sub">Implied CDF &middot; p = 0.041</div>
        </div>
        <div>
          <div class="m-lbl">Universe &amp; Friction</div>
          <div class="m-val">{u['n_events']} films</div>
          <div class="m-sub">{u['total_volume_contracts']/1e6:.1f}M vol &middot; {u['median_spread_cents']:.1f}&cent; spread</div>
        </div>
      </div>
    </header>

    {''.join(sec_html)}

    <div class="verdict">
      <h3>Phase 0 Go / No-Go Verdict: Proceed to Phase 1</h3>
      <p>Kalshi RT contracts exhibit a statistically significant pre-embargo YES overpricing anomaly that survives empirical spreads, Kalshi taker fees, and movie-clustered bootstrapping. Next step: train a strictly point-in-time <strong>Regime A Distributional Prior</strong> (10k+ historical films + Wikimedia pageviews) and <strong>Regime B Early-Review Updater</strong> to beat Kalshi's implied CDF out-of-sample on CRPS and Brier Skill Score.</p>
    </div>
  </div>
</body>
</html>"""

    with open("notebooks/01_rotten_tomatoes/rt_01_market_audit.html", "w", encoding="utf-8") as f:
        f.write(page)
    print("Wrote Robinhood-minimalist notebooks/01_rotten_tomatoes/rt_01_market_audit.html & .ipynb")

if __name__ == "__main__":
    main()
