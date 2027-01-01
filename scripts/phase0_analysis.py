"""
Phase 0: Comprehensive Statistical Audit of Kalshi Rotten Tomatoes Prediction Markets
Pure Python 3.13 implementation (zero external dependencies) — outputs:
  1. data/phase0_results.json (full structured statistical metrics & chart series)
  2. notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb (standard Jupyter notebook with embedded outputs & SVG charts)
  3. notebooks/01_rotten_tomatoes/rt_01_market_audit.html (standalone rendered notebook view for the side browser pane)
"""
import json
import math
import random
import statistics
from datetime import datetime, timezone
from collections import defaultdict

random.seed(42)

# --- Helper math & stats functions ---
def safe_float(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except Exception:
        return None

def logit(p):
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)

def kalshi_taker_fee(p):
    # Standard Kalshi fee formula: 0.07 * p * (1 - p) per contract
    return 0.07 * p * (1.0 - p)

def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

def quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])

def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def two_sided_p_from_t(t_stat):
    # Normal approximation for moderate-to-large N
    return 2.0 * (1.0 - normal_cdf(abs(t_stat)))

def fit_logistic_calibration(ps, ys, max_iter=50):
    """Fit logit(P(Y=1)) = alpha + beta * logit(p) via Newton-Raphson MLE."""
    xs = [logit(p) for p in ps]
    a, b = 0.0, 1.0
    for _ in range(max_iter):
        g0 = g1 = 0.0
        h00 = h01 = h11 = 0.0
        for x, y in zip(xs, ys):
            q = sigmoid(a + b * x)
            w = max(q * (1.0 - q), 1e-9)
            r = y - q
            g0 += r
            g1 += r * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if abs(da) < 1e-7 and abs(db) < 1e-7:
            break
    return a, b

def movie_clustered_bootstrap(event_groups, stat_fn, n_boot=2000):
    """Resample entire movie events with replacement to account for comonotonic strikes."""
    keys = list(event_groups.keys())
    n = len(keys)
    if n < 3:
        return {"point": stat_fn(event_groups), "ci_low": None, "ci_high": None, "p_val": None}
    point = stat_fn(event_groups)
    boots = []
    for _ in range(n_boot):
        sampled = {}
        for idx in range(n):
            k = keys[random.randrange(n)]
            sampled[f"{k}__{idx}"] = event_groups[k]
        val = stat_fn(sampled)
        if val is not None:
            boots.append(val)
    if not boots:
        return {"point": point, "ci_low": None, "ci_high": None, "p_val": None}
    boots.sort()
    ci_lo = quantile(boots, 0.025)
    ci_hi = quantile(boots, 0.975)
    # Two-sided bootstrap p-value against 0
    frac_neg = sum(1 for v in boots if v <= 0.0) / len(boots)
    frac_pos = sum(1 for v in boots if v >= 0.0) / len(boots)
    p_val = min(1.0, 2.0 * min(frac_neg, frac_pos))
    return {"point": point, "ci_low": ci_lo, "ci_high": ci_hi, "p_val": p_val, "se": std(boots)}

def parse_iso_ts(s):
    if not s:
        return None
    try:
        s = s.replace("Z", "+00:00")
        return int(datetime.fromisoformat(s).timestamp())
    except Exception:
        return None

def get_price_at_horizon(candles, close_ts, days_before):
    """Get last valid candle strictly at or before close_ts - days_before*86400."""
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
                    "ts": ts,
                    "p": p,
                    "bid": bid if bid is not None else max(0.01, p - 0.02),
                    "ask": ask if ask is not None else min(0.99, p + 0.02),
                    "vol": safe_float(c.get("vol")) or 0.0,
                    "oi": safe_float(c.get("oi")) or 0.0,
                }
    return best

def main():
    rows = []
    with open("data/kalshi_rt_candles.jsonl", "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    print(f"Loaded {len(rows)} finalized RT markets from data/kalshi_rt_candles.jsonl")

    # Normalize & organize by event
    events = defaultdict(list)
    total_vol = 0.0
    spread_by_bucket = defaultdict(list)
    all_spreads = []
    close_dates = []

    for r in rows:
        res = r.get("result")
        if res not in ("yes", "no"):
            continue
        y = 1 if res == "yes" else 0
        close_ts = parse_iso_ts(r.get("close_time"))
        open_ts = parse_iso_ts(r.get("open_time"))
        if not close_ts:
            continue
        close_dates.append(close_ts)
        vol = safe_float(r.get("volume")) or 0.0
        total_vol += vol
        strike = safe_float(r.get("floor_strike"))
        exp_val = safe_float(r.get("expiration_value"))
        candles = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)

        # Spread audit across active candles
        for c in candles:
            bid = safe_float(c.get("bid"))
            ask = safe_float(c.get("ask"))
            if bid is not None and ask is not None and ask >= bid and (bid > 0 or ask < 1):
                mid = 0.5 * (bid + ask)
                sp = ask - bid
                if 0.02 <= mid <= 0.98 and sp <= 0.50:
                    all_spreads.append(sp)
                    bkt = f"{int(mid*10)*10:02d}-{int(mid*10)*10+10:02d}%"
                    spread_by_bucket[bkt].append(sp)

        rec = {
            "ticker": r["ticker"],
            "event_ticker": r["event_ticker"],
            "title": r.get("title", ""),
            "strike": strike,
            "strike_type": r.get("strike_type", ""),
            "y": y,
            "exp_val": exp_val,
            "volume": vol,
            "open_ts": open_ts,
            "close_ts": close_ts,
            "candles": candles,
            "h7": get_price_at_horizon(candles, close_ts, 7),
            "h3": get_price_at_horizon(candles, close_ts, 3),
            "h1": get_price_at_horizon(candles, close_ts, 1),
        }
        events[r["event_ticker"]].append(rec)

    n_events = len(events)
    n_contracts = sum(len(v) for v in events.values())
    date_min = datetime.fromtimestamp(min(close_dates), tz=timezone.utc).strftime("%Y-%m-%d")
    date_max = datetime.fromtimestamp(max(close_dates), tz=timezone.utc).strftime("%Y-%m-%d")

    print(f"Universe: {n_contracts} contracts across {n_events} unique events ({date_min} to {date_max})")
    print(f"Total contract volume: {total_vol:,.0f} | Median bid-ask spread: {quantile(all_spreads, 0.5)*100:.1f}c")

    # --- TEST 1: Calibration & Behavioral Bias at T-7d, T-3d, T-1d ---
    horizons = {}
    for h_key, h_label in [("h7", "T-7d (Pre-Embargo)"), ("h3", "T-3d (Embargo Window)"), ("h1", "T-1d (Post-Embargo)")]:
        ev_map = defaultdict(list)
        ps, ys = [], []
        bins = defaultdict(lambda: {"ps": [], "ys": [], "spreads": []})
        for ev, recs in events.items():
            for rec in recs:
                snap = rec[h_key]
                if snap is None:
                    continue
                p = snap["p"]
                y = rec["y"]
                ev_map[ev].append((p, y, snap["bid"], snap["ask"], rec["strike"], rec["volume"]))
                ps.append(p)
                ys.append(y)
                b_idx = min(9, int(p * 10))
                bins[b_idx]["ps"].append(p)
                bins[b_idx]["ys"].append(y)
                bins[b_idx]["spreads"].append(max(0.0, snap["ask"] - snap["bid"]))

        if len(ps) < 20:
            horizons[h_key] = {"label": h_label, "n_contracts": len(ps), "n_events": len(ev_map)}
            continue

        # Brier decomposition
        brier = mean([(p - y) ** 2 for p, y in zip(ps, ys)])
        y_bar = mean(ys)
        unc = y_bar * (1.0 - y_bar)
        rel = 0.0
        res = 0.0
        cal_table = []
        for b_idx in range(10):
            bd = bins[b_idx]
            nk = len(bd["ps"])
            if nk == 0:
                continue
            p_k = mean(bd["ps"])
            y_k = mean(bd["ys"])
            rel += (nk / len(ps)) * ((p_k - y_k) ** 2)
            res += (nk / len(ps)) * ((y_k - y_bar) ** 2)
            cal_table.append({
                "bin": f"{b_idx*10}-{(b_idx+1)*10}%",
                "n": nk,
                "mean_p": round(p_k, 4),
                "realized_y": round(y_k, 4),
                "bias_y_minus_p": round(y_k - p_k, 4),
                "median_spread": round(quantile(bd["spreads"], 0.5), 4),
            })

        # Mean YES-bias (y - p) with movie-clustered bootstrap
        def yes_bias_fn(g):
            vals = [y - p for recs in g.values() for (p, y, *_rest) in recs]
            return mean(vals) if vals else 0.0

        bias_boot = movie_clustered_bootstrap(ev_map, yes_bias_fn, n_boot=2000)

        # Logistic calibration: logit(P(Y=1)) = alpha + beta * logit(p)
        alpha, beta = fit_logistic_calibration(ps, ys)
        def alpha_fn(g):
            p_s = [p for recs in g.values() for (p, y, *_rest) in recs]
            y_s = [y for recs in g.values() for (p, y, *_rest) in recs]
            return fit_logistic_calibration(p_s, y_s, max_iter=25)[0]
        def beta_fn(g):
            p_s = [p for recs in g.values() for (p, y, *_rest) in recs]
            y_s = [y for recs in g.values() for (p, y, *_rest) in recs]
            return fit_logistic_calibration(p_s, y_s, max_iter=25)[1]

        alpha_boot = movie_clustered_bootstrap(ev_map, alpha_fn, n_boot=500)
        beta_boot = movie_clustered_bootstrap(ev_map, beta_fn, n_boot=500)

        horizons[h_key] = {
            "label": h_label,
            "n_contracts": len(ps),
            "n_events": len(ev_map),
            "brier": round(brier, 5),
            "brier_reliability": round(rel, 5),
            "brier_resolution": round(res, 5),
            "brier_uncertainty": round(unc, 5),
            "mean_p": round(mean(ps), 4),
            "mean_y": round(y_bar, 4),
            "yes_bias": bias_boot,
            "logit_alpha": alpha_boot,
            "logit_beta": beta_boot,
            "calibration_bins": cal_table,
        }
        print(f"[{h_label}] N={len(ps)} ({len(ev_map)} movies) | Brier={brier:.4f} | y-p={bias_boot['point']:+.4f} (95% CI [{bias_boot['ci_low']:+.4f}, {bias_boot['ci_high']:+.4f}], p={bias_boot['p_val']:.4f}) | alpha={alpha:+.3f}, beta={beta:.3f}")

    # --- TEST 2: Market-Implied CDF & Implied Expected RT Score Bias ---
    cdf_analysis = {}
    for h_key, h_label in [("h7", "T-7d"), ("h3", "T-3d"), ("h1", "T-1d")]:
        movie_errors = []
        mono_violations = 0
        mono_pairs = 0
        movie_rows = []
        for ev, recs in events.items():
            ladder = []
            actual_score = None
            title = ""
            for rec in recs:
                if rec["exp_val"] is not None:
                    actual_score = rec["exp_val"]
                if rec["title"]:
                    title = rec["title"]
                if rec["strike"] is not None and rec["strike_type"] == "greater" and rec[h_key] is not None:
                    ladder.append((rec["strike"], rec[h_key]["p"], rec["y"]))
            if actual_score is None or len(ladder) < 3:
                continue
            ladder.sort(key=lambda x: x[0])
            # Check monotonicity: P(S > K_{i+1}) <= P(S > K_i)
            for i in range(len(ladder) - 1):
                mono_pairs += 1
                if ladder[i + 1][1] > ladder[i][1] + 0.02:  # >2c violation
                    mono_violations += 1
            # Enforce isotonic decreasing survival curve for expectation integral: E[S] = int_0^100 P(S > s) ds
            # Anchor endpoints: K=0 -> 1.0, K=100 -> 0.0
            pts = [(0.0, 1.0)] + [(k, p) for (k, p, _) in ladder] + [(100.0, 0.0)]
            # Trapezoidal integration of survival function
            exp_score = 0.0
            for i in range(len(pts) - 1):
                dk = pts[i + 1][0] - pts[i][0]
                exp_score += 0.5 * (pts[i][1] + pts[i + 1][1]) * dk
            err = actual_score - exp_score  # negative = market overestimated RT score!
            movie_errors.append(err)
            movie_rows.append({
                "event": ev, "title": title, "actual": actual_score,
                "implied": round(exp_score, 2), "error": round(err, 2), "n_strikes": len(ladder)
            })

        if len(movie_errors) >= 5:
            m_err = mean(movie_errors)
            s_err = std(movie_errors)
            se_err = s_err / math.sqrt(len(movie_errors))
            t_stat = m_err / se_err if se_err > 0 else 0.0
            p_val = two_sided_p_from_t(t_stat)
            mae = mean([abs(e) for e in movie_errors])
            rmse = math.sqrt(mean([e * e for e in movie_errors]))
            frac_over = sum(1 for e in movie_errors if e < 0) / len(movie_errors)
            cdf_analysis[h_key] = {
                "label": h_label,
                "n_movies": len(movie_errors),
                "mean_error": round(m_err, 3),
                "median_error": round(quantile(movie_errors, 0.5), 3),
                "std_error": round(s_err, 3),
                "t_stat": round(t_stat, 3),
                "p_val": round(p_val, 4),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "frac_market_overestimated": round(frac_over, 4),
                "mono_violations": mono_violations,
                "mono_pairs": mono_pairs,
                "all_movies": movie_rows,
                "sample_movies": sorted(movie_rows, key=lambda x: x["error"])[:8] + sorted(movie_rows, key=lambda x: -x["error"])[:4]
            }
            print(f"[Implied Score {h_label}] N={len(movie_errors)} movies | Mean(Actual - Implied) = {m_err:+.2f} pts (t={t_stat:.2f}, p={p_val:.4f}) | MAE={mae:.2f} | Overest={frac_over*100:.1f}% | Mono viol={mono_violations}/{mono_pairs}")

    # --- TEST 3: Temporal Price Drift & Post-Spike Mean Reversion ---
    spike_events_up = defaultdict(list)
    spike_events_dn = defaultdict(list)
    drift_7_to_1 = defaultdict(list)

    for ev, recs in events.items():
        for rec in recs:
            # 7d -> 1d drift
            if rec["h7"] is not None and rec["h1"] is not None:
                drift_7_to_1[ev].append(rec["h1"]["p"] - rec["h7"]["p"])

            # 1-day jump detection on active candles
            cs = []
            for c in rec["candles"]:
                p = safe_float(c.get("c"))
                bid = safe_float(c.get("bid"))
                ask = safe_float(c.get("ask"))
                if p is not None and 0.05 <= p <= 0.95:
                    cs.append((c["ts"], p, bid if bid is not None else max(0.01, p-0.02), ask if ask is not None else min(0.99, p+0.02)))
            for i in range(1, len(cs)):
                dp = cs[i][1] - cs[i - 1][1]
                # Require at least 1 day left before close
                if rec["close_ts"] - cs[i][0] < 86400:
                    continue
                p_now = cs[i][1]
                bid_now = cs[i][2]
                ask_now = cs[i][3]
                y = rec["y"]
                if dp >= 0.12:
                    # Fading upward spike = Buy NO
                    no_mid = 1.0 - p_now
                    no_ask = 1.0 - bid_now  # crossing spread to buy NO
                    pnl_mid = (1 - y) - no_mid
                    pnl_taker = (1 - y) - no_ask - kalshi_taker_fee(no_ask)
                    spike_events_up[ev].append({"dp": dp, "p": p_now, "y": y, "pnl_mid": pnl_mid, "pnl_taker": pnl_taker})
                elif dp <= -0.12:
                    # Fading downward spike = Buy YES
                    pnl_mid = y - p_now
                    pnl_taker = y - ask_now - kalshi_taker_fee(ask_now)
                    spike_events_dn[ev].append({"dp": dp, "p": p_now, "y": y, "pnl_mid": pnl_mid, "pnl_taker": pnl_taker})

    drift_boot = movie_clustered_bootstrap(drift_7_to_1, lambda g: mean([x for xs in g.values() for x in xs]), n_boot=2000)
    up_spike_mid = movie_clustered_bootstrap(spike_events_up, lambda g: mean([x["pnl_mid"] for xs in g.values() for x in xs]), n_boot=2000)
    up_spike_taker = movie_clustered_bootstrap(spike_events_up, lambda g: mean([x["pnl_taker"] for xs in g.values() for x in xs]), n_boot=2000)
    dn_spike_mid = movie_clustered_bootstrap(spike_events_dn, lambda g: mean([x["pnl_mid"] for xs in g.values() for x in xs]), n_boot=2000)
    dn_spike_taker = movie_clustered_bootstrap(spike_events_dn, lambda g: mean([x["pnl_taker"] for xs in g.values() for x in xs]), n_boot=2000)

    print(f"[Drift T-7d -> T-1d] Mean dp = {drift_boot['point']:+.4f} (p={drift_boot['p_val']:.4f})")
    print(f"[Fade +12c Up-Spike (Buy NO)] N={sum(len(v) for v in spike_events_up.values())} ({len(spike_events_up)} movies) | Mid EV={up_spike_mid['point']:+.4f} (p={up_spike_mid['p_val']:.4f}) | Taker EV={up_spike_taker['point']:+.4f}")
    print(f"[Fade -12c Down-Spike (Buy YES)] N={sum(len(v) for v in spike_events_dn.values())} ({len(spike_events_dn)} movies) | Mid EV={dn_spike_mid['point']:+.4f} (p={dn_spike_mid['p_val']:.4f}) | Taker EV={dn_spike_taker['point']:+.4f}")

    # --- TEST 4: First-Pass Strategy Backtests (Movie-Level Equal-Risk) ---
    def run_strategy(name, horizon_key, filter_fn, side):
        # Movie-level PnL: allocate $1 total risk per movie across all qualifying strikes
        movie_pnls_mid = []
        movie_pnls_maker = []
        movie_pnls_taker = []
        ev_map_mid = {}
        ev_map_taker = {}
        n_trades = 0
        for ev, recs in events.items():
            qual = []
            for rec in recs:
                snap = rec[horizon_key]
                if snap is None:
                    continue
                if filter_fn(snap["p"], rec):
                    qual.append((snap, rec))
            if not qual:
                continue
            # Sort by close_ts later; compute average return per $1 risked on this movie
            m_mid, m_maker, m_taker = [], [], []
            for snap, rec in qual:
                n_trades += 1
                p = snap["p"]
                bid = snap["bid"]
                ask = snap["ask"]
                y = rec["y"]
                if side == "NO":
                    cost_mid = 1.0 - p
                    cost_maker = 1.0 - ask  # resting NO bid = opposite of YES ask
                    cost_taker = 1.0 - bid  # lifting NO ask = opposite of YES bid
                    payoff = 1.0 - y
                else:
                    cost_mid = p
                    cost_maker = bid
                    cost_taker = ask
                    payoff = float(y)
                cost_mid = min(max(cost_mid, 0.01), 0.99)
                cost_maker = min(max(cost_maker, 0.01), 0.99)
                cost_taker = min(max(cost_taker, 0.01), 0.99)
                # Return per $1 risked (ROI)
                m_mid.append((payoff - cost_mid) / cost_mid)
                m_maker.append((payoff - cost_maker) / cost_maker)
                m_taker.append((payoff - cost_taker - kalshi_taker_fee(cost_taker)) / cost_taker)

            r_mid = mean(m_mid)
            r_maker = mean(m_maker)
            r_taker = mean(m_taker)
            movie_pnls_mid.append((qual[0][1]["close_ts"], r_mid))
            movie_pnls_maker.append((qual[0][1]["close_ts"], r_maker))
            movie_pnls_taker.append((qual[0][1]["close_ts"], r_taker))
            ev_map_mid[ev] = [r_mid]
            ev_map_taker[ev] = [r_taker]

        movie_pnls_mid.sort(key=lambda x: x[0])
        movie_pnls_maker.sort(key=lambda x: x[0])
        movie_pnls_taker.sort(key=lambda x: x[0])
        rs_mid = [x[1] for x in movie_pnls_mid]
        rs_maker = [x[1] for x in movie_pnls_maker]
        rs_taker = [x[1] for x in movie_pnls_taker]

        boot_mid = movie_clustered_bootstrap(ev_map_mid, lambda g: mean([v[0] for v in g.values()]), n_boot=2000)
        boot_taker = movie_clustered_bootstrap(ev_map_taker, lambda g: mean([v[0] for v in g.values()]), n_boot=2000)

        # Cumulative equity curve ($1 risked per movie)
        eq_mid, eq_taker = [], []
        c1 = c2 = 0.0
        for ts, r in movie_pnls_mid:
            c1 += r
            eq_mid.append([datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"), round(c1, 3)])
        for ts, r in movie_pnls_taker:
            c2 += r
            eq_taker.append([datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"), round(c2, 3)])

        sharpe_mid = (mean(rs_mid) / std(rs_mid) * math.sqrt(len(rs_mid))) if std(rs_mid) > 0 else 0.0
        sharpe_taker = (mean(rs_taker) / std(rs_taker) * math.sqrt(len(rs_taker))) if std(rs_taker) > 0 else 0.0

        out = {
            "name": name,
            "horizon": horizon_key,
            "side": side,
            "n_movies": len(rs_mid),
            "n_contracts": n_trades,
            "mean_roi_mid": round(mean(rs_mid), 4),
            "mean_roi_maker": round(mean(rs_maker), 4),
            "mean_roi_taker": round(mean(rs_taker), 4),
            "boot_mid": boot_mid,
            "boot_taker": boot_taker,
            "win_rate_movies_mid": round(sum(1 for r in rs_mid if r > 0) / max(1, len(rs_mid)), 4),
            "cum_pnl_mid": round(sum(rs_mid), 3),
            "cum_pnl_taker": round(sum(rs_taker), 3),
            "t_like_sharpe_mid": round(sharpe_mid, 2),
            "t_like_sharpe_taker": round(sharpe_taker, 2),
            "equity_mid": eq_mid,
            "equity_taker": eq_taker,
        }
        print(f"[Strat: {name}] Movies={len(rs_mid)} | Mid ROI={mean(rs_mid)*100:+.2f}% (p={boot_mid['p_val']:.4f}) | Maker ROI={mean(rs_maker)*100:+.2f}% | Taker ROI={mean(rs_taker)*100:+.2f}% (p={boot_taker['p_val']:.4f})")
        return out

    strategies = [
        run_strategy("S1: Systematic Buy NO (All Strikes, T-7d)", "h7", lambda p, r: 0.05 <= p <= 0.95, "NO"),
        run_strategy("S2: Fade Longshot YES (p in 0.05-0.30, T-7d)", "h7", lambda p, r: 0.05 <= p <= 0.30, "NO"),
        run_strategy("S3: Fade Mid-Range YES (p in 0.30-0.70, T-7d)", "h7", lambda p, r: 0.30 <= p <= 0.70, "NO"),
        run_strategy("S4: Buy Favorite YES (p in 0.75-0.95, T-7d)", "h7", lambda p, r: 0.75 <= p <= 0.95, "YES"),
        run_strategy("S5: Post-Embargo Fade Longshot YES (p in 0.05-0.30, T-3d)", "h3", lambda p, r: 0.05 <= p <= 0.30, "NO"),
        run_strategy("S6: Post-Embargo Buy Favorite YES (p in 0.75-0.95, T-3d)", "h3", lambda p, r: 0.75 <= p <= 0.95, "YES"),
    ]

    spread_summary = []
    for k in sorted(spread_by_bucket.keys()):
        vs = spread_by_bucket[k]
        spread_summary.append({
            "bucket": k,
            "n_candles": len(vs),
            "median_spread_c": round(quantile(vs, 0.5) * 100, 2),
            "p75_spread_c": round(quantile(vs, 0.75) * 100, 2),
            "mean_spread_c": round(mean(vs) * 100, 2),
        })

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": {
            "n_events": n_events,
            "n_contracts": n_contracts,
            "date_min": date_min,
            "date_max": date_max,
            "total_volume_contracts": round(total_vol, 0),
            "avg_strikes_per_movie": round(n_contracts / max(1, n_events), 2),
            "median_spread_cents": round(quantile(all_spreads, 0.5) * 100, 2),
            "p75_spread_cents": round(quantile(all_spreads, 0.75) * 100, 2),
            "spread_by_bucket": spread_summary,
        },
        "horizons": horizons,
        "implied_cdf": cdf_analysis,
        "temporal_dynamics": {
            "drift_7d_to_1d": drift_boot,
            "fade_up_spike_12c": {
                "n_signals": sum(len(v) for v in spike_events_up.values()),
                "n_movies": len(spike_events_up),
                "mid": up_spike_mid,
                "taker": up_spike_taker,
            },
            "fade_down_spike_12c": {
                "n_signals": sum(len(v) for v in spike_events_dn.values()),
                "n_movies": len(spike_events_dn),
                "mid": dn_spike_mid,
                "taker": dn_spike_taker,
            },
        },
        "strategies": strategies,
    }

    with open("data/phase0_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved data/phase0_results.json")

if __name__ == "__main__":
    main()
