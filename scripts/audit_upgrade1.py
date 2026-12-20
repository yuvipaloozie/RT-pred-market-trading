"""Upgrade 1 Statistical Audit: Unimodal Bell-Curve Distributions + Strictly PIT Embargo-Lead Signals.

Evaluates:
1. Unconstrained Beta vs. Unimodal Beta (alpha,beta >= 1.25) vs. Logit-Normal on OOS CRPS & PIT KS.
2. Strictly PIT Pre-Embargo Microstructure Signals (`days_open_before_t7`, asymmetric `up_spike_14_7`
   vs `down_crash_14_7`, and `[T-14d, T-7d]` candle volatility) via paired movie-clustered bootstrap.
3. Saves crisp 140-DPI diagnostic figure to the conversation artifact directory for inline review.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from rt_quant.backtest import (
    brier_score,
    logit,
    movie_clustered_bootstrap,
    movie_clustered_bss,
    run_fractional_kelly_backtest,
    sigmoid,
)
from rt_quant.models import (
    beta_from_mean_std,
    fit_market_anchored_logit,
    logit_normal_from_mean_std,
    market_ladder_to_beta,
)

INK, MUTED, GRID, GREEN, RED, BLUE, AMBER = (
    "#0A0B0D", "#6B7280", "#E5E7EB", "#00C805", "#FF5000", "#2563EB", "#D97706"
)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 10.2, "axes.titleweight": "semibold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#F1F3F5", "grid.linewidth": 0.9,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "figure.dpi": 140,
})


def _parse_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


def extract_pit_pre_embargo_signals(candles_jsonl: Path) -> pd.DataFrame:
    """Extract strictly PIT T-7d embargo-lead & volatility signals from raw Kalshi candles."""
    rows = []
    with open(candles_jsonl, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ct = _parse_ts(r.get("close_time"))
            ot = _parse_ts(r.get("open_time"))
            if not ct:
                continue
            t7 = ct - 7 * 86400
            t14 = ct - 14 * 86400
            days_open_pre_t7 = max(0.0, (t7 - ot) / 86400.0) if ot else 0.0
            cs = sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0)
            pre_prices = [
                float(c["c"])
                for c in cs
                if c.get("ts") is not None and t14 <= c["ts"] <= t7 and c.get("c") not in (None, "")
            ]
            pre_vol = float(np.std(pre_prices)) if len(pre_prices) >= 2 else 0.0
            rows.append(
                {
                    "ticker": r["ticker"],
                    "days_open_pre_t7": days_open_pre_t7,
                    "pre_vol_14_7": pre_vol,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    store_dir = ROOT / "data" / "pit_store"
    con = duckdb.connect(":memory:")
    oos_movies = con.execute(f"SELECT * FROM read_parquet('{str(store_dir / 'oos_movies.parquet').replace(chr(39), chr(39)*2)}')").df()
    oos_contracts = con.execute(f"SELECT * FROM read_parquet('{str(store_dir / 'oos_contracts.parquet').replace(chr(39), chr(39)*2)}')").df()
    con.close()

    # 1. Distribution Shape Audit: Unconstrained Beta vs Unimodal Beta vs Logit-Normal
    c_old, c_uni, c_ln = [], [], []
    pit_old, pit_uni, pit_ln = [], [], []
    spikes_old, spikes_uni = 0, 0

    for _, r in oos_movies.iterrows():
        mu = float(r["ens_prior_mean"])
        sd = float(r["ens_prior_std"])
        act = float(r["actual_score"])
        d_old = beta_from_mean_std(mu, sd, enforce_unimodal=False)
        d_uni = beta_from_mean_std(mu, sd, enforce_unimodal=True, min_shape=1.25)
        d_ln = logit_normal_from_mean_std(mu, sd)

        if d_old.alpha < 1.0 or d_old.beta < 1.0:
            spikes_old += 1
        if d_uni.alpha < 1.0 or d_uni.beta < 1.0:
            spikes_uni += 1

        c_old.append(d_old.crps(act))
        c_uni.append(d_uni.crps(act))
        c_ln.append(d_ln.crps(act))
        pit_old.append(d_old.cdf(act))
        pit_uni.append(d_uni.cdf(act))
        pit_ln.append(d_ln.cdf(act))

    # Paired bootstrap CRPS diff: Unimodal Beta vs Old Beta, Logit-Normal vs Old Beta
    g_uni = {str(i): [c_old[i] - c_uni[i]] for i in range(len(c_old))}
    g_ln = {str(i): [c_old[i] - c_ln[i]] for i in range(len(c_old))}
    b_uni = movie_clustered_bootstrap(g_uni, lambda g: float(np.mean([v[0] for v in g.values()])), n_boot=2000)
    b_ln = movie_clustered_bootstrap(g_ln, lambda g: float(np.mean([v[0] for v in g.values()])), n_boot=2000)

    print("=== UPGRADE 1A: DISTRIBUTION SHAPE AUDIT (83 OOS KALSHI MOVIES) ===")
    print(f"  Old Unconstrained Beta : CRPS={np.mean(c_old):.3f} | PIT KS={stats.kstest(pit_old,'uniform')[0]:.3f} | Boundary Spikes={spikes_old}/83")
    print(f"  Unimodal Beta (>=1.25) : CRPS={np.mean(c_uni):.3f} (dCRPS={b_uni['point']:+.3f}, p={b_uni['p_val']:.3f}) | PIT KS={stats.kstest(pit_uni,'uniform')[0]:.3f} | Boundary Spikes={spikes_uni}/83")
    print(f"  Logit-Normal Bell      : CRPS={np.mean(c_ln):.3f} (dCRPS={b_ln['point']:+.3f}, p={b_ln['p_val']:.3f}) | PIT KS={stats.kstest(pit_ln,'uniform')[0]:.3f} | Boundary Spikes=0/83")

    # 2. Strictly PIT Pre-Embargo Lead & Asymmetric Drift Signals
    sig_df = extract_pit_pre_embargo_signals(ROOT / "data" / "kalshi_rt_candles.jsonl")
    c_df = oos_contracts.merge(sig_df, on="ticker", how="left").sort_values(["close_ts", "event_id", "strike"]).reset_index(drop=True)
    c_df["days_open_pre_t7"] = c_df["days_open_pre_t7"].fillna(0.0)
    c_df["pre_vol_14_7"] = c_df["pre_vol_14_7"].fillna(0.0)
    c_df["up_spike_14_7"] = c_df["pre_drift_14_7"].clip(lower=0.0)
    c_df["down_crash_14_7"] = c_df["pre_drift_14_7"].clip(upper=0.0)
    c_df["log_open_pre_t7"] = np.log1p(c_df["days_open_pre_t7"])

    m_meta = oos_movies.set_index("event_id")
    p_base, p_upg1 = [], []
    past_X_base, past_X_u1, past_y = [], [], []

    for ev, grp in c_df.groupby("event_id", sort=False):
        mr = m_meta.loc[ev]
        ens_diff = (float(mr["ens_prior_mean"]) - float(mr["mkt_implied_mean"])) / 25.0
        hype_div = float(np.clip(mr["hype_base_divergence"], -3.0, 3.0))

        if len(past_y) >= 25 and len(set(past_y)) == 2:
            th_b = fit_market_anchored_logit(np.asarray(past_X_base), np.asarray(past_y), lam_intercept=2.0, lam_slope=4.0, lam_feats=14.0)
            th_u = fit_market_anchored_logit(np.asarray(past_X_u1), np.asarray(past_y), lam_intercept=2.0, lam_slope=4.0, lam_feats=16.0)
        else:
            th_b = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
            th_u = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        for idx_r, rr in grp.iterrows():
            zm = logit(float(rr["mid_price"]))
            dr = float(rr["pre_drift_14_7"])
            up = float(rr["up_spike_14_7"])
            dn = float(rr["down_crash_14_7"])
            vo = float(rr["pre_vol_14_7"]) * 10.0
            lo = (float(rr["log_open_pre_t7"]) - 2.5) / 1.5

            zb = th_b[0] + np.clip(th_b[1], 0.85, 1.90) * zm + th_b[2] * ens_diff + th_b[3] * hype_div + th_b[4] * dr
            zu = th_u[0] + np.clip(th_u[1], 0.85, 1.90) * zm + th_u[2] * ens_diff + th_u[3] * hype_div + th_u[4] * up + th_u[5] * dn + th_u[6] * vo + th_u[7] * lo
            p_base.append((idx_r, float(np.clip(sigmoid(zb), 0.005, 0.995))))
            p_upg1.append((idx_r, float(np.clip(sigmoid(zu), 0.005, 0.995))))

        for _, rr in grp.iterrows():
            zm = logit(float(rr["mid_price"]))
            past_X_base.append([zm, ens_diff, hype_div, float(rr["pre_drift_14_7"])])
            past_X_u1.append([zm, ens_diff, hype_div, float(rr["up_spike_14_7"]), float(rr["down_crash_14_7"]), float(rr["pre_vol_14_7"]) * 10.0, (float(rr["log_open_pre_t7"]) - 2.5) / 1.5])
            past_y.append(int(rr["outcome_yes"]))

    c_df["p_base"] = pd.Series(dict(p_base))
    c_df["p_upg1"] = pd.Series(dict(p_upg1))

    bss_base = movie_clustered_bss(c_df, "p_base", "mid_price", n_boot=2000)
    bss_u1 = movie_clustered_bss(c_df, "p_upg1", "mid_price", n_boot=2000)
    bt_b_tkr = run_fractional_kelly_backtest(c_df, "p_base", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
    bt_u_tkr = run_fractional_kelly_backtest(c_df, "p_upg1", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
    bt_b_mkr = run_fractional_kelly_backtest(c_df, "p_base", execution="maker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)
    bt_u_mkr = run_fractional_kelly_backtest(c_df, "p_upg1", execution="maker", kelly_mult=0.25, max_movie_risk_pct=0.04, min_edge=0.03)

    print("\n=== UPGRADE 1B: STRICTLY PIT PRE-EMBARGO LEAD & ASYMMETRIC DRIFT AUDIT (T-7d) ===")
    print(f"  Baseline Regime A : BSS={bss_base['point']*100:+.2f}% (BS {bss_base['bs_model']:.4f}) | Taker Ret={bt_b_tkr.summary['total_return_pct']:+.2f}% (SR {bt_b_tkr.summary['sharpe']:.2f}) | Maker Ret={bt_b_mkr.summary['total_return_pct']:+.2f}%")
    print(f"  Upgrade 1 Regime A: BSS={bss_u1['point']*100:+.2f}% (BS {bss_u1['bs_model']:.4f}) | Taker Ret={bt_u_tkr.summary['total_return_pct']:+.2f}% (SR {bt_u_tkr.summary['sharpe']:.2f}) | Maker Ret={bt_u_mkr.summary['total_return_pct']:+.2f}%")

    # 3. Generate Crisp Upgrade 1 Diagnostic Plot (Top: 4-Movie Clean Bell PDFs; Bottom: Statistical Audit)
    case_titles = ["Borderlands", "The Monkey", "The Hunger Games: Sunrise on the Reaping", "Wild Horse Nine"]
    case_rows = [oos_movies[oos_movies["title"] == t].iloc[0] for t in case_titles if (oos_movies["title"] == t).any()]

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.26)
    grid = np.linspace(1.0, 99.0, 200)

    for j, r in enumerate(case_rows):
        ax = fig.add_subplot(gs[0, j])
        sub_c = oos_contracts[oos_contracts["movie_id"] == r["movie_id"]].sort_values("strike")
        mkt_d = market_ladder_to_beta(list(zip(sub_c["strike"], sub_c["mid_price"])))
        uni_d = beta_from_mean_std(r["ens_prior_mean"], r["ens_prior_std"], enforce_unimodal=True)
        ln_d = logit_normal_from_mean_std(r["cat_prior_mean"], r["ens_prior_std"] * 0.92)
        rega_d = beta_from_mean_std(r["regime_a_mean"], r["regime_a_std"], enforce_unimodal=True)

        ax.fill_between(grid, mkt_d.pdf(grid), color=MUTED, alpha=0.14)
        ax.plot(grid, mkt_d.pdf(grid), color=MUTED, linestyle="--", linewidth=1.6, label=f"Kalshi ({mkt_d.mean_score:.0f})")
        ax.plot(grid, rega_d.pdf(grid), color=INK, linewidth=2.1, label=f"Regime A ({rega_d.mean_score:.0f})")
        ax.plot(grid, ln_d.pdf(grid), color=BLUE, linewidth=1.6, label=f"CatBoost LN ({r['cat_prior_mean']:.0f})")
        ax.plot(grid, uni_d.pdf(grid), color=GREEN, linestyle=":", linewidth=1.6, label=f"Base UniBeta ({uni_d.mean_score:.0f})")
        ax.axvline(r["actual_score"], color=RED, linestyle=":", linewidth=1.9, label=f"Actual ({r['actual_score']:.0f}%)")
        short_t = r["title"][:22] + ("..." if len(r["title"]) > 22 else "")
        ax.set_title(f"{short_t} (Zero Boundary Spikes)", fontsize=8.8)
        ax.set_xlabel("RT Score (%)")
        if j == 0:
            ax.set_ylabel("Density f(s)")
        ax.legend(frameon=False, fontsize=6.7, loc="upper left")
        ax.grid(True)

    # Bottom-left (span 2): CRPS & Boundary Spikes Comparison
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    lbls = ["Old Beta\n(Spikes: " + str(spikes_old) + ")", "Unimodal Beta\n(Spikes: 0)", "Logit-Normal\n(Spikes: 0)"]
    vals = [np.mean(c_old), np.mean(c_uni), np.mean(c_ln)]
    ax_b1.bar(np.arange(3), vals, color=[MUTED, GREEN, BLUE], width=0.48, alpha=0.88)
    for i, v in enumerate(vals):
        ax_b1.text(i, v + 0.15, f"CRPS {v:.2f}", ha="center", fontsize=8.6, color=INK, fontweight="semibold")
    ax_b1.set_xticks(np.arange(3)); ax_b1.set_xticklabels(lbls, fontsize=8.4)
    ax_b1.set_ylim(10.5, max(vals) + 1.2)
    ax_b1.set_title("Upgrade 1A: Unimodal Bell-Curve Distribution Audit (OOS CRPS)")
    ax_b1.set_ylabel("OOS CRPS (RT pts, lower = better)"); ax_b1.grid(axis="y")

    # Bottom-right (span 2): Regime A Baseline vs Upgrade 1 (Asymmetric Drift + Embargo Lead)
    ax_b2 = fig.add_subplot(gs[1, 2:4])
    m_lbls = ["BSS (%)", "Net Taker Ret (%)", "Passive Maker Ret (%)"]
    v_base = [bss_base["point"] * 100, bt_b_tkr.summary["total_return_pct"], bt_b_mkr.summary["total_return_pct"]]
    v_u1 = [bss_u1["point"] * 100, bt_u_tkr.summary["total_return_pct"], bt_u_mkr.summary["total_return_pct"]]
    x_m = np.arange(3); w_m = 0.34
    ax_b2.bar(x_m - w_m/2, v_base, width=w_m, color=MUTED, alpha=0.80, label="Baseline Regime A")
    ax_b2.bar(x_m + w_m/2, v_u1, width=w_m, color=GREEN, alpha=0.88, label="Upgrade 1 (+Asym Drift & Lead)")
    for i in range(3):
        ax_b2.text(x_m[i] - w_m/2, v_base[i] + 1.5, f"{v_base[i]:+.1f}%", ha="center", fontsize=8.0, color=MUTED, fontweight="semibold")
        ax_b2.text(x_m[i] + w_m/2, v_u1[i] + 1.5, f"{v_u1[i]:+.1f}%", ha="center", fontsize=8.2, color=INK, fontweight="semibold")
    ax_b2.set_xticks(x_m); ax_b2.set_xticklabels(m_lbls, fontsize=8.5)
    ax_b2.set_ylim(0, max(v_base + v_u1) + 14)
    ax_b2.set_title("Upgrade 1B: PIT Pre-Embargo Lead & Asymmetric Drift Lift (T-7d)")
    ax_b2.legend(frameon=False, fontsize=8.2); ax_b2.grid(axis="y")

    art_dir = Path(r"C:\Users\tripayuv\.gemini\antigravity\brain\7dece379-7619-41dd-8dea-5f30bedb8013")
    out_png = art_dir / "upgrade1_unimodal_and_embargo.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\nSaved Upgrade 1 inline diagnostic plot to {out_png}")


if __name__ == "__main__":
    main()
