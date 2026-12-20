"""Net-of-fee Fractional-Kelly backtest engine with comonotonic movie risk caps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .bootstrap import movie_clustered_bootstrap
from .friction import kalshi_taker_fee


def binary_kelly_fraction(p_true: float, ask_price: float, fee: float = 0.0) -> float:
    """Exact net-of-fee Kelly fraction for a $1-payoff binary contract.

    With effective cost c = ask_price + fee in (0, 1):
      E[log(1 + f * (1 - c)/c)] * p + E[log(1 - f)] * (1 - p)
    is maximized at f* = (p - c) / (1 - c) when p > c, else 0.
    """
    c = float(np.clip(ask_price + fee, 0.01, 0.995))
    p = float(np.clip(p_true, 0.0, 1.0))
    if p <= c or c >= 0.995:
        return 0.0
    return float(max(0.0, (p - c) / (1.0 - c)))


@dataclass
class KellyBacktestResult:
    summary: Dict[str, float]
    trades: pd.DataFrame


def run_fractional_kelly_backtest(
    contracts_df: pd.DataFrame,
    model_prob_col: str,
    execution: str = "taker",
    kelly_mult: float = 0.25,
    max_movie_risk_pct: float = 0.03,
    min_edge: float = 0.03,
    min_price: float = 0.08,
    max_price: float = 0.92,
    initial_bankroll: float = 10_000.0,
) -> KellyBacktestResult:
    """Run strictly chronological net-of-fee fractional-Kelly backtest (1 best strike/movie).

    Selecting at most one highest-EV strike per movie respects the comonotonic strike
    ladder structure and enforces hard per-movie risk caps (`max_movie_risk_pct`).
    """
    if execution not in ("mid", "maker", "taker"):
        raise ValueError(f"Invalid execution mode: {execution}")

    df = contracts_df.dropna(subset=[model_prob_col, "mid_price", "outcome_yes"]).copy()
    df = df.sort_values(["close_ts", "event_id", "strike"]).reset_index(drop=True)

    bankroll = float(initial_bankroll)
    peak_bankroll = bankroll
    max_dd = 0.0
    trade_rows: list[dict] = []

    for (close_ts, event_id), grp in df.groupby(["close_ts", "event_id"], sort=True):
        best_cand = None
        for _, r in grp.iterrows():
            p_mod = float(np.clip(r[model_prob_col], 0.005, 0.995))
            mid = float(np.clip(r["mid_price"], 0.01, 0.99))
            bid = float(np.clip(r.get("yes_bid", max(0.01, mid - 0.015)), 0.01, 0.99))
            ask = float(np.clip(r.get("yes_ask", min(0.99, mid + 0.015)), 0.01, 0.99))
            y = int(r["outcome_yes"])

            # Evaluate both YES and NO sides
            candidates = [
                (
                    "YES",
                    p_mod,
                    {"mid": mid, "maker": bid, "taker": ask}[execution],
                    float(y),
                ),
                (
                    "NO",
                    1.0 - p_mod,
                    {"mid": 1.0 - mid, "maker": 1.0 - ask, "taker": 1.0 - bid}[execution],
                    float(1 - y),
                ),
            ]
            for side, p_side, raw_cost, payoff in candidates:
                cost = float(np.clip(raw_cost, 0.01, 0.99))
                if not (min_price <= cost <= max_price):
                    continue
                fee = kalshi_taker_fee(cost) if execution == "taker" else 0.0
                eff_cost = cost + fee
                edge = p_side - eff_cost
                if edge < min_edge:
                    continue
                ev_roi = edge / eff_cost
                f_star = binary_kelly_fraction(p_side, cost, fee)
                if best_cand is None or ev_roi > best_cand["ev_roi"]:
                    best_cand = {
                        "close_ts": int(close_ts),
                        "event_id": str(event_id),
                        "title": str(r.get("title", event_id)),
                        "strike": float(r["strike"]),
                        "side": side,
                        "model_prob": p_side,
                        "market_mid_side": mid if side == "YES" else 1.0 - mid,
                        "exec_cost": cost,
                        "fee": fee,
                        "eff_cost": eff_cost,
                        "edge": edge,
                        "ev_roi": ev_roi,
                        "kelly_full": f_star,
                        "payoff": payoff,
                    }

        if best_cand is None:
            continue

        stake_frac = min(float(max_movie_risk_pct), float(kelly_mult) * best_cand["kelly_full"])
        if stake_frac <= 1e-5:
            continue
        stake_usd = bankroll * stake_frac
        n_contracts = stake_usd / best_cand["eff_cost"]
        pnl_usd = n_contracts * (best_cand["payoff"] - best_cand["eff_cost"])
        realized_roi = (best_cand["payoff"] - best_cand["eff_cost"]) / best_cand["eff_cost"]

        bankroll += pnl_usd
        peak_bankroll = max(peak_bankroll, bankroll)
        dd = (peak_bankroll - bankroll) / max(peak_bankroll, 1e-9)
        max_dd = max(max_dd, dd)

        best_cand["stake_frac"] = stake_frac
        best_cand["stake_usd"] = stake_usd
        best_cand["pnl_usd"] = pnl_usd
        best_cand["realized_roi"] = realized_roi
        best_cand["bankroll_after"] = bankroll
        best_cand["drawdown"] = dd
        best_cand["win"] = int(best_cand["payoff"] > 0.5)
        trade_rows.append(best_cand)

    trades_df = pd.DataFrame(trade_rows)
    if trades_df.empty:
        return KellyBacktestResult(
            summary={
                "execution": execution,
                "n_trades": 0,
                "win_rate": 0.0,
                "total_return_pct": 0.0,
                "avg_roi_pct": 0.0,
                "sharpe": 0.0,
                "max_drawdown_pct": 0.0,
                "final_bankroll": initial_bankroll,
                "roi_p_val": 1.0,
            },
            trades=trades_df,
        )

    rois = trades_df["realized_roi"].to_numpy(dtype=float)
    std_roi = float(np.std(rois, ddof=1)) if len(rois) > 1 else 0.0
    sharpe = (
        float(np.mean(rois) / std_roi * math.sqrt(len(rois)))
        if std_roi > 1e-9
        else 0.0
    )
    groups = {str(r["event_id"]): [float(r["realized_roi"])] for _, r in trades_df.iterrows()}
    boot = movie_clustered_bootstrap(
        groups, lambda g: float(np.mean([v[0] for v in g.values()])), n_boot=2000, seed=42
    )

    summary = {
        "execution": execution,
        "n_trades": int(len(trades_df)),
        "win_rate": float(trades_df["win"].mean()),
        "total_return_pct": float((bankroll / initial_bankroll - 1.0) * 100.0),
        "avg_roi_pct": float(np.mean(rois) * 100.0),
        "roi_ci_low_pct": float(boot["ci_low"] * 100.0),
        "roi_ci_high_pct": float(boot["ci_high"] * 100.0),
        "roi_p_val": float(boot["p_val"]),
        "sharpe": sharpe,
        "max_drawdown_pct": float(max_dd * 100.0),
        "final_bankroll": float(bankroll),
    }
    return KellyBacktestResult(summary=summary, trades=trades_df)
