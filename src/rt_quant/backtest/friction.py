"""Execution friction models for Kalshi and Polymarket binary contracts."""

from __future__ import annotations


def kalshi_taker_fee(price: float) -> float:
    """Standard Kalshi taker fee per $1 notional contract: 0.07 * p * (1 - p)."""
    p = min(max(price, 0.0), 1.0)
    return 0.07 * p * (1.0 - p)


def contract_roi(
    *,
    side: str,
    outcome_yes: int,
    mid: float,
    yes_bid: float,
    yes_ask: float,
    execution: str = "taker",
) -> float:
    """Return on capital risked ($1 basis) under mid, passive maker, or aggressive taker execution."""
    if side not in ("YES", "NO"):
        raise ValueError(f"Invalid side: {side}")
    if execution not in ("mid", "maker", "taker"):
        raise ValueError(f"Invalid execution mode: {execution}")

    if side == "YES":
        cost = {"mid": mid, "maker": yes_bid, "taker": yes_ask}[execution]
        payoff = float(outcome_yes)
    else:
        cost = {"mid": 1.0 - mid, "maker": 1.0 - yes_ask, "taker": 1.0 - yes_bid}[execution]
        payoff = float(1 - outcome_yes)

    cost = min(max(cost, 0.01), 0.99)
    fee = kalshi_taker_fee(cost) if execution == "taker" else 0.0
    return (payoff - cost - fee) / cost
