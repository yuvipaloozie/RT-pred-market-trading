"""Abstract broker interface and paper-trading ledger with movie-level risk caps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class OrderRequest:
    event_ticker: str
    market_ticker: str
    side: str  # "YES" or "NO"
    price: float
    risk_dollars: float


@dataclass
class FillRecord:
    order: OrderRequest
    status: str
    reason: str = ""


class BrokerInterface(ABC):
    @abstractmethod
    def submit_order(self, order: OrderRequest) -> FillRecord:
        """Submit an order subject to risk limits."""


class PaperBroker(BrokerInterface):
    """In-memory / shadow execution broker enforcing per-movie risk caps."""

    def __init__(self, bankroll: float = 10_000.0, max_movie_risk_pct: float = 0.02) -> None:
        self.bankroll = bankroll
        self.max_movie_risk = bankroll * max_movie_risk_pct
        self.movie_exposure: Dict[str, float] = {}
        self.fills: List[FillRecord] = []

    def submit_order(self, order: OrderRequest) -> FillRecord:
        if order.side not in ("YES", "NO"):
            rec = FillRecord(order=order, status="REJECTED", reason="invalid_side")
            self.fills.append(rec)
            return rec
        used = self.movie_exposure.get(order.event_ticker, 0.0)
        if used + order.risk_dollars > self.max_movie_risk + 1e-9:
            rec = FillRecord(order=order, status="REJECTED", reason="movie_risk_cap_exceeded")
            self.fills.append(rec)
            return rec
        self.movie_exposure[order.event_ticker] = used + order.risk_dollars
        rec = FillRecord(order=order, status="FILLED")
        self.fills.append(rec)
        return rec
