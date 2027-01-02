"""Resize the same S3-NO Protected historical entries. Run via paper_rules_chart.py."""
from heapq import heappop, heappush
from itertools import groupby
import json
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import exit_engine as engine, stop_caps
else:
    import exit_engine as engine, stop_caps


def resize(data, quotes, trades, cap_pct):
    """Recompute half-Kelly leg weights and the film budget, both capped in 1/1000%."""
    cap = cap_pct * 1000
    cash = equity = engine.START
    pending, groups = [], []
    for (entry, _), legs in groupby(trades, lambda t: (t["entry_ts"], t["event_id"])):
        while pending and pending[0][0] < entry:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds - cost
        chosen = []
        for t in legs:
            quote = quotes[t["ticker"], entry]
            candidate = engine.grid._candidate(quote, False, "S3-NO", .03, .03, .50, cap, 35, 92, 6)
            if not candidate or candidate[3] != t["side"] or candidate[5] != round(t["price"]*100):
                raise ValueError(f"Entry changed for {t['ticker']}")
            chosen.append((t, candidate[1], candidate[4], candidate[5]))
        total = sum(x[1] for x in chosen)
        budget = min(cash, equity * min(total, cap) // 100000)
        orders = []
        for t, weight, probability, price in chosen:
            qty, fee = engine.order(budget * weight // total, price, 100000)
            if not qty or probability - (price + fee/qty)/100 < .03 - 1e-9:
                raise ValueError(f"Cannot preserve entry for {t['ticker']}")
            cost = qty * price + fee
            cash -= cost
            # The relative price trigger is size independent under the full-fill assumption.
            if t["exit_ts"] is not None:
                bid = round(t["exit_price"] * 100)
                heappush(pending, (t["exit_ts"], qty * bid - engine.fee(qty, bid), cost))
            else:
                heappush(pending, (t["label_ts"], qty * t["win"] * 100, cost))
            orders.append((dict(t, qty=qty, fee=fee/100), weight))
        groups.append((entry, total, orders))

    # Recompute all stops, fees and daily marks in the frozen engine with pre-sized orders.
    account = SimpleNamespace(**vars(data), groups={"S3-NO": groups})
    result, book = engine.replay(account, "S3-NO", "relative", 60, recycle=False, paths=True)
    fields = ("ticker", "entry_ts", "trigger_ts", "exit_ts", "exit_price")
    for original, replayed in zip(trades, book, strict=True):
        if any(original[k] != replayed[k] for k in fields):
            raise ValueError("Sizing changed trade timing")
    if cash + sum(p for _, p, _ in pending) != round(result["ending_equity"] * 100):
        raise ValueError("Sizing and replay cash disagree")
    result.pop("cash")
    return dict(result, film_cap_pct=cap_pct)


def build(data, scans, trades, baseline, stop_run):
    quotes = {(r.ticker, r.entry_ts): r for _, rows in scans for r in rows}
    rows = [resize(data, quotes, trades, cap) for cap in (3, 5, 6, 8, 10)]
    if rows[0]["nav"] != list(baseline):
        raise ValueError("3% sizing failed to reproduce the frozen daily path")
    report = dict(stop_run=stop_run, capital=engine.START//100, dates=data.dates, rows=rows)
    report["run_id"] = stop_caps.fingerprint(report)
    Path("data/protected_sizing.json").write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf8")
    return next(r["nav"] for r in rows if r["film_cap_pct"] == 6)
