"""Historical daily scans. Each independent portfolio enters a film at most once.

Inputs contain as-of estimates and a historical embargo proxy, not verified live
reviews. Settlement releases cash only for decisions strictly after label_ts.
Prices and fees are in dollars in output, integer cents during execution.
"""
from collections import defaultdict
from itertools import groupby
from math import isfinite
from types import SimpleNamespace

from rt_quant.backtest.phase6 import order

STRATEGIES = ("A1", "A2", "S3-1", "S3-2", "S3-L")


def _candidate(r, baseline):
    bid, ask = float(r.yes_bid), float(r.yes_ask)
    if not (r.embargo_proxy_ok is True and 0 < bid < ask < 1 and ask-bid <= .06000001):
        return
    if not isfinite(r.strike) or not 0 <= r.entry_ts-r.snapshot_ts <= 86400:
        return
    cost = 1-bid
    side = "NO"
    if baseline:
        prob = 1-(bid+ask)/2
    else:
        if not 0 <= r.p_s3 <= 1:
            return
        prob = 1-r.p_s3
        # 13282a8 live_s3 selects the side on dollar edge, then ranks
        # eligible strikes by expected return per dollar of all-in cost.
        if r.p_s3-ask-.07*ask*(1-ask) > prob-cost-.07*cost*(1-cost)+1e-12:
            side, prob, cost = "YES", r.p_s3, ask
    price = round(cost*100)
    if not 35 <= price <= 92 or abs(price-cost*100) > 1e-6:
        return
    eff = cost+.07*cost*(1-cost)
    if baseline:
        rank, weight = -abs(price-50), 3000
    else:
        if prob-eff < .03-1e-9:
            return
        rank = round((prob-eff)/eff, 4)
        prob = round(prob, 4)
        if prob-eff < .03-1e-9:
            return
        weight = min(3000, round(15000*(prob-eff)/(1-eff)))
    return rank, weight, r, side, float(prob), price


def replay(rows, strategy, capital=10000, depth=100000, slip=0):
    """Return summary and settlement-ordered ledger. Slip is adverse cents after selection."""
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    if not (isinstance(depth, int) and depth >= 0 and isinstance(slip, int) and slip >= 0
            and capital > 0 and round(capital*100) == capital*100):
        raise ValueError("Expected nonnegative integer depth and slippage, positive dollar capital")
    if hasattr(rows, "itertuples"):
        rows = rows.itertuples(index=False)
    scans = defaultdict(list)
    events, seen = set(), set()
    for r in rows:
        if isinstance(r, dict):
            r = SimpleNamespace(**r)
        if not 5 <= r.horizon_days <= 14:
            continue
        if not (isfinite(r.entry_ts) and isfinite(r.label_ts) and
                r.entry_ts < r.close_ts and r.entry_ts < r.label_ts and r.outcome_yes in (0, 1)):
            raise ValueError(f"Invalid settlement for {r.ticker}")
        for field in ("film_train_ts", "s3_train_ts", "max_train_ts"):
            if hasattr(r, field) and not getattr(r, field) < r.entry_ts:
                raise ValueError(f"Late {field} for {r.ticker}")
        key = (r.event_id, r.entry_ts, r.strike)
        if key in seen:
            raise ValueError(f"Repeated event/scan/strike {key}")
        seen.add(key)
        events.add(r.event_id)
        scans[r.entry_ts, r.event_id].append(r)

    cash = equity = peak = round(capital*100)
    locked = max_open = requested = max_dd = 0
    entered, signals = set(), set()
    pending, trades = [], []
    baseline = strategy.startswith("A")
    limit = 1 if strategy in ("A1", "S3-1") else 2

    def settle(now):
        nonlocal cash, equity, peak, max_dd
        due = [t for t in pending if t["label_ts"] < now]
        pending[:] = [t for t in pending if t["label_ts"] >= now]
        for _, group in groupby(sorted(due, key=lambda t:t["label_ts"]), key=lambda t:t["label_ts"]):
            for t in group:
                cash += 100*t["qty"]*t["win"]
                equity += round(100*t["pnl"])
                trades.append(dict(t, equity=equity/100))
            peak = max(peak, equity)
            max_dd = max(max_dd, 100*(peak-equity)/peak)

    for (entry, event), group in sorted(scans.items()):
        if event in entered:
            continue
        settle(entry)
        candidates = [c for r in group if (c := _candidate(r, baseline))]
        ranked = sorted(candidates, key=lambda c:(-c[0], c[2].strike, c[2].ticker))[:limit]
        if not ranked:
            continue
        signals.add(event)
        total = sum(c[1] for c in ranked)
        # 100,000 units of weight represent the full account. A2 shares one
        # flat 3% budget. S3-L retains both raw capped fractional Kelly sizes.
        cap = 6000 if strategy == "S3-L" else 3000
        risk = min(cash, equity*min(total, cap)//100000)
        for _, weight, r, side, prob, quote in ranked:
            budget = risk*weight//total
            price = quote+slip
            if price >= 100:
                continue
            if not baseline:
                q, fee = order(budget, quote, depth)
                if not q or prob-(quote+fee/q)/100 < .03-1e-9:
                    continue
            requested += order(budget, price, budget)[0]
            qty, fee = order(budget, price, depth)
            if not qty:
                continue
            stake = qty*price+fee
            cash -= stake
            assert cash >= 0
            entered.add(event)
            locked = max(locked, equity-cash)
            win = int(bool(r.outcome_yes) == (side == "YES"))
            pnl = qty*100*win-stake
            pending.append(dict(strategy=strategy, event_id=event, movie_id=r.movie_id,
                title=r.title, ticker=r.ticker, strike=float(r.strike), side=side,
                entry_ts=int(entry), label_ts=int(r.label_ts), close_ts=int(r.close_ts),
                horizon_days=int(r.horizon_days), entry_days=int(r.horizon_days),
                snapshot_ts=int(r.snapshot_ts), quote=quote/100, price=price/100,
                fee=fee/100, fee_per_contract=fee/(qty*100), qty=qty, stake=stake/100,
                prob=prob, pnl=pnl/100, win=win, realized_roi=pnl/stake))
            max_open = max(max_open, len(pending))
    settle(float("inf"))
    assert cash == equity
    films = defaultdict(int)
    for t in trades:
        films[t["event_id"]] += round(100*t["pnl"])
    net = sum(films.values())
    assert round(capital*100)+net == equity
    return dict(strategy=strategy, capital=capital, depth=depth, slip=slip, equal=False,
        opportunities=len(events), signals=len(signals), films=len(films), n_trades=len(trades),
        film_wins=sum(p > 0 for p in films.values()), wins=sum(t["win"] for t in trades),
        contracts=sum(t["qty"] for t in trades), requested=requested, max_open=max_open,
        peak_locked=locked/100, ending_equity=equity/100, net_pnl=net/100,
        return_pct=net/capital, max_dd_pct=max_dd,
        avg_roi_pct=100*sum(t["realized_roi"] for t in trades)/max(1,len(trades)),
        capital_days=sum(t["stake"]*(t["label_ts"]-t["entry_ts"])/86400 for t in trades)), trades
