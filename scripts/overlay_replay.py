"""Independent film-model sizing on frozen A2 selections, plus NO-only S3."""
from collections import defaultdict
from itertools import groupby
from math import floor, isfinite
from types import SimpleNamespace

from rt_quant.backtest.phase6 import order

if __package__:
    from . import dynamic_replay as dynamic
else:
    import dynamic_replay as dynamic

STRATEGIES = ("A2", "Light", "Half", "Steps", "S3-NO")


def size_factor(strategy, gap):
    """Gap in cents, measured before order rounding and adverse slippage."""
    if gap is None or strategy == "A2":
        return 1.
    if strategy == "Steps":
        return .5 if gap > 30+1e-7 else .75 if gap > 10+1e-7 else 1.
    if gap > 20+1e-7:
        return .75 if strategy == "Light" else .5
    return 1.


def _gap(r, quote):
    if getattr(r, "film_cold", getattr(r, "film_train_n", 1) == 0):
        return None
    if not 0 <= r.p_film_yes <= 1:
        raise ValueError(f"Invalid film forecast for {r.ticker}")
    return float(100*(quote+.07*quote*(1-quote)-(1-r.p_film_yes)))


def _no_only(rows, capital, depth, slip):
    # Mask YES candidates before the first-eligible scan and rank, preserving
    # every original row for timeline validation and opportunity accounting.
    def mask(r):
        c = dynamic._candidate(r, False)
        if c and c[3] == "YES":
            fields = r._asdict() if hasattr(r, "_asdict") else vars(r)
            return SimpleNamespace(**dict(fields, p_s3=float("nan")))
        return r
    summary, trades = dynamic.replay(map(mask, rows), "S3-2", capital, depth, slip)
    summary.update(strategy="S3-NO", reduced=0)
    for t in trades:
        assert t["side"] == "NO"
        t.update(strategy="S3-NO", gap_cents=None, multiplier=1., fraction=None)
    return summary, trades


def replay(rows, strategy, capital=10000, depth=100000, slip=0, multiplier=1.):
    """Return settlement-ordered trades. Use A2 with a constant multiplier as control."""
    if strategy not in STRATEGIES or not 0 <= multiplier <= 1 or (strategy != "A2" and multiplier != 1):
        raise ValueError((strategy, multiplier))
    if hasattr(rows, "itertuples"):
        rows = rows.itertuples(index=False)
    rows = [SimpleNamespace(**r) if isinstance(r, dict) else r for r in rows]
    if strategy == "S3-NO":
        return _no_only(rows, capital, depth, slip)
    summary, baseline = dynamic.replay(rows, "A2", capital, depth, slip)
    lookup = defaultdict(dict)
    for r in rows:
        lookup[r.entry_ts, r.event_id][r.ticker] = r
    schedule = defaultdict(list)
    for t in baseline:
        key = t["entry_ts"], t["event_id"]
        r = lookup[key][t["ticker"]]
        gap = _gap(r, t["quote"]) if hasattr(r, "p_film_yes") else None
        if strategy != "A2" and not hasattr(r, "p_film_yes"):
            raise ValueError("Missing independent film forecast column")
        factor = size_factor(strategy, gap)*multiplier
        schedule[key].append(dict(t, strategy=strategy, gap_cents=gap, multiplier=factor))

    # Freeze only timing and selection. Recompute equity and cash independently
    # for each overlay. A reduced leg never increases its sibling's budget.
    cash = equity = peak = round(capital*100)
    locked = max_open = requested = max_dd = 0
    pending, trades = [], []

    def settle(now):
        nonlocal cash, equity, peak, max_dd
        due = sorted((t for t in pending if t["label_ts"] < now),key=lambda t:t["label_ts"])
        pending[:] = [t for t in pending if t["label_ts"] >= now]
        for _, group in groupby(due, key=lambda t:t["label_ts"]):
            for t in group:
                cash += 100*t["qty"]*t["win"]
                equity += round(100*t["pnl"])
                trades.append(dict(t, equity=equity/100))
            peak = max(peak, equity)
            max_dd = max(max_dd, 100*(peak-equity)/peak)

    for (entry, event), legs in sorted(schedule.items()):
        settle(entry)
        # A selected but unfilled second leg still owns its half of the budget.
        slots = 2 if len(legs)==2 else min(2, sum(
            dynamic._candidate(r,True) is not None for r in lookup[entry,event].values()))
        normal = min(cash, equity*3//100)//slots
        for t in legs:
            budget = floor(normal*t["multiplier"]+1e-9)
            price = round(t["price"]*100)
            requested += order(budget, price, budget)[0]
            qty, fee = order(budget, price, depth)
            if not qty:
                continue
            stake = qty*price+fee
            cash -= stake
            assert cash >= 0
            locked = max(locked, equity-cash)
            pnl = qty*100*t["win"]-stake
            pending.append(dict(t, fraction=.03*t["multiplier"]/slots,
                qty=qty, fee=fee/100, fee_per_contract=fee/(100*qty), stake=stake/100,
                pnl=pnl/100, realized_roi=pnl/stake))
            max_open = max(max_open,len(pending))
    settle(float("inf"))
    films = defaultdict(int)
    for t in trades:
        films[t["event_id"]] += round(t["pnl"]*100)
    net = sum(films.values())
    assert cash == equity == round(capital*100)+net
    if strategy == "A2" and multiplier == 1:
        assert [{k:t[k] for k in old} for old,t in zip(baseline,trades)] == baseline
    n = len(trades)
    summary.update(strategy=strategy, multiplier=multiplier,
        films=len(films), n_trades=n, film_wins=sum(p>0 for p in films.values()),
        wins=sum(t["win"] for t in trades), contracts=sum(t["qty"] for t in trades),
        requested=requested, max_open=max_open, peak_locked=locked/100,
        ending_equity=equity/100, net_pnl=net/100, return_pct=net/capital, max_dd_pct=max_dd,
        reduced=sum(t["multiplier"]<1 for t in trades),
        avg_roi_pct=100*sum(t["realized_roi"] for t in trades)/max(1,n),
        capital_days=sum(t["stake"]*(t["label_ts"]-t["entry_ts"])/86400 for t in trades))
    return summary,trades
