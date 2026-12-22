"""Independent single-strike portfolios. Cash locked until venue settlement."""
from collections import defaultdict
from math import ceil, floor, isfinite

import numpy as np


def order(budget, price, depth):
    """All money in cents. Depth is a scenario parameter, never inferred from volume."""
    qty = min(budget // price, max(0, depth or 0))
    while qty:
        fee = ceil(7 * qty * price * (100-price) / 10000)
        if price * qty + fee <= budget:
            return qty, fee
        qty -= 1
    return 0, 0


def candidates(group, strategy):
    for r in group:
        if not 0 < r.yes_bid < r.yes_ask < 1 or r.yes_ask-r.yes_bid > .060001:
            continue
        p = r.p_m3 if strategy == "M3" else r.p_m2
        for side, prob, cost in [('NO', 1-p, 1-r.yes_bid), ('YES', p, r.yes_ask)]:
            price = round(cost*100)
            if not 35 <= price <= 92 or abs(cost*100-price)>1e-6:
                continue
            eff = cost + .07*cost*(1-cost)
            if strategy == 'NO':
                if side == 'NO':
                    yield -abs(price-50), .03, r, side, 1-r.mid_price, price
            elif isfinite(prob) and round(prob,4)-eff >= .03-1e-9:
                prob = round(prob,4)
                yield (prob-eff)/eff, min(.03, .15*(prob-eff)/(1-eff)), r, side, prob, price


def replay(rows, strategy, capital=2500, depth=100, slip=0, equal=False, strikes=1):
    groups = defaultdict(list)
    for r in rows:
        assert r.entry_ts < r.label_ts and r.outcome_yes in (0, 1)
        groups[int(r.entry_ts), r.event_id].append(r)
    if len({e for _,e in groups}) != len(groups):
        raise ValueError("Multiple entry times for one event")
    cash = equity = peak = capital*100
    max_dd = peak_locked = open_max = signals = requested = 0
    pending, trades = [], []

    def settle(now):
        nonlocal cash, equity, peak, max_dd
        while pending and pending[0]['label_ts'] < now:
            t = pending.pop(0)
            cash += t['qty']*100*t['win']
            equity += round(t['pnl']*100)
            if not pending or pending[0]['label_ts'] != t['label_ts']:
                peak = max(peak, equity)
                max_dd = max(max_dd, 100*(peak-equity)/peak)
            trades.append(dict(t, equity=equity/100))

    for (entry, ev), group in sorted(groups.items()):
        settle(entry)
        ranked = sorted(candidates(sorted(group, key=lambda x:x.strike), strategy),
                        key=lambda c:-c[0])[:strikes]
        if not ranked:
            continue
        signals += 1
        total = sum(round(c[1],5) for c in ranked)
        risk = min(cash, capital*3 if equal else equity*min(.03,total))
        for _, fraction, r, side, prob, quote in ranked:
            price = quote + slip
            if price >= 100:
                continue
            budget = floor(risk * round(fraction,5) / total + 1e-9)
            if strategy != "NO":
                base_qty, base_fee = order(budget, quote, depth)
                if base_qty and prob-(quote+base_fee/base_qty)/100 < .03-1e-9:
                    continue
            requested += order(budget, price, budget)[0]
            qty, fee = order(budget, price, depth)
            if not qty:
                continue
            stake = qty*price+fee
            cash -= stake
            assert cash >= 0
            peak_locked = max(peak_locked, equity-cash)
            win = int(bool(r.outcome_yes) == (side == 'YES'))
            pnl = qty*100*win-stake
            pending.append(dict(event_id=ev, movie_id=r.movie_id, title=r.title, ticker=r.ticker,
                strike=float(r.strike), side=side, entry_ts=entry, close_ts=int(r.close_ts),
                label_ts=int(r.label_ts), price=price/100, fee=fee/(100*qty), qty=qty,
                stake=stake/100, pnl=pnl/100, win=win, prob=float(prob), realized_roi=pnl/stake))
            pending.sort(key=lambda t:(t['label_ts'],t['event_id']))
            open_max = max(open_max, len(pending))
    settle(float('inf'))
    assert cash == equity
    n = len(trades)
    return dict(strategy=strategy, capital=capital, depth=depth, slip=slip, equal=equal,
        films=len({t["event_id"] for t in trades}), opportunities=len(groups), signals=signals, n_trades=n, wins=sum(t['win'] for t in trades),
        contracts=sum(t['qty'] for t in trades), requested=requested, max_open=open_max,
        peak_locked=peak_locked/100, ending_equity=equity/100, return_pct=equity/capital-100,
        max_dd_pct=max_dd, avg_roi_pct=sum(t['realized_roi'] for t in trades)*100/max(n,1),
        capital_days=sum(t['stake']*(t['label_ts']-t['entry_ts'])/86400 for t in trades)), trades


def paired(rows, full, control):
    """Paired dollars per eligible event, including abstentions. Monday UTC clusters."""
    weeks = defaultdict(set)
    for r in rows:
        weeks[(int(r.close_ts)//86400+3)//7].add(r.event_id)
    delta = defaultdict(float)
    for sign, trades in [(1,full),(-1,control)]:
        for t in trades:
            delta[t['event_id']] += sign*t['pnl']
    x = np.array([[sum(delta[e] for e in sorted(events)),len(events)] for events in weeks.values()])
    draws = x[np.random.default_rng(612).integers(len(x),size=(10000,len(x)))].sum(axis=1)
    return dict(weeks=len(x), mean=x[:,0].sum()/x[:,1].sum(),
                ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist())
