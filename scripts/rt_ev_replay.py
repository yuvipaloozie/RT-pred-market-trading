"""Offline T-14 through T-5 two-sided expected value replay.

The published execution engine handles cash, fees, stops and marked equity.
Only the per-scan probabilities, side availability and compatible strike pairs vary.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import rt_final_accounts as accounts, rt_window_replay as replay

engine = accounts.engine
NAMES = ("A2-Protected", "S3-NO", "S3-EV", "S3-Adaptive", "S3-Conservative")


def _vector(panel, values):
    if isinstance(values, pd.Series) and not panel.index.equals(values.index):
        raise ValueError("Misaligned forecast index")
    v = np.asarray(values, dtype=float)
    if v.shape != (len(panel),) or not np.all((v >= 0) & (v <= 1)):
        raise ValueError("One valid probability or uncertainty required per quote")
    return v


def prepare(panel, name, probabilities=None, uncertainty=None):
    if name not in NAMES or not panel.horizon_days.between(5, 14).all():
        raise ValueError("Unknown strategy or invalid horizon")
    if name == "S3-Conservative" and uncertainty is None:
        raise ValueError("Missing uncertainty estimate")
    if name in ("S3-Adaptive", "S3-Conservative") and "adapt_last_ts" in panel:
        if not (panel.adapt_last_ts < panel.entry_ts).all():
            raise ValueError("Adaptive inputs include unsettled labels")
    if name == "A2-Protected":
        p = (panel.yes_bid + panel.yes_ask) / 2
    elif probabilities is not None:
        p = _vector(panel, probabilities)
    elif name == "S3-Adaptive":
        raise ValueError("Missing adaptive probabilities")
    else:
        p = panel.p_s3
    u = _vector(panel, uncertainty) if name == "S3-Conservative" else 0.
    current = panel.assign(p_s3=p, ev_uncertainty=u)
    data, scans = replay._prepare(current, replay.calendar(panel), 24, False)
    for _, rows in scans:
        for r in rows:
            key = (r.ticker, "YES")
            data.forecasts[key].append((r.entry_ts, round(float(r.p_s3), 4)))
            if key not in data.bids:
                times, prices = data.bars[r.ticker]
                data.bids[key] = []
                for ts in times:
                    bid = 100 * prices[ts][0]
                    if abs(bid-round(bid)) > 1e-6:
                        raise ValueError("Sub-cent YES bid")
                    if bid > 0:
                        data.bids[key].append((ts, round(bid)))
    return data, scans


def _choose(rows, strategy):
    """Reduce edge by uncertainty before ranking and applying half Kelly.

    Moving toward the midpoint subtracts the same penalty from whichever
    side can have positive edge. Never allow a penalty to flip the trade.
    """
    ranked = []
    for r in rows:
        if r.ev_uncertainty:
            mid = (r.yes_bid+r.yes_ask)/2
            p = max(mid, r.p_s3-r.ev_uncertainty) if r.p_s3 > mid else min(mid, r.p_s3+r.ev_uncertainty)
            r = r._replace(p_s3=p)
        c = engine.grid._candidate(r, strategy=="A2", strategy, .03, .03, .50, 3000, 35, 92, 6)
        if c:
            ranked.append(c)
    ranked.sort(key=lambda c: (-c[0], c[2].strike, c[2].ticker))
    if not ranked:
        return []
    first, side = ranked[0][2:4]
    for c in ranked[1:]:
        second, other = c[2:4]
        if second.strike == first.strike:
            continue
        # Both legs must be capable of winning on the same final film score.
        if side == other or (first.strike < second.strike) == (side == "YES"):
            return [first, second]
    return [first]


def simulate(data, scans, name, depth=100000):
    if name not in NAMES or type(depth) is not int or depth < 1:
        raise ValueError("Invalid strategy or depth")
    strategy = "A2" if name == "A2-Protected" else name
    selected = [(key, _choose(rows, strategy)) for key,rows in scans]
    groups, paths = [], {}

    def capture(account, strategy, *args, **kwargs):
        groups.extend(account.groups[strategy])
        metrics, trades = engine.replay(account, strategy, *args, paths=True, **kwargs)
        paths.update(metrics)
        return metrics, trades

    def order(budget, price, requested):
        return engine.order(budget, price, min(depth, requested))

    adapter = SimpleNamespace(**{**vars(engine), "replay":capture, "order":order})
    _, _, trades = replay.audit.stop_caps.plan(adapter, data, selected, strategy, 50, 100, True)
    lookup = {(r.ticker,r.entry_ts):r for _,rows in scans for r in rows}
    for t in trades:
        r = lookup[t["ticker"], t["entry_ts"]]
        price = t["price"]
        edge = (r.p_s3 if t["side"]=="YES" else 1-r.p_s3)-price-.07*price*(1-price)
        t.update(strategy=name, p_yes=r.p_s3, horizon_days=r.horizon_days, raw_edge=edge,
                 uncertainty=r.ev_uncertainty, adjusted_edge=edge-r.ev_uncertainty)
    metrics = accounts._summarize(paths, trades, scans)
    metrics.update(dates=data.dates, strategy=name, worse=None)
    if depth == 100000:
        if accounts._slip(groups, trades, 3000, 0) != paths["net_pnl"]:
            raise ValueError("Slippage reference did not match")
        metrics["worse"] = accounts._slip(groups, trades, 3000, 2)
    return metrics, trades


def run(panel, name, probabilities=None, uncertainty=None, depth=100000):
    data, scans = prepare(panel, name, probabilities, uncertainty)
    return simulate(data, scans, name, depth)

