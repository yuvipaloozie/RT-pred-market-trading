"""Stress historical S3 fills after selection. No live calls or ledger writes.

Keep the original quoted entry, half-Kelly allocation weights, tickers and 60%
trigger times. Charge an adverse price on each actual fill, resize for the
remaining cash and recompute fees. This conditional comparison assumes full
execution of the resized order. It does not model depth, order cancellation,
rechecking the 3¢ threshold or placing different stops after a worse fill.
"""
from heapq import heappop, heappush
from types import SimpleNamespace

import numpy as np

from . import rt_ml_replay as replay

audit = replay.audit
engine = audit.engine
CASES = {"base": (0, 0), "entry1": (1, 0), "entry2": (2, 0),
         "stop1": (0, 1), "slip1": (1, 1), "slip2": (2, 1)}


def _plan(data, scans):
    """Capture the original half-Kelly split, including any unfilled sibling."""
    groups, paths = [], {}

    def capture(account, strategy, *args, **kwargs):
        groups.extend(account.groups[strategy])
        metrics, trades = engine.replay(account, strategy, *args, paths=True, **kwargs)
        paths.update(metrics)
        return metrics, trades

    adapter = SimpleNamespace(**{**vars(engine), "replay": capture})
    _, _, book = audit.stop_caps.plan(adapter, data, scans, replay.REFERENCE, 50, 100, True)
    audit.reconcile(data, scans, paths, book, stop=True)
    return groups, paths, book


def _reprice(data, groups, entry_slip, stop_slip):
    """Cents internally. Credit each sale or settlement only strictly after it occurs."""
    if (entry_slip, stop_slip) not in CASES.values():
        raise ValueError("Unrecognized execution case")
    cash = equity = engine.START
    pending, orders = [], []
    n = len(data.dates)
    flows, marks = np.zeros(n, dtype=np.int64), np.zeros(n)
    fees_in = fees_out = contracts = exits = pnl = 0
    previous = data.day0*engine.DAY
    for entry, total, legs in groups:
        if entry < previous or not 0 < sum(w for _, w in legs) <= total:
            raise ValueError("Invalid entry order or film weights")
        previous = entry
        while pending and pending[0][0] < entry:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds-cost
        budget = min(cash, equity*min(total, 3000)//100000)
        for trade, weight in legs:
            if not (trade["entry_ts"] == entry < min(trade["close_ts"], trade["label_ts"])
                    and 0 <= entry-trade["snapshot_ts"] <= engine.DAY and weight > 0):
                raise ValueError("Invalid trade clock or allocation")
            paid = round(trade["price"]*100) + entry_slip
            qty, fee = engine.order(budget*weight//total, paid, 100000)
            if qty == 0:
                raise ValueError("Cannot fund all frozen signals")
            cost = qty*paid + fee
            cash -= cost
            if cash < 0 or fee != engine.fee(qty, paid):
                raise ValueError("Entry did not reconcile")
            trigger = engine.signal(data, trade, "relative", 60, qty)[0]
            ts, sold, px, charge = engine.fill(data, trade, trigger, "relative", qty, stop_slip, 1, 100000)
            if sold and (sold != qty or ts <= trigger or charge != engine.fee(qty, px)):
                raise ValueError("Unexpected stop fill")
            end = ts if sold else trade["label_ts"]
            proceeds = sold*px-charge if sold else qty*100*trade["win"]
            heappush(pending, (end, proceeds, cost))
            a, b = entry//engine.DAY-data.day0, end//engine.DAY-data.day0
            if not 0 <= a <= b < n:
                raise ValueError("Order outside valuation calendar")
            flows[a] -= cost
            flows[b] += proceeds
            for i in range(a, b):
                when = (data.day0+i+1)*engine.DAY-1
                marks[i] += qty*engine.daily.mark(data.bars[trade["ticker"]], when, trade)[0]
            fees_in += fee
            fees_out += charge
            contracts += qty
            exits += int(bool(sold))
            pnl += proceeds-cost
            orders.append((trade["ticker"], entry, qty, trigger, ts))
    end_cash = cash + sum(proceeds for _, proceeds, _ in pending)
    balances = (engine.START+np.cumsum(flows))/100
    nav = np.round(balances+marks, 6)
    if min(balances) < 0 or round(nav[-1]*100) != end_cash or end_cash != engine.START+pnl:
        raise ValueError("Daily and event cash disagree")
    daily = engine.daily.metrics(nav, balances, data.dates)
    result = dict(ending_equity=end_cash/100, net_pnl=pnl/100, return_pct=daily["return_pct"],
                  max_dd_pct=daily["max_dd_pct"], sharpe=daily["sharpe"], films=len(groups),
                  n_trades=len(orders), contracts=contracts, exited=exits,
                  entry_fees=fees_in/100, exit_fees=fees_out/100)
    return result, orders, nav.tolist(), balances.tolist()


def _cases(data, scans):
    groups, paths, book = _plan(data, scans)
    results = {}
    for case, slip in CASES.items():
        result, orders, nav, cash = _reprice(data, groups, *slip)
        if len(book) != len(orders) or any(
            (ticker, entry, trigger, sale) != (t["ticker"], t["entry_ts"], t["trigger_ts"], t["exit_ts"])
            or (case == "base" and qty != t["qty"])
            for (ticker, entry, qty, trigger, sale), t in zip(orders, book)
        ):
            raise ValueError("Execution stress changed frozen decisions")
        if case == "base" and (nav != paths["nav"] or cash != paths["cash"]
                               or any(v != paths[k] for k, v in result.items())):
            raise ValueError("Zero-slippage replay failed to match canonical account")
        results[case] = result
    return results


def run(panel, forecasts):
    """Aligned full-panel YES probabilities. Include the reference exactly once."""
    if not __debug__:
        raise RuntimeError("Timing audit requires assertions")
    canonical = engine.grid.load_rows()
    aligned = {k: replay._align(panel, canonical, v) for k, v in forecasts.items()}
    reference = aligned.pop(replay.REFERENCE, canonical.p_s3)
    np.testing.assert_allclose(reference, canonical.p_s3, atol=1e-10, rtol=0)
    output = {}
    for k, probs in [(replay.REFERENCE, canonical.p_s3), *aligned.items()]:
        rows = list(canonical.assign(p_s3=probs).itertuples(index=False))
        if k == replay.REFERENCE:
            audit.verify_settlements(rows)
        output[k] = _cases(*audit.stop_caps.prepare(engine, rows))
    return output
