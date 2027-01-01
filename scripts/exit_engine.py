"""Exit overlays on the three $10k frozen entry ledgers, using daily completed bids."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from heapq import heappop, heappush
import json
from types import SimpleNamespace

import numpy as np

from rt_quant.backtest.phase6 import order
if __package__:
    from . import daily_marks as daily, sizing_grid as grid
else:
    import daily_marks as daily, sizing_grid as grid

DAY = daily.DAY
START = 1000000  # cents
RULES = ("hold", "stop", "relative", "profit", "high", "trail", "time",
         "ev", "refresh", "partial", "film")


def _weights(rows, books):
    """Recover original ranked budgets, including weights of unfilled siblings."""
    scans = defaultdict(list)
    for r in rows.itertuples(index=False):
        scans[r.entry_ts, r.event_id].append(r)
    groups = {}
    for k, book in books.items():
        by_film = defaultdict(list)
        for t in book:
            by_film[t["entry_ts"], t["event_id"]].append(t)
        groups[k] = []
        for key, legs in sorted(by_film.items()):
            eligible = [c for r in scans[key] if
                        (c := grid._candidate(r, k == "A2", k, .03, .03, .15, 3000, 35, 92, 6))]
            ranked = sorted(eligible, key=lambda c: (-c[0], c[2].strike, c[2].ticker))[:2]
            weights = {(c[2].ticker, c[3]): c[1] for c in ranked}
            total = sum(weights.values())
            groups[k].append((key[0], total, [(t, weights[t["ticker"], t["side"]]) for t in legs]))
    return groups


def load():
    rows = grid.load_rows()
    marks, early, dynamic = (json.loads((grid.DATA/(s+".json")).read_bytes())
                             for s in ("daily_marks", "early", "dynamic"))
    if marks["early_run"] != early["run_id"] or marks["dynamic_run"] != dynamic["run_id"]:
        raise ValueError("Different forecast vintages")
    books = {k: (dynamic if k == "S3-2" else early)["trades"][k] for k in grid.STRATEGIES}
    keys = {(t["ticker"], t["side"]) for book in books.values() for t in book}
    needed = {k[0] for k in keys}
    extra = {}
    for path in daily.dyn.SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                extra[row["ticker"]] = row
    bars = {r["ticker"]: daily.ladder(r["candles"]) for r in daily.dyn.combined_bars(extra)
            if r["ticker"] in needed}
    bids, forecasts = {}, defaultdict(list)
    for ticker, side in keys:
        times, prices = bars[ticker]
        bids[ticker, side] = []
        for ts in times:
            b, a = prices[ts]
            price = 100*(b if side == "YES" else 1-a)
            if abs(price-round(price)) > 1e-6:
                raise ValueError("Sub-cent bid")
            if price > 0:
                bids[ticker, side].append((ts, round(price)))
    for r in rows.sort_values("entry_ts").itertuples(index=False):
        if r.ticker not in needed or not 5 <= r.horizon_days <= 14 or not 0 <= r.p_s3 <= 1:
            continue
        if not (r.snapshot_ts <= r.entry_ts < min(r.close_ts, r.label_ts)
                and all(ts < r.entry_ts for ts in (r.s3_train_ts, r.film_train_ts, r.max_train_ts))):
            raise ValueError("Invalid forecast timing")
        for side in ("YES", "NO"):
            if (r.ticker, side) in keys:
                forecasts[r.ticker, side].append((int(r.entry_ts), round(
                    float(r.p_s3 if side == "YES" else 1-r.p_s3), 4)))
    data = SimpleNamespace(books=books, bids=bids, forecasts=forecasts, bars=bars,
                           groups=_weights(rows, books), dates=marks["dates"],
                           day0=int(rows.entry_ts.min())//DAY)
    for k in books:
        reference = marks["strategies"][k]
        summary, trades = replay(data, k, "hold", 0, paths=True)
        if (summary["nav"] != reference["nav"] or summary["cash"] != reference["cash"]
                or {t["ticker"]:t["qty"] for t in trades} != {t["ticker"]:t["qty"] for t in books[k]}):
            raise ValueError(f"Frozen benchmark mismatch for {k}")
    return data


def fee(qty, cents):
    return (7*qty*cents*(100-cents)+9999)//10000


def signal(data, t, rule, threshold, qty):
    """Observe only past quotes and as-of forecasts. Prices in integer cents."""
    key = t["ticker"], t["side"]
    estimates = data.forecasts[key]
    entry, end = t["entry_ts"], min(t["label_ts"], t["close_ts"])
    i = bisect_left(estimates, (entry,))
    if i == len(estimates) or estimates[i][0] != entry:
        raise ValueError("Missing entry probability")
    fair_ts, fair = estimates[i]
    if rule == "hold":
        return None, fair_ts, fair
    if rule == "time":
        return max(entry+1, t["close_ts"]-threshold*DAY), fair_ts, fair
    price = peak = round(100*t["price"])
    for ts, bid in data.bids[key]:
        if ts <= entry:
            continue
        if ts >= end:
            break
        peak = max(peak, bid)
        if rule == "refresh":
            while i+1 < len(estimates) and estimates[i+1][0] <= ts:
                i += 1
                fair_ts, fair = estimates[i]
        if ((rule in ("stop", "film") and price-bid >= threshold)
                or (rule == "relative" and (price-bid)*100 >= price*threshold)
                or (rule in ("profit", "partial") and bid-price >= threshold)
                or (rule == "high" and bid >= threshold)
                or (rule == "trail" and peak-bid >= threshold)
                or (rule in ("ev", "refresh") and qty > 0
                    and bid-fee(qty, bid)/qty >= 100*fair+threshold-1e-9)):
            return ts, fair_ts, fair
    return None, fair_ts, fair


def fill(data, t, trigger, rule, qty, slip, delay, depth):
    """One sell attempt. An unfilled balance stays until settlement."""
    size = min(depth, qty//2 if rule == "partial" else qty)
    if trigger is not None and size:
        bids = data.bids[t["ticker"], t["side"]]
        # The scheduled time order can be submitted in advance.
        i = bisect_left(bids, (trigger,)) if rule == "time" else bisect_right(bids, (trigger, 100))
        i += delay-1
        if i < len(bids):
            ts, bid = bids[i]
            if t["entry_ts"] < ts < min(t["close_ts"], t["label_ts"]):
                price = max(1, bid-slip)
                return ts, size, price, fee(size, price)
    return None, 0, 0, 0


def replay(data, strategy, rule, threshold, recycle=True, slip=0, delay=1, depth=100000, paths=False):
    """Preserve entry times and selected tickers. Only prior realized P&L can resize entries."""
    if (rule not in RULES or not np.isfinite(threshold) or threshold < 0
            or any(type(v) is not int for v in (slip, delay, depth))
            or not 0 <= slip < 100 or delay < 1 or depth < 0):
        raise ValueError("Invalid exit specification")
    cash = equity = START
    pending, trades = [], []
    n = len(data.dates)
    flows, values = np.zeros(n, dtype=np.int64), np.zeros(n)
    capital_days = contract_days = peak = 0.

    def release(now):
        nonlocal cash, equity
        while pending and pending[0][0] < now:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds-cost

    previous = data.day0*DAY
    for entry, total, legs in data.groups[strategy]:
        if entry < previous:
            raise ValueError("Out-of-order entry would reuse future proceeds")
        previous = entry
        release(entry)
        budget = min(cash, equity*min(total, 3000)//100000)
        planned = []
        for t, weight in legs:
            if not (entry == t["entry_ts"] and 0 <= entry-t["snapshot_ts"] <= DAY
                    and entry < t["close_ts"] and entry < t["label_ts"] < (data.day0+n)*DAY):
                raise ValueError(f"Invalid trade timeline for {t['ticker']}")
            price = round(100*t["price"])
            if recycle:
                qty, charge = order(budget*weight//total, price, 100000)
            else:
                qty, charge = t["qty"], round(100*t["fee"])
            if not qty:
                raise ValueError("Insufficient capital to preserve frozen entries")
            trigger, fair_ts, fair = signal(data, t, rule, threshold, min(qty, depth))
            planned.append((t, qty, price, charge, trigger, fair_ts, fair))
        first = min((p[4] for p in planned if p[4] is not None), default=None)
        for t, qty, price, charge, trigger, fair_ts, fair in planned:
            if rule == "film":
                trigger = first
            exit_ts, sold, px, charge_out = fill(data, t, trigger, rule, qty, slip, delay, depth)
            stake = qty*price+charge
            cash -= stake
            if cash < 0:
                raise ValueError("Unfunded entry")
            peak = max(peak, 100*(equity-cash)/equity)
            label = t["label_ts"]
            proceeds = sold*px-charge_out
            settlement = (qty-sold)*100*t["win"]
            # Allocate rounded entry fees pro-rata when a partial sale realizes P&L.
            cost_out = sold*price + (sold*charge+qty//2)//qty
            start = entry//DAY-data.day0
            end = label//DAY-data.day0
            cut = (exit_ts or label)//DAY-data.day0
            flows[start] -= stake
            if sold:
                heappush(pending, (exit_ts, proceeds, cost_out))
                flows[cut] += proceeds
            if qty > sold:
                heappush(pending, (label, settlement, stake-cost_out))
                flows[end] += settlement
            for i in range(start, end if qty > sold else cut):
                mid = daily.mark(data.bars[t["ticker"]], (data.day0+i+1)*DAY-1, t)[0]
                values[i] += (qty if i < cut else qty-sold)*mid
            duration = (sold*((exit_ts or label)-entry)+(qty-sold)*(label-entry))/DAY
            contract_days += duration
            capital_days += stake*duration/(100*qty)
            trade = {k:t[k] for k in ("event_id", "title", "ticker", "strike", "side", "entry_ts",
                                      "snapshot_ts", "label_ts", "close_ts", "price", "win")}
            trade.update(strategy=strategy, qty=qty, stake=stake/100, fee=charge/100,
                         fair_ts=fair_ts, fair=fair, trigger_ts=trigger, exit_ts=exit_ts,
                         exit_price=px/100 if sold else None, exit_qty=sold,
                         exit_fee=charge_out/100, pnl=(settlement+proceeds-stake)/100)
            trades.append(trade)
    release(float("inf"))
    balances = (START+np.cumsum(flows))/100
    nav = np.round(balances+values, 6)
    if (cash != equity or round(100*nav[-1]) != cash or min(balances) < 0
            or sum(round(100*t["pnl"]) for t in trades) != cash-START):
        raise ValueError("Unreconciled account")
    contracts = sum(t["qty"] for t in trades)
    result = daily.metrics(nav, balances, data.dates)
    result.update(strategy=strategy, net_pnl=(cash-START)/100, ending_equity=cash/100,
                  capital_days=capital_days, avg_days=contract_days/contracts if contracts else None,
                  peak_exposure_pct=peak, films=len(data.groups[strategy]),
                  n_trades=len(trades), contracts=contracts,
                  triggered=sum(t["trigger_ts"] is not None for t in trades),
                  exited=sum(t["exit_qty"] > 0 for t in trades),
                  exit_qty=sum(t["exit_qty"] for t in trades),
                  exit_fees=round(sum(t["exit_fee"] for t in trades), 2),
                  entry_fees=round(sum(t["fee"] for t in trades), 2))
    if paths:
        result.update(nav=nav.tolist(), cash=balances.tolist())
    return result, trades
