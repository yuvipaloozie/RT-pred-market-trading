"""Parameterized sibling of the frozen dynamic_replay engine for sensitivity tests. Each independent portfolio enters a film at most once.

Inputs contain as-of estimates and a historical embargo proxy, not verified live
reviews. Settlement releases cash only for decisions strictly after label_ts.
Prices and fees are in dollars in output, integer cents during execution.
"""
import json
import hashlib
from pathlib import Path

import duckdb
import pandas as pd

from collections import defaultdict
from itertools import groupby
from math import isfinite
from types import SimpleNamespace

from rt_quant.backtest.phase6 import order

STRATEGIES = ("A2", "S3-NO", "S3-2")
DATA = Path("data")
PANEL = DATA/"pit_store/dynamic_pure.parquet"


def load_rows():
    digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    for name in ("dynamic.json", "early.json"):
        if json.loads((DATA/name).read_bytes())["hashes"][PANEL.as_posix()] != digest:
            raise ValueError("Inconsistent source vintage")
    return duckdb.read_parquet(str(PANEL)).df()


def _candidate(r, baseline, strategy, yes_ev, no_ev, kelly, cap, low, high, spread):
    bid, ask = float(r.yes_bid), float(r.yes_ask)
    if not (r.embargo_proxy_ok is True and 0 < bid < ask < 1 and ask-bid <= spread/100+1e-8):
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
    if side == "YES" and strategy == "S3-NO":
        return
    threshold = yes_ev if side == "YES" else no_ev
    price = round(cost*100)
    if not low <= price <= high or abs(price-cost*100) > 1e-6:
        return
    eff = cost+.07*cost*(1-cost)
    if baseline:
        rank, weight = -abs(price-50), cap
    else:
        if prob-eff < threshold-1e-9:
            return
        rank = round((prob-eff)/eff, 4)
        prob = round(prob, 4)
        if prob-eff < threshold-1e-9:
            return
        weight = min(cap, round(100000*kelly*(prob-eff)/(1-eff)))
    if weight <= 0:
        return
    return rank, weight, r, side, float(prob), price


def replay(rows, strategy, capital=10000, depth=100000, slip=0, *,
           strikes=2, kelly=.15, film_cap=.03, portfolio_cap=1., yes_ev=.03, no_ev=.03,
           low=35, high=92, spread=6):
    """Return summary and settlement-ordered ledger. Slip is adverse cents after selection."""
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    if not (isinstance(depth, int) and depth >= 0 and isinstance(slip, int) and slip >= 0
            and capital > 0 and round(capital*100) == capital*100):
        raise ValueError("Expected nonnegative integer depth and slippage, positive dollar capital")
    if (strikes not in (1, 2, 3) or not isinstance(strikes, int) or
            not 0 < kelly <= 1 or not 0 < film_cap <= 1 or not 0 < portfolio_cap <= 1 or
            not 0 <= yes_ev <= 1 or not 0 <= no_ev <= 1 or not 0 < low <= high < 100 or
            not 0 < spread <= 100):
        raise ValueError("Invalid sizing or threshold")
    cap = round(film_cap*100000)
    portfolio = round(portfolio_cap*100000)
    peak_exposure = 0.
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
        candidates = [c for r in group if (c := _candidate(r, baseline, strategy, yes_ev, no_ev,
                                                     kelly, cap, low, high, spread))]
        ranked = sorted(candidates, key=lambda c:(-c[0], c[2].strike, c[2].ticker))[:strikes]
        if not ranked:
            continue
        signals.add(event)
        total = sum(c[1] for c in ranked)
        # One film budget split across legs. Only new risk is constrained;
        # a loss on another film never forces sales of existing holdings.
        room = max(0, equity*portfolio//100000 - (equity-cash))
        risk = min(cash, room, equity*min(total, cap)//100000)
        if not risk:
            continue
        for _, weight, r, side, prob, quote in ranked:
            budget = risk*weight//total
            price = quote+slip
            if price >= 100:
                continue
            if not baseline:
                threshold = yes_ev if side == "YES" else no_ev
                q, fee = order(budget, quote, depth)
                if not q or prob-(quote+fee/q)/100 < threshold-1e-9:
                    continue
            requested += order(budget, price, budget)[0]
            qty, fee = order(budget, price, depth)
            if not qty:
                continue
            stake = qty*price+fee
            cash -= stake
            assert cash >= 0
            entered.add(event)
            peak_exposure = max(peak_exposure, 100*(equity-cash)/equity)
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
        peak_exposure_pct=peak_exposure, peak_locked=locked/100, ending_equity=equity/100, net_pnl=net/100,
        return_pct=net/capital, max_dd_pct=max_dd,
        avg_roi_pct=100*sum(t["realized_roi"] for t in trades)/max(1,len(trades)),
        capital_days=sum(t["stake"]*(t["label_ts"]-t["entry_ts"])/86400 for t in trades)), trades


def valuation(rows):
    """Build quote ladders once, returning a $10,000 midpoint evaluator."""
    if __package__:
        from . import daily_marks as daily
    else:
        import daily_marks as daily
    days = range(int(rows.entry_ts.min())//daily.DAY, int(rows.label_ts.max())//daily.DAY+1)
    dates = [daily.datetime.fromtimestamp(i*daily.DAY, daily.timezone.utc).date().isoformat() for i in days]
    needed = set(rows.ticker)
    extra = {}
    for path in daily.dyn.SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                extra[row["ticker"]] = row
    bars = {r["ticker"]:daily.ladder(r["candles"]) for r in daily.dyn.combined_bars(extra)
            if r["ticker"] in needed}

    def mark(trades):
        book = daily.replay(trades, bars, days)
        return daily.metrics(book["nav"], book["cash"], dates)
    return mark


def publish():
    from itertools import product

    rows = load_rows()
    mark = valuation(rows)
    scans = list(rows.itertuples(index=False))
    early, dynamic, daily = (json.loads((DATA/name).read_bytes()) for name in
                             ("early.json", "dynamic.json", "daily_marks.json"))
    if early["dynamic_run"] != dynamic["run_id"]:
        raise ValueError("Different forecast vintages")
    results = []
    for strategy in STRATEGIES:
        source = dynamic if strategy == "S3-2" else early
        fractions = [None] if strategy == "A2" else [5, 15, 25, 50]
        for n, k, film, portfolio in product([1, 2, 3], fractions, [1, 3, 5, 10], [10, 25, 50, 100]):
            summary, trades = replay(scans, strategy, strikes=n, kelly=(k or 15)/100,
                                     film_cap=film/100, portfolio_cap=portfolio/100)
            mid = mark(trades)
            if n == 2 and k in (None, 15) and film == 3 and portfolio == 100:
                keys = ["ticker", "side", "entry_ts", "label_ts", "qty", "price", "fee", "pnl", "equity"]
                pd.testing.assert_frame_equal(pd.DataFrame(source["trades"][strategy])[keys],
                                              pd.DataFrame(trades)[keys], check_exact=True)
                if mid != daily["strategies"][strategy]["metrics"]["mid"]:
                    raise ValueError("Baseline marking mismatch")
            item = dict(strategy=strategy, strikes=n, kelly_pct=k, film_cap_pct=film,
                        portfolio_cap_pct=portfolio, settlement_dd_pct=summary["max_dd_pct"])
            for key in ("films", "n_trades", "return_pct", "net_pnl", "ending_equity",
                        "peak_exposure_pct", "peak_locked", "contracts"):
                item[key] = summary[key]
            for key in ("avg_exposure_pct", "sharpe", "max_dd_pct", "cagr_pct", "vol_pct"):
                item[key] = mid[key]
            results.append(item)
        print(strategy, len(results), flush=True)
    report = dict(early_run=early["run_id"], dynamic_run=dynamic["run_id"],
                  marks_run=daily["run_id"], rows=results, capital=10000,
                  method="Flat A2 or fractional Kelly per leg, capped by one film budget. "
                         "Limit aggregate open stake at entry as a share of realized equity. "
                         "No borrowing or forced sales. Peak exposure uses cost at entry, "
                         "average exposure and drawdown use daily midpoint values.")
    report["run_id"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16]
    (DATA/"sizing_grid.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    publish()
