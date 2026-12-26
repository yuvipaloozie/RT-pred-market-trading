"""Shared robustness experiments on frozen A2, S3-NO and S3-2 accounts."""
from collections import defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np

from rt_quant.backtest.phase6 import order
if __package__:
    from . import four_stress as fs
    from .tearsheets import DATA, NAMES, read, digest
else:
    import four_stress as fs
    from tearsheets import DATA, NAMES, read, digest


SCENARIOS = {
    "base": {},
    **{f"slip_{c}c": dict(slip=c) for c in (1, 2, 3, 5)},
    "depth_100": dict(depth=100),
    "depth_250": dict(depth=250),
    "depth_100_slip_2c": dict(depth=100, slip=2),
    "depth_100_slip_5c": dict(depth=100, slip=5),
    "spread_4c": dict(spread=4),
    "spread_2c": dict(spread=2),
    "window_10_5": dict(window=(10, 5)),
    "window_14_7": dict(window=(14, 7)),
    "price_40_85": dict(low=40, high=85),
    "price_45_75": dict(low=45, high=75),
    "matched": {},
    **{f"drop_best_{n}": dict(drop=n) for n in (1, 3, 5)},
}


def bootstrap(closes, book, draws=fs.DRAWS):
    """Resample 28-day close blocks. Retain skipped films at zero and same-film legs together."""
    pnl = fs.film_pnl(book)
    if not pnl.keys() <= closes.keys():
        raise ValueError("Unknown film")
    grouped = defaultdict(list)
    for event, ts in closes.items():
        grouped[(int(ts)//86400+3)//28].append(pnl[event])
    groups = [grouped[k] for k in sorted(grouped)]
    size = np.array([len(g) for g in groups])
    net = np.array([sum(g) for g in groups])
    rng = np.random.default_rng(fs.SEED)
    idx = rng.integers(len(groups), size=(draws, len(groups)))
    sample = net[idx].sum(axis=1)/size[idx].sum(axis=1)/100
    flipped = rng.choice([-1, 1], size=idx.shape) @ net
    exceed = int((abs(flipped) >= abs(net.sum())).sum())
    return dict(blocks=len(groups), mean_per_opportunity=float(net.sum()/len(closes)/100),
                ci95=np.quantile(sample, [.025, .975]).tolist(), p=(1+exceed)/(draws+1))


def alternatives(panel):
    """Build tradable side-specific pools without conditioning on the forecast."""
    pool = defaultdict(dict)
    for row in panel.itertuples(index=False):
        # The NO baseline applies the same price window, spread and stale-quote rules.
        # Complement the quotes to apply those same checks to YES.
        for side, quote in (("NO", row), ("YES", row._replace(
                yes_bid=1-row.yes_ask, yes_ask=1-row.yes_bid))):
            candidate = fs.engine._candidate(quote, True)
            if candidate:
                win = int(bool(row.outcome_yes) == (side == "YES"))
                pool[row.event_id, row.entry_ts, side][row.ticker] = (candidate[-1], win)
    return pool


def shuffle(pool, book, draws=fs.DRAWS):
    """Uniformly sample distinct strikes at fixed entry time, side and actual leg budgets."""
    by_scan = defaultdict(list)
    for t in book:
        by_scan[t["event_id"], t["entry_ts"]].append(t)
    rng = np.random.default_rng(fs.SEED)
    sampled = np.zeros(draws, dtype=np.int64)
    varying = 0
    for (event, entry), legs in sorted(by_scan.items()):
        menus = []
        for leg in legs:
            choices = {}
            for ticker, (price, win) in pool[event, entry, leg["side"]].items():
                qty, fee = order(round(leg["stake"]*100), price, 100000)
                if qty:
                    choices[ticker] = qty*(100*win-price)-fee
            if choices.get(leg["ticker"]) != round(100*leg["pnl"]):
                raise ValueError("Could not reconstruct original trade in placebo")
            menus.append(choices)
        outcomes = [sum(menu[t] for menu, t in zip(menus, tickers))
                    for tickers in product(*menus) if len(set(tickers)) == len(legs)]
        if not outcomes:
            raise ValueError("No distinct assignment")
        varying += int(len(set(outcomes)) > 1)
        sampled += rng.choice(outcomes, size=draws)
    actual = sum(fs.film_pnl(book).values())
    return dict(random_mean=float(sampled.mean()/100), varying_films=varying,
                random_range95=np.quantile(sampled/100, [.025, .975]).tolist(),
                random_p=(1+int((sampled >= actual).sum()))/(draws+1))


def run():
    if __package__:
        from . import sizing_grid as grid
    else:
        import sizing_grid as grid
    rows = grid.load_rows()
    mark = grid.valuation(rows)
    early, dynamic = (read(DATA/name) for name in ("early.json", "dynamic.json"))
    if early["dynamic_run"] != dynamic["run_id"] or digest(fs.PANEL) != early["hashes"][fs.PANEL.as_posix()]:
        raise ValueError("Different forecast vintages")
    reference = {k: (dynamic if k == "S3-2" else early)["trades"][k] for k in NAMES}
    profits = {k: fs.film_pnl(book) for k, book in reference.items()}
    matched = set.intersection(*(set(p) for p in profits.values()))
    closes = rows.groupby("event_id").close_ts.min().to_dict()
    pool = alternatives(rows)
    report = dict(early_run=early["run_id"], dynamic_run=dynamic["run_id"],
                  seed=fs.SEED, draws=fs.DRAWS, opportunities=len(closes), capital=10000,
                  scenarios={}, paired={}, diagnostics={},
                  method="Frozen forecasts. All scenarios resize after settlements. Matched and removed "
                         "winners are hindsight diagnostics. Exclude each account's own top films by base P&L. "
                         "Positive drawdowns are magnitudes. Bootstraps and two-sided sign flips cluster "
                         "realized dollars by 28-day close blocks with skips at zero. Holm across three "
                         "strategies per family. Strike shuffles preserve dates, sides and leg budgets, "
                         "waive the ML filter, avoid repeated strikes and do not compound. Random p is "
                         "the upper-tail share including a plus-one correction.")
    for k, book in reference.items():
        pnl = sorted(profits[k].values(), reverse=True)
        report["diagnostics"][k] = dict(**bootstrap(closes, book), **shuffle(pool, book),
                                        best_film=pnl[0]/100, top5_pnl=sum(pnl[:5])/100)
    for key in ("p", "random_p"):
        fs.holm(report["diagnostics"].values(), key, key+"_holm")

    for name, settings in SCENARIOS.items():
        args = settings.copy()
        start, end = args.pop("window", (14, 5))
        drop = args.pop("drop", 0)
        cohort = matched if name == "matched" else set(closes)
        frame = rows[rows.event_id.isin(cohort) & rows.horizon_days.between(end, start)]
        stats = report["scenarios"][name] = {}
        books = {}
        for k in NAMES:
            removed = sorted(profits[k], key=profits[k].get, reverse=True)[:drop]
            panel = frame[~frame.event_id.isin(removed)] if removed else frame
            result, trades = grid.replay(panel, k, **args)
            if name == "base":
                fields = ("event_id", "entry_ts", "ticker", "side", "qty", "fee", "pnl")
                def signature(book):
                    return sorted(tuple(t[f] for f in fields) for t in book)
                if signature(trades) != signature(reference[k]):
                    raise ValueError("Base ledger mismatch for "+k)
            books[k] = trades
            stats[k] = {key: result[key] for key in
                        ("films", "n_trades", "net_pnl", "return_pct", "max_dd_pct", "contracts")}
            stats[k]["fees"] = round(sum(t["fee"] for t in trades), 2)
            stats[k]["mid_dd_pct"] = mark(trades)["max_dd_pct"]
        if name in ("base", "slip_2c", "matched"):
            report["paired"][name] = fs.paired_blocks({e: closes[e] for e in sorted(cohort)}, books)
        print(name, [r["net_pnl"] for r in stats.values()], flush=True)
    paths = [fs.PANEL, DATA/"early.json", DATA/"dynamic.json", Path("src/rt_quant/backtest/phase6.py")]
    report["hashes"] = {p.as_posix(): digest(p) for p in paths + [
        Path("scripts")/(s+".py") for s in ("common_stress", "four_stress", "sizing_grid",
                                             "daily_marks", "dynamic_replay", "veto_study")]}
    report["run_id"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16]
    (DATA/"common_stress.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    run()
