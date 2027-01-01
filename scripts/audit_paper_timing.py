"""Audit the three $10k replays and write only the historical sensitivity summary.

Run from the repo root. The model audit checks the upstream fitting step.
"""
import json
import csv
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from math import ceil
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import exit_engine as engine, stop_caps
else:
    import exit_engine as engine, stop_caps

DAY = engine.DAY
ACCOUNTS = {"A2 Control": ("A2", None, False), "A2 Protected": ("A2", None, True),
            "S3-NO Protected": ("S3-NO", 50, True)}


def verify_settlements(rows):
    """Use the latest venue settlement across each film's strikes."""
    dyn = engine.daily.dyn
    settled, markets = defaultdict(int), {}
    for path in (dyn.DATA/"kalshi_rt_markets.json", dyn.SUPPLEMENT[0]):
        for m in json.loads(path.read_bytes()):
            if not m.get("settlement_ts") or m["result"] not in ("yes", "no"):
                continue
            event = m["event_ticker"]
            ts = datetime.fromisoformat(m["settlement_ts"].replace("Z", "+00:00"))
            settled[event] = max(settled[event], ceil(ts.timestamp()))
            markets[m["ticker"]] = m
    for r in rows:
        m = markets[r.ticker]
        assert m["event_ticker"] == r.event_id and r.label_ts == settled[r.event_id]
        assert r.outcome_yes == int(m["result"] == "yes") == int(float(m["expiration_value"]) > r.strike)


def account(data, scans, name, entry_depth=100000):
    strategy, kelly, stop = ACCOUNTS[name]
    paths = {}

    def capture(*args, **kwargs):
        metrics, book = engine.replay(*args, paths=True, **kwargs)
        paths.update(metrics)
        return metrics, book

    def order(budget, price, depth):
        return engine.order(budget, price, min(depth, entry_depth))

    adapter = SimpleNamespace(**{**vars(engine), "replay": capture, "order": order})
    _, _, trades = stop_caps.plan(adapter, data, scans, strategy, kelly, 100, stop)
    return paths, trades


def reconcile(data, scans, paths, trades, stop):
    """Rebuild debits, fees, exits and settlement from source quotes in cents."""
    rows = {(r.ticker, r.entry_ts): r for _, group in scans for r in group}
    flows, marks = [], defaultdict(float)
    films, seen = {}, set()
    for t in trades:
        key, entry, qty = t["ticker"], t["entry_ts"], t["qty"]
        r = rows[key, entry]
        assert key not in seen and t["side"] == "NO" and qty > 0, key
        seen.add(key)
        assert films.setdefault(r.event_id, entry) == entry
        assert r.opened <= r.snapshot_ts <= entry < min(r.close_ts, r.label_ts)
        assert (t["snapshot_ts"], t["close_ts"], t["label_ts"]) == (r.snapshot_ts, r.close_ts, r.label_ts)
        times, quotes = data.bars[key]
        assert quotes[r.snapshot_ts] == (r.yes_bid, r.yes_ask)
        px = 100-round(r.yes_bid*100)
        assert t["price"] == px/100 and t["win"] == 1-r.outcome_yes
        charge = -(-7*qty*px*(100-px)//10000)
        stake = qty*px+charge
        assert t["fee"] == charge/100 and t["stake"] == stake/100
        flows.append((entry, 0, -stake, r.event_id, stake))

        bids = [(ts, 100-round(quotes[ts][1]*100)) for ts in times
                if entry < ts < min(r.label_ts, r.close_ts) and quotes[ts][1] < 1]
        trigger = next((ts for ts, bid in bids if stop and bid*5 <= px*2), None)
        sale, price = next(((ts, bid) for ts, bid in bids if trigger and ts > trigger), (None, 0))
        assert (trigger, sale) == (t["trigger_ts"], t["exit_ts"]), key
        assert t["exit_qty"] == (qty if sale else 0)
        assert t["exit_price"] == (price/100 if sale else None)
        fee = -(-7*qty*price*(100-price)//10000)
        assert t["exit_fee"] == fee/100
        proceeds = qty*price-fee if sale else qty*100*(1-r.outcome_yes)
        end = sale or r.label_ts
        assert t["pnl"] == (proceeds-stake)/100
        flows.append((end, 1, proceeds, r.event_id, -stake))
        for day in range(entry//DAY, end//DAY):
            cutoff = min((day+1)*DAY-1, r.close_ts)
            latest = max(ts for ts in times if ts <= cutoff)
            marks[day] += qty*(1-sum(quotes[latest])/2)

    # Process all entries before releases at an identical timestamp.
    cash, locked = 1_000_000, 0
    costs, balances = defaultdict(int), {}
    for ts, release, amount, film, change in sorted(flows):
        if not release:
            costs[film] += change
            assert costs[film] <= (cash+locked)*3//100, film
        cash += amount
        locked += change
        assert cash >= 0 and locked >= 0, ts
        balances[ts//DAY] = cash/100
    balance = 10_000
    for i in range(len(data.dates)):
        day = data.day0+i
        balance = balances.get(day, balance)
        assert balance == paths["cash"][i], day
        assert abs(balance+marks[day]-paths["nav"][i]) < 1e-6, day
    assert locked == 0 and balance == paths["ending_equity"] == cash/100


def prefix(result, data, cut):
    """Expose only the ledger fields known by the end of the cutoff day."""
    paths, trades = result
    days = cut//DAY-data.day0+1
    orders = [(t["entry_ts"], t["ticker"], t["side"], t["price"], t["qty"], t["fee"],
               t["snapshot_ts"], t["fair"]) for t in trades if t["entry_ts"] <= cut]
    triggers = [(t["ticker"], t["trigger_ts"]) for t in trades
                if t["trigger_ts"] and t["trigger_ts"] <= cut]
    sales = [(t["ticker"], t["exit_ts"], t["exit_qty"], t["exit_price"], t["exit_fee"])
             for t in trades if t["exit_ts"] and t["exit_ts"] <= cut]
    return orders, triggers, sales, paths["cash"][:days], paths["nav"][:days]


def conflicting_schedules():
    dyn = engine.daily.dyn
    return {m["event_ticker"]
            for source in (dyn.DATA/"kalshi_rt_markets.json", dyn.SUPPLEMENT[0])
            for m in json.loads(source.read_bytes())
            if m.get("expected_expiration_time") != m["close_time"]}


def sensitivity(data, scans):
    """Vary trade eligibility only. Hold the fitted model and exit rule fixed."""
    conflicts = conflicting_schedules()
    output = {}
    for label, hours, depth in [("Base", 24, 100000), ("12h", 12, 100000),
                                ("6h", 6, 100000), ("1h", 1, 100000),
                                ("Consistent schedules", 24, 100000), ("100 contracts", 24, 100)]:
        selected = [(key, [r for r in group if r.entry_ts-r.snapshot_ts <= hours*3600])
                    for key, group in scans if label != "Consistent schedules" or key[1] not in conflicts]
        output[label] = {}
        for name in ACCOUNTS:
            paths, trades = account(data, selected, name, depth)
            output[label][name] = dict(films=len({t["event_id"] for t in trades}),
                                       orders=len(trades), equity=paths["ending_equity"])
        print(label, output[label])
    return output


def run():
    if not __debug__:
        raise RuntimeError("Assertions are required for the timing audit")
    rows = list(engine.grid.load_rows().itertuples(index=False))
    verify_settlements(rows)
    data, scans = stop_caps.prepare(engine, rows)
    with Path("data/paper_rules_replay.csv").open() as f:
        published = list(csv.DictReader(f))
    assert [r["date"] for r in published] == list(data.dates)
    original = {}
    for name, (_, _, stop) in ACCOUNTS.items():
        paths, trades = original[name] = account(data, scans, name)
        reconcile(data, scans, paths, trades, stop)
        assert [float(r[name]) for r in published] == list(paths["nav"]), name
        print(name, len(trades), "entries,", paths["exited"], "sales,", len(data.dates),
              "cash and NAV days reconciled, ending", paths["ending_equity"])

    combined = engine.daily.dyn.combined_bars
    entry_days = sorted({t["entry_ts"]//DAY for _, trades in original.values() for t in trades})
    for fraction in (1, 2, 3):
        cut = (entry_days[len(entry_days)*fraction//4]+1)*DAY-1

        def changed_bars(extra):
            for rec in combined(extra):
                yield dict(rec, candles=[dict(c, bid=.97, ask=.99) if c["ts"] > cut else c
                                         for c in rec["candles"]])

        labels = [r._replace(outcome_yes=1-r.outcome_yes, actual_score=100-r.actual_score)
                  if r.label_ts > cut else r for r in rows]
        quotes = [r._replace(yes_bid=.97, yes_ask=.99, mid_price=.98, p_s3=.99)
                  if r.snapshot_ts > cut else r for r in rows]
        with patch.object(engine.daily.dyn, "combined_bars", changed_bars):
            altered = stop_caps.prepare(engine, quotes)
        for shock, inputs in [("unsettled labels", stop_caps.prepare(engine, labels)),
                              ("later quotes and predictions", altered)]:
            for name, ref in original.items():
                test = account(*inputs, name)
                assert test[0]["nav"] != ref[0]["nav"], (name, shock, "ineffective perturbation")
                assert prefix(test, data, cut) == prefix(ref, data, cut), (name, shock, cut)
            print(data.dates[cut//DAY-data.day0], shock, "all three prefixes unchanged")
    summary = dict(stop_run=stop_caps.load(".")["run_id"], days=len(data.dates),
                   cases=sensitivity(data, scans))
    Path("data/rt_timing.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    run()
