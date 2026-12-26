"""Check one prespecified loss trigger against each matched sizing control."""
from collections import defaultdict
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path
from types import SimpleNamespace

NAMES = ("A2", "S3-NO", "S3-2")
SOURCES = ("scripts/stop_caps.py", "scripts/sizing_grid.py", "scripts/exit_engine.py",
           "scripts/daily_marks.py", "data/sizing_grid.json", "data/exit_study.json")


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint(report):
    body = {k: v for k, v in report.items() if k != "run_id"}
    return sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def load(root):
    root = Path(root)
    report = json.loads((root/"data/stop_caps.json").read_bytes())
    if report["run_id"] != fingerprint(report) or any(
            digest(root/p) != report["hashes"][p] for p in SOURCES):
        raise ValueError("Stale stop and cap study")
    return report


def prepare(engine, rows):
    # A 10% account can pass on an early scan and enter a different strike later.
    daily = engine.daily
    marks = json.loads(Path("data/daily_marks.json").read_bytes())
    needed = {r.ticker for r in rows}
    extra = {}
    for path in daily.dyn.SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                extra[row["ticker"]] = row
    bars = {r["ticker"]: daily.ladder(r["candles"]) for r in daily.dyn.combined_bars(extra)
            if r["ticker"] in needed}
    bids = defaultdict(list)
    for ticker, (timestamps, quotes) in bars.items():
        for ts in timestamps:
            bid, ask = quotes[ts]
            for side, price in (("YES", bid), ("NO", 1-ask)):
                if price > 0:
                    if abs(price*100-round(price*100)) > 1e-6:
                        raise ValueError("Sub-cent quote")
                    bids[ticker, side].append((ts, round(price*100)))
    forecasts = defaultdict(list)
    scans = defaultdict(list)
    for r in sorted(rows, key=lambda x: x.entry_ts):
        if not 5 <= r.horizon_days <= 14:
            continue
        if not (r.snapshot_ts <= r.entry_ts < min(r.close_ts, r.label_ts)
                and max(r.film_train_ts, r.s3_train_ts, r.max_train_ts) < r.entry_ts):
            raise ValueError("Invalid scan timeline")
        scans[r.entry_ts, r.event_id].append(r)
        for side, p in (("YES", r.p_s3), ("NO", 1-r.p_s3)):
            forecasts[r.ticker, side].append((r.entry_ts, round(p, 4)))
    return SimpleNamespace(bars=bars, bids=bids, forecasts=forecasts,
                           dates=marks["dates"], day0=min(scans)[0]//engine.DAY), sorted(scans.items())


def plan(engine, data, scans, name, kelly, cap, stop):
    """Apply the frozen selection logic to each scan with proceeds available strictly later."""
    cash = equity = engine.START
    entered, limited = {}, set()
    pending, groups = [], []
    kind = "relative" if stop else "hold"
    for (entry, film), rows in scans:
        if film in entered:
            continue
        while pending and pending[0][0] < entry:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds-cost
        chosen = [c for r in rows if (c := engine.grid._candidate(
            r, name=="A2", name, .03, .03, (kelly or 15)/100, 3000, 35, 92, 6))]
        chosen.sort(key=lambda c: (-c[0], c[2].strike, c[2].ticker))
        chosen = chosen[:2]
        total = sum(x[1] for x in chosen)
        if not total:
            continue
        target = equity*min(total, 3000)//100000
        room = max(0, equity*cap//100 - (equity-cash))
        if room < target:
            limited.add(film)
        budget = min(target, room, cash)
        legs = []
        for _, weight, r, side, prob, price in chosen:
            qty, fee = engine.order(budget*weight//total, price, 100000)
            if not qty or (name!="A2" and prob-(price+fee/qty)/100 < .03-1e-9):
                continue
            trade = dict(event_id=film, title=r.title, ticker=r.ticker, strike=r.strike, side=side,
                         entry_ts=entry, label_ts=r.label_ts, close_ts=r.close_ts, snapshot_ts=r.snapshot_ts,
                         price=price/100, win=int(bool(r.outcome_yes)==(side=="YES")), qty=qty, fee=fee/100)
            trigger = engine.signal(data, trade, kind, 60, qty)[0]
            ts, sold, px, charge = engine.fill(data, trade, trigger, kind, qty, 0, 1, 100000)
            cost = qty*price + fee
            cash -= cost
            if sold:
                heappush(pending, (ts, sold*px-charge, cost))
            else:
                heappush(pending, (r.label_ts, qty*trade["win"]*100, cost))
            legs.append((trade, weight))
        if legs:
            entered[film] = entry
            groups.append((entry, total, legs))
    end = cash + sum(proceeds for _, proceeds, _ in pending)
    # Value the planned orders through the common daily engine without sizing a second time.
    account = SimpleNamespace(**vars(data), groups={name: groups})
    metrics, book = engine.replay(account, name, kind, 60, recycle=False)
    if end != round(metrics["ending_equity"]*100) or metrics["peak_exposure_pct"] > cap+1e-8:
        raise ValueError("Cash or exposure mismatch")
    fields = ("films", "n_trades", "return_pct", "net_pnl", "max_dd_pct", "sharpe",
              "peak_exposure_pct", "capital_days", "contracts")
    row = {k: metrics[k] for k in fields}
    row.update(strategy=name, kelly_pct=kelly, portfolio_cap_pct=cap, exit_legs=metrics["exited"],
               rule="relative60" if stop else "hold", limited_films=len(limited))
    return row, entered, book


def run():
    if __package__:
        from . import exit_engine as engine
    else:
        import exit_engine as engine
    grid, exits = [json.loads(Path("data/"+s+".json").read_bytes()) for s in ("sizing_grid","exit_study")]
    if any(grid[k]!=exits[k] for k in ("early_run","dynamic_run","capital")):
        raise ValueError("Different study vintages")
    rows = list(engine.grid.load_rows().itertuples(index=False))
    data, scans = prepare(engine, rows)
    output = []
    for name in NAMES:
        for kelly in ([None] if name=="A2" else [15,25,50]):
            full = {}
            for cap in (100,10):
                for stop in (False, True):
                    item, dates, book = plan(engine, data, scans, name, kelly, cap, stop)
                    ref = None
                    if not stop:
                        hold_net, hold_dates = item["net_pnl"], dates
                        ref, = [r for r in grid["rows"] if r["strategy"]==name and r["strikes"]==2
                                and r["kelly_pct"]==kelly and r["film_cap_pct"]==3 and r["portfolio_cap_pct"]==cap]
                        _, expected = engine.grid.replay(rows, name, kelly=(kelly or 15)/100, portfolio_cap=cap/100)
                        def signature(trades):
                            return sorted((t["ticker"], t["entry_ts"], t["side"], t["qty"], t["fee"]) for t in trades)
                        if signature(expected)!=signature(book):
                            raise ValueError("Entry control mismatch")
                    elif cap==100 and kelly in (None,15):
                        ref, = [r for r in exits["rows"] if r["strategy"]==name and r["rule"]=="relative60"
                                and r["scenario"]=="base"]
                    if ref and any(abs(ref[k]-item[k])>1e-6 for k in
                                   ("net_pnl","contracts","max_dd_pct","sharpe","peak_exposure_pct")):
                        raise ValueError(("Prior account mismatch", name, cap, kelly, stop, ref, item))
                    if cap==100:
                        full[stop]=dates
                    item.update(delta=round(item["net_pnl"]-hold_net,2),
                                skipped_films=len(full[stop].keys()-dates.keys()),
                                delayed_films=sum(dates[k]>full[stop][k] for k in dates.keys() & full[stop].keys()),
                                changed_dates=sum(dates[k]!=hold_dates[k] for k in dates.keys() & hold_dates.keys()),
                                added_vs_hold=len(dates.keys()-hold_dates.keys()),
                                missed_vs_hold=len(hold_dates.keys()-dates.keys()))
                    output.append(item)
    report = dict(capital=10000, early_run=grid["early_run"],dynamic_run=grid["dynamic_run"],
                  grid_run=grid["run_id"], exit_run=exits["run_id"], rows=output,
                  hashes={p:digest(Path(p)) for p in SOURCES},
                  method="Same original daily signals with up to two strikes and 3% per film. "
                         "Size each entry against cash and unsettled cost. A blocked film can retry later. "
                         "Skipped and delayed films compare with the same rule at 100% portfolio cap. "
                         "Changed dates count shared films versus the matched hold. "
                         "The loss trigger sells on the next positive bid after a 60% drop.")
    report["run_id"]=fingerprint(report)
    Path("data/stop_caps.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(load(".")["run_id"],len(output),"accounts")


if __name__=="__main__":
    run()
