"""Offline matched T-14..T-5 validation. Never opens a live store."""
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from . import ml_attribution, protected_sizing, rt_window_replay as replay

engine = replay.audit.engine
PANEL = Path("data/rt_final_panel.parquet")
OUTPUT = Path("data/rt_final_accounts.json")
NAMES = ("A2", "A2-Protected", "S3-Fixed", "S3-NO", "S3-NO-6")


def _plan(data, scans, name, depth=100000, low=35, high=92, spread=6, strikes=2):
    """Apply the same rank, entry and cash rules with an explicit per-film cap."""
    if name not in NAMES or type(depth) is not int or depth < 0 or not 1 <= strikes <= 3:
        raise ValueError("Invalid strategy, depth or strike count")
    cap = 6000 if name == "S3-NO-6" else 3000
    baseline = name.startswith("A2")
    kind = "hold" if name == "A2" else "relative"
    cash = equity = engine.START
    groups, pending, entered = [], [], set()
    previous = data.day0 * engine.DAY
    for (entry, event), rows in scans:
        if entry < previous:
            raise ValueError("Unordered cash flows")
        previous = entry
        if event in entered:
            continue
        while pending and pending[0][0] < entry:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds-cost
        chosen = []
        for r in rows:
            c = engine.grid._candidate(r, baseline, "A2" if baseline else "S3-NO",
                                       .03, .03, .50, cap, low, high, spread)
            if c:
                chosen.append((c[0], cap if name == "S3-Fixed" else c[1], *c[2:]))
        chosen.sort(key=lambda x: (-x[0], x[2].strike, x[2].ticker))
        chosen = chosen[:strikes]
        total = sum(x[1] for x in chosen)
        budget = min(cash, equity * min(total, cap) // 100000)
        legs = []
        for _, weight, r, side, prob, price in chosen:
            qty, fee = engine.order(budget * weight // total, price, depth)
            if not qty or (not baseline and prob-(price+fee/qty)/100 < .03-1e-9):
                continue
            t = dict(event_id=event, title=r.title, ticker=r.ticker, strike=r.strike,
                     entry_ts=entry, label_ts=r.label_ts, close_ts=r.close_ts,
                     snapshot_ts=r.snapshot_ts, side=side, price=price/100,
                     win=1-int(r.outcome_yes), qty=qty, fee=fee/100)
            trigger = engine.signal(data, t, kind, 60, qty)[0]
            ts, sold, px, charge = engine.fill(data, t, trigger, kind, qty, 0, 1, 100000)
            cost = qty*price+fee
            cash -= cost
            payment = sold*px-charge if sold else qty*t["win"]*100
            heappush(pending, (ts or r.label_ts, payment, cost))
            legs.append((t, weight))
        if legs:
            entered.add(event)
            groups.append((entry, total, legs))
    return kind, groups, cash+sum(p for _, p, _ in pending)


def simulate(data, scans, name, **options):
    """Revalue exactly the selected orders in the existing exit and daily mark engine."""
    kind, groups, final = _plan(data, scans, name, **options)
    account = SimpleNamespace(**vars(data), groups={name: groups})
    paths, trades = engine.replay(account, name, kind, 60, recycle=False, paths=True)
    if round(paths["ending_equity"]*100) != final:
        raise ValueError("Cash and replay differ")
    return paths, trades


def _slip(groups, trades, cap, cents):
    """Conditional slippage with frozen signals/stops and resized orders and fees."""
    cash = equity = engine.START
    pending = []
    book = {(t["ticker"], t["entry_ts"]): t for t in trades}
    for entry, total, legs in groups:
        while pending and pending[0][0] < entry:
            _, proceeds, cost = heappop(pending)
            cash += proceeds
            equity += proceeds-cost
        budget = min(cash, equity*min(total, cap)//100000)
        for order, weight in legs:
            t = book.pop((order["ticker"], entry))
            price = round(100*t["price"])+cents
            qty, fee = engine.order(budget*weight//total, price, 100000)
            if not qty or (not cents and qty != t["qty"]):
                raise ValueError("Slippage changed order availability")
            cost = qty*price+fee
            cash -= cost
            if t["exit_ts"]:
                px = max(1, round(100*t["exit_price"])-int(cents>0))
                payment = qty*px-engine.fee(qty, px)
            else:
                payment = qty*t["win"]*100
            heappush(pending, (t["exit_ts"] or t["label_ts"], payment, cost))
            if cash < 0:
                raise ValueError("Unfunded stress order")
    if book:
        raise ValueError("Missing stress order")
    return (cash+sum(p for _, p, _ in pending)-engine.START)/100


def _summarize(paths, book, scans):
    cents = dict.fromkeys((event for (_, event), _ in scans), 0)
    entered = set()
    for t in book:
        entered.add(t["event_id"])
        cents[t["event_id"]] += round(100*t["pnl"])
    if sum(cents.values()) != round(100*paths["net_pnl"]) or len(entered) != paths["films"]:
        raise ValueError("Film ledger does not balance")
    gross = sum(max(0, v) for v in cents.values())
    loss = sum(max(0, -v) for v in cents.values())
    n = len(entered)
    return dict(paths, film_pnl={k:v/100 for k,v in cents.items()},
                profit_factor=gross/loss if loss else None,
                expectancy=paths["net_pnl"]/n if n else None,
                win_rate_pct=100*sum(v>0 for v in cents.values())/n if n else None,
                gross_gain=gross/100, gross_loss=loss/100)


def _stress(data, scans, name, paths, trades, conflicts):
    cap = 6000 if name == "S3-NO-6" else 3000
    groups = _plan(data, scans, name)[1]
    if _slip(groups, trades, cap, 0) != paths["net_pnl"]:
        raise ValueError("No-slippage reprice failed")
    result = {"slip1":_slip(groups, trades, cap, 1), "slip2":_slip(groups, trades, cap, 2)}
    specs = dict(cap100=dict(depth=100), active100=dict(depth=100),
                 price40_90=dict(low=40, high=90), price30_95=dict(low=30, high=95),
                 spread4=dict(spread=4), spread8=dict(spread=8),
                 one_strike=dict(strikes=1), three_strikes=dict(strikes=3),
                 fresh6={}, fresh12={}, clean={})
    filters = dict(active100=lambda r:r.volume>=100, fresh6=lambda r:r.entry_ts-r.snapshot_ts<=21600,
                   fresh12=lambda r:r.entry_ts-r.snapshot_ts<=43200, clean=lambda r:r.event_id not in conflicts)
    for key, options in specs.items():
        selected = scans
        if key in filters:
            selected = [(k, list(filter(filters[key], g))) for k,g in scans]
        stress, _ = simulate(data, selected, name, **options)
        result[key] = stress["net_pnl"]
    return result


def run():
    if not __debug__:
        raise RuntimeError("Reconciliation requires assertions")
    panel = duckdb.read_parquet(str(PANEL)).df()
    if not panel.horizon_days.between(5,14).all():
        raise ValueError("Unexpected entry window")
    data, scans = replay._prepare(panel, replay.calendar(panel), 24, False)
    conflicts = replay.audit.conflicting_schedules()
    results, books = {}, {}
    for name in NAMES:
        paths, trades = simulate(data, scans, name)
        if name != "S3-NO-6":
            replay.audit.reconcile(data, scans, paths, trades, stop=name!="A2")
        # Check the historical position selector and the presized 6% allocator independently.
        references = {"A2":"A2 Control", "A2-Protected":"A2 Protected", "S3-NO":"S3-NO Protected"}
        if name in references:
            original, book = replay.audit.account(data, scans, references[name])
            if original["nav"] != paths["nav"] or [dict(t, strategy=name) for t in book] != trades:
                raise ValueError("Reference mismatch for "+name)
        if name == "S3-NO-6":
            quotes = {(r.ticker,r.entry_ts):r for _, rows in scans for r in rows}
            old = protected_sizing.resize(data, quotes, books["S3-NO"], 6)
            if old["nav"] != paths["nav"] or old["contracts"] != paths["contracts"]:
                raise ValueError("6% allocation mismatch")
        row = _summarize(paths, trades, scans)
        row["scenarios"] = _stress(data, scans, name, paths, trades, conflicts)
        results[name] = row
        books[name] = trades
        print(name, row["net_pnl"], row["scenarios"], flush=True)
    attribution = ml_attribution.compare([
        (results[n], {t["event_id"]:t["entry_ts"] for t in books[n]}, books[n])
        for n in ("A2-Protected","S3-Fixed","S3-NO")])
    output = dict(panel_sha256=sha256(PANEL.read_bytes()).hexdigest(), dates=data.dates,
                  results=results, attribution=attribution,
                  code_sha256=sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    output["run_id"] = replay.audit.stop_caps.fingerprint(output)
    OUTPUT.write_text(json.dumps(output, allow_nan=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    run()

