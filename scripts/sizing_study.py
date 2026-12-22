"""Predeclared sizing policies on the unmodified Phase 6 NO entries."""
import hashlib
import json
from math import floor, isfinite
from pathlib import Path
from statistics import mean

import duckdb
from rt_quant.backtest.phase6 import order, paired
if __package__:
    from .veto_study import CAPITAL, DEPTH, HORIZONS, holm, sign_tests, vetoes
else:
    from veto_study import CAPITAL, DEPTH, HORIZONS, holm, sign_tests, vetoes

POLICIES = ("Light", "Half", "Steps")


def fractions(gap):
    if gap is None or not isfinite(gap):
        gap = 0.
    return dict(A=.03, Light=.0225 if gap > 20+1e-7 else .03,
                Half=.015 if gap > 20+1e-7 else .03,
                Steps=.015 if gap > 30+1e-7 else .0225 if gap > 10+1e-7 else .03)


def replay_sized(chosen, decisions, strategy):
    """One order per selected contract. Reserve cash through the settlement tick."""
    cash = equity = peak = CAPITAL*100
    max_dd = locked = concurrent = requested = 0
    queue, trades = [], []

    def settle(before):
        nonlocal cash, equity, peak, max_dd
        while queue and queue[0]["label_ts"] < before:
            t = queue.pop(0)
            cash += 100*t["qty"]*t["win"]
            equity += round(100*t["pnl"])
            if not queue or queue[0]["label_ts"] != t["label_ts"]:
                peak = max(peak, equity)
                max_dd = max(max_dd, 100*(peak-equity)/peak)
            trades.append(dict(t, equity=equity/100))

    for row in sorted(chosen, key=lambda r: (r.entry_ts, r.event_id)):
        settle(row.entry_ts)
        d = decisions[row.event_id]
        fraction = d["fractions"][strategy]
        if not 0 < fraction <= .03 or row.entry_ts >= row.label_ts:
            raise ValueError("Invalid risk or timing")
        budget = min(cash, floor(equity*fraction + 1e-9))
        price = round(100*(1-row.yes_bid))
        requested += order(budget, price, budget)[0]
        qty, fee = order(budget, price, DEPTH)
        if not qty:
            continue
        stake = price*qty + fee
        cash -= stake
        if cash < 0 or stake > budget:
            raise ValueError("Budget exceeded")
        locked = max(locked, equity-cash)
        win = int(row.outcome_yes == 0)
        pnl = 100*qty*win - stake
        queue.append(dict(event_id=row.event_id, movie_id=row.movie_id, title=row.title,
                          ticker=row.ticker, strike=float(row.strike), side="NO",
                          entry_ts=int(row.entry_ts), close_ts=int(row.close_ts),
                          label_ts=int(row.label_ts), price=price/100, fee=fee/(100*qty),
                          qty=qty, stake=stake/100, pnl=pnl/100, win=win, prob=1-row.mid_price,
                          realized_roi=pnl/stake, fraction=fraction, gap_cents=d["gap_cents"]))
        queue.sort(key=lambda t: (t["label_ts"], t["event_id"]))
        concurrent = max(concurrent, len(queue))
    settle(float("inf"))
    if cash != equity:
        raise ValueError("Unreconciled settlement")
    sizes = [d["fractions"][strategy] for d in decisions.values()]
    summary = dict(strategy=strategy, capital=CAPITAL, depth=DEPTH, slip=0, equal=False,
                   films=len(trades), signals=len(chosen), candidates=len(chosen),
                   n_trades=len(trades), wins=sum(t["win"] for t in trades),
                   contracts=sum(t["qty"] for t in trades), requested=requested,
                   max_open=concurrent, peak_locked=locked/100, ending_equity=equity/100,
                   net_pnl=(equity-CAPITAL*100)/100, return_pct=equity/CAPITAL-100,
                   max_dd_pct=max_dd, mean_fraction=mean(sizes), reduced=sum(x < .03 for x in sizes),
                   avg_roi_pct=100*sum(t["realized_roi"] for t in trades)/max(1,len(trades)),
                   capital_days=sum(t["stake"]*(t["label_ts"]-t["entry_ts"])/86400 for t in trades))
    return summary, trades


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    source = Path("data/veto.json")
    veto = json.loads(source.read_text(encoding="utf8"))
    if any(digest(p) != v for p, v in veto["hashes"].items()):
        raise ValueError("Rebuild veto study before sizing")
    inputs = ["scripts/sizing_study.py", source.as_posix(), *veto["hashes"]]
    hashes = {p: digest(p) for p in inputs}
    rid = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    out = dict(run_id=rid, hashes=hashes, phase6_run=veto["phase6_run"], veto_run=veto["run_id"],
               horizon=7, capital=CAPITAL, depth=DEPTH, results=[], trades={}, decisions={}, comparisons=[],
               assumption="One NO per selected film, ample hypothetical liquidity. Missing forecasts use 3%. "
               "Flat controls use the ex-post arithmetic mean risk fraction, only for attribution.",
               inference="Paired dollars per event including abstentions. Pointwise 95% close-week bootstrap "
               "intervals. Holm adjustment across 24 contrasts per test. Weekly sign flips require symmetry. "
               "Compounding links weekly returns, so treat inference as exploratory.")
    for h in HORIZONS:
        frame = duckdb.read_parquet(f"data/pit_store/phase6_{h}_pure.parquet").df()
        universe = list(frame.itertuples())
        decisions = {d["event_id"]: d for d in veto["decisions"][str(h)]}
        chosen = [r for r in universe if r.event_id in decisions and decisions[r.event_id]["ticker"] == r.ticker]
        if len(chosen) != len(decisions) or len({r.event_id for r in chosen}) != len(chosen):
            raise ValueError("Candidate mismatch")
        for r in chosen:
            d = decisions[r.event_id]
            if d["entry_ts"] != r.entry_ts or r.snapshot_ts > r.entry_ts:
                raise ValueError("Timing mismatch")
            gap, _ = vetoes(d)
            d["fractions"] = fractions(gap)
        flats = {"Flat"+s: mean(d["fractions"][s] for d in decisions.values()) for s in POLICIES}
        for d in decisions.values():
            d["fractions"].update(flats)
        out["decisions"][str(h)] = list(decisions.values())
        books = {}
        for s in ("A", *POLICIES, *flats):
            stats, book = replay_sized(chosen, decisions, s)
            stats.update(horizon=h, opportunities=frame.event_id.nunique())
            out["results"].append(stats)
            books[s] = out["trades"][f"{h}-{s}"] = book
        baseline = [{k:v for k,v in t.items() if k not in ("fraction", "gap_cents")} for t in books["A"]]
        if baseline != veto["trades"][f"{h}-A"]:
            raise ValueError("Baseline differs from frozen veto study")
        for s in POLICIES:
            for control in ("A", "Flat"+s):
                out["comparisons"].append(dict(horizon=h, strategy=s, control=control,
                    **paired(universe, books[s], books[control]),
                    **sign_tests(universe, books[s], books[control])))
    holm(out["comparisons"], "p_raw", "p_adj")
    holm(out["comparisons"], "sign_p_raw", "sign_p_adj")
    Path("data/sizing.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    print(rid, [(r["strategy"], r["net_pnl"]) for r in out["results"] if r["horizon"] == 7])


if __name__ == "__main__":
    run()
