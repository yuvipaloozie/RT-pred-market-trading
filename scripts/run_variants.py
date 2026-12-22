"""Fixed NO selection, crossed with two independent accept/skip decisions."""
import hashlib
import json
from math import isfinite
from pathlib import Path

import duckdb
from rt_quant.backtest.phase6 import candidates, paired, replay

CAPITAL = 10_000
DEPTH = 100
HORIZONS = (14, 10, 7, 5)


def decision(row, forecast):
    """The quote determines the contract. Neither filter can change the strike."""
    if row.snapshot_ts > row.entry_ts or row.max_train_ts >= row.entry_ts:
        raise ValueError("Late input to calibration")
    if forecast["entry_ts"] != row.entry_ts:
        raise ValueError("Mismatched forecast time")
    if (forecast.get("max_train_ts") or 0) >= row.entry_ts:
        raise ValueError("Unsettled training label")
    if (forecast.get("feature_cutoff_ts") or 0) > row.entry_ts:
        raise ValueError("Late feature")
    price = round(1-row.yes_bid, 2)
    # Expected unit fee at the quote. Actual fees round up on the filled order.
    cost = price + .07*price*(1-price)
    p_no = 1-row.p_m2
    model = forecast["model"]
    ml_no = None if model=="cold_start" else 1-forecast["p_yes"][row.ticker]
    for p in (p_no, ml_no):
        if p is not None and not (isfinite(p) and 0 <= p <= 1):
            raise ValueError("Invalid probability")
    cal = p_no-cost >= .03-1e-9
    allow = ml_no is None or ml_no >= cost-1e-9
    return dict(event_id=row.event_id, title=row.title, ticker=row.ticker, entry_ts=int(row.entry_ts),
                price=price, cost=cost, calibrated_no=p_no, fundamental_no=ml_no, model=model,
                score=forecast.get("score") if ml_no is not None else None,
                A=True, B=cal, C=allow, D=cal and allow)


def select(rows, forecasts):
    chosen, decisions = [], {}
    for event, group in rows.groupby("event_id",sort=True):
        candidates_no = candidates(group.sort_values("strike").itertuples(), "NO")
        best = max(candidates_no,key=lambda c:c[0],default=None)
        if best is None:
            continue
        row = best[2]
        chosen.append(row)
        decisions[event] = decision(row,forecasts[event])
    return chosen, decisions


def compare(frame, forecasts, horizon, depth=DEPTH, slip=0):
    chosen, decisions = select(frame, forecasts)
    results, books, comparisons = [], {}, []
    for variant in "ABCD":
        admitted = [r for r in chosen if decisions[r.event_id][variant]]
        stats, trades = replay(admitted,"NO",CAPITAL,depth=depth,slip=slip)
        for t in trades:
            d = decisions[t["event_id"]]
            t.update(calibrated_no=d["calibrated_no"],fundamental_no=d["fundamental_no"],
                     score=d["score"])
        books[variant] = trades
        control = {"C":"A","D":"B"}.get(variant)
        rejected = [t for t in books.get(control,[]) if not decisions[t["event_id"]][variant]]
        stats.update(strategy=variant, horizon=horizon, opportunities=frame.event_id.nunique(),
                     candidates=len(chosen), net_pnl=round(stats["ending_equity"]-CAPITAL,2),
                     avoided_losses=sum(1-t["win"] for t in rejected),
                     missed_wins=sum(t["win"] for t in rejected),
                     loss_saved=round(-sum(t["pnl"] for t in rejected if not t["win"]),2),
                     profit_missed=round(sum(t["pnl"] for t in rejected if t["win"]),2))
        results.append(stats)
    if depth==DEPTH and not slip:
        universe=list(frame.itertuples())
        for variant,control in [("B","A"),("C","A"),("D","B"),("D","A")]:
            comparisons.append(dict(horizon=horizon,strategy=variant,control=control,
                **paired(universe,books[variant],books[control])))
    return results,books,comparisons,list(decisions.values())


def run():
    data=Path("data")
    forecasts=json.loads((data/"fundamental_pit.json").read_text(encoding="utf8"))
    base=json.loads((data/"phase6.json").read_text(encoding="utf8"))
    inputs=[Path("scripts/run_variants.py"),Path("scripts/fundamental_pit.py"),
            data/"fundamental_pit.json", Path("src/rt_quant/backtest/phase6.py"),
            data/"pit_store/wiki_revisions_pit.parquet",data/"pit_store/movies.parquet",
            data/"phase2b/wiki_t14_production.parquet",data/"kalshi_rt_markets.json"]
    inputs.extend(sorted(Path("src/rt_quant/models").glob("*.py")))
    out=dict(capital=CAPITAL,horizon=7,phase6_run=base["run_id"],results=[],trades={},
             comparisons=[],decisions={},stress=[],lag365=[],
             assumption="One NO contract series per film, nearest 50¢. Each account risks up to 3% of equity. Fills assume up to 100 contracts at the quoted price. Historical depth is unknown.")
    for h in HORIZONS:
        path=data/"pit_store"/f"phase6_{h}_pure.parquet"
        inputs.append(path)
        inputs.append(data/"pit_store"/f"phase6_{h}_all.parquet")
        frame=duckdb.read_parquet(str(path)).df()
        selected=[f for f in forecasts if f["horizon"]==h]
        mapping={f['event_id']:f for f in selected}
        if len(mapping)!=len(selected) or set(mapping)!=set(frame.event_id):
            raise ValueError(f"Forecast coverage mismatch at T-{h}")
        stats,books,paired_stats,decisions=compare(frame,mapping,h)
        out['results'].extend(stats)
        out['trades'].update({f"{h}-{k}":v for k,v in books.items()})
        out['comparisons'].extend(paired_stats)
        out['decisions'][str(h)]=decisions
        if all(f.get('lag365') for f in selected):
            lagged={e:dict(f,**f['lag365']) for e,f in mapping.items()}
            out['lag365'].extend(compare(frame,lagged,h)[0])
        for depth,slip in [(25,0),(250,0),(10000,0),(100,1),(100,3),(100,5)]:
            out['stress'].extend(compare(frame,mapping,h,depth,slip)[0])
        for s in stats:
            print(h,s["strategy"],s["n_trades"],s["ending_equity"],s["avoided_losses"],s["missed_wins"])
    out['hashes']={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    out['run_id']=hashlib.sha256(json.dumps(out['hashes'],sort_keys=True).encode()).hexdigest()[:16]
    tmp=data/'variants.tmp'
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(data/'variants.json')


if __name__=="__main__":
    run()
