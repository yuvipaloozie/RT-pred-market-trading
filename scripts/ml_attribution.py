"""Historical bridge from A2 Protected to S3-NO Protected. No paper writes."""
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import stop_caps
else:
    import stop_caps

OUTPUT = Path("dashboard/src/lib/mlAttribution.json")
DAY = 86400


def compare(results):
    (base, dates, a), (fixed, fixed_dates, b), (kelly, kelly_dates, c) = results
    fields = ("event_id", "ticker", "side", "entry_ts", "price", "trigger_ts", "exit_ts")
    if fixed_dates != kelly_dates or [tuple(t[k] for k in fields) for t in b] != [
            tuple(t[k] for k in fields) for t in c]:
        raise ValueError("Sizing changed the trade set or exit times")
    if not fixed_dates.keys() <= dates.keys():
        raise ValueError("Revisit the film attribution for non-overlapping selections")

    # Preserve A2 entry order for the seeded bootstrap. Use integer cents throughout.
    gains = dict.fromkeys(dates, 0)
    for sign, book in ((-1, a), (1, b)):
        for trade in book:
            gains[trade["event_id"]] += sign * round(trade["pnl"] * 100)
    selection = sum(gains.values())
    if selection != round(100*(fixed["net_pnl"]-base["net_pnl"])):
        raise ValueError("Film gains do not reconcile")
    sizing = round(100*(kelly["net_pnl"]-fixed["net_pnl"]))
    blocks = defaultdict(int)
    origin = min(dates.values())
    for film, ts in dates.items():
        blocks[(ts-origin)//(28*DAY)] += gains[film]
    draws = np.random.default_rng(42).choice(list(blocks.values()), (10000,len(blocks))).sum(1)
    skipped = sum(gains[k] for k in dates.keys()-fixed_dates.keys())
    metrics = ("films", "n_trades", "net_pnl", "return_pct", "sharpe", "max_dd_pct", "peak_exposure_pct")
    return dict(rows=[dict(label=label, **{k: row[k] for k in metrics}) for label,row in
                      zip(("A2 Protected","S3-NO Fixed","S3-NO Protected"),(base,fixed,kelly))],
                selection=selection/100, sizing=sizing/100, total=(selection+sizing)/100,
                skipped=skipped/100, shared=(selection-skipped)/100,
                skipped_films=len(dates)-len(fixed_dates),
                changed_dates=sum(dates[k]!=v for k,v in fixed_dates.items()),
                changed_qty=sum(x["qty"]!=y["qty"] for x,y in zip(b,c)),
                selection_ci95=np.round(np.quantile(draws,[.025,.975])/100,2).tolist(),
                blocks=len(blocks), seed=42, draws=10000, block_days=28)


def run():
    if __package__:
        from . import exit_engine as engine
    else:
        import exit_engine as engine
    study = stop_caps.load(".")
    data, scans = stop_caps.prepare(engine, list(engine.grid.load_rows().itertuples(index=False)))

    def equal_weight(*args):
        candidate = engine.grid._candidate(*args)
        # Keep S3 eligibility and ranking. The planner splits the 3% film cap equally.
        return (candidate[0], 3000, *candidate[2:]) if candidate else None

    fixed_engine = SimpleNamespace(**vars(engine))
    fixed_engine.grid = SimpleNamespace(_candidate=equal_weight)
    results = []
    for replay, name, kelly in ((engine,"A2",None),(fixed_engine,"S3-NO",50),(engine,"S3-NO",50)):
        row, dates, book = stop_caps.plan(replay, data, scans, name, kelly, 100, True)
        if replay is engine:
            ref, = [r for r in study["rows"] if r["strategy"]==name and r["kelly_pct"]==kelly
                    and r["rule"]=="relative60" and r["portfolio_cap_pct"]==100]
            for field in ("net_pnl","films","n_trades","sharpe","max_dd_pct"):
                if not np.isclose(row[field], ref[field], atol=1e-8, rtol=0):
                    raise ValueError(f"{name} disagrees with stop study on {field}")
        results.append((row,dates,book))
    report = compare(results)
    report["stop_run"] = study["run_id"]
    report["run_id"] = stop_caps.fingerprint(report)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


def load(root):
    report = json.loads((Path(root)/OUTPUT).read_bytes())
    if report["stop_run"] != stop_caps.load(root)["run_id"] or report["run_id"] != stop_caps.fingerprint(report):
        raise ValueError("Stale attribution report")
    return report


if __name__ == "__main__":
    run()
