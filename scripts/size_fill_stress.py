"""Stress higher two-strike allocations with adverse prices and limited depth."""
import hashlib
from itertools import product
import json

if __package__:
    from . import sizing_grid as grid
else:
    import sizing_grid as grid


SCENARIOS = [(100000, 0), (100000, 2), (250, 2), (100, 5)]


def publish():
    study = json.loads((grid.DATA / "sizing_grid.json").read_bytes())
    df = grid.load_rows()
    mark = grid.valuation(df)
    scans = list(df.itertuples(index=False))
    rows = []
    for strategy in grid.STRATEGIES:
        fractions = [None] if strategy == "A2" else [15, 50]
        for k, film, (depth, slip) in product(fractions, [3, 5, 10], SCENARIOS):
            config = dict(strategy=strategy, strikes=2, kelly_pct=k, film_cap_pct=film,
                          portfolio_cap_pct=100)
            stats, trades = grid.replay(scans, strategy, kelly=(k or 15)/100, film_cap=film/100,
                                        depth=depth, slip=slip)
            mid = mark(trades)
            row = dict(config, depth=depth, slip=slip)
            for field in ("films", "n_trades", "contracts", "return_pct", "net_pnl",
                          "ending_equity", "peak_exposure_pct"):
                row[field] = stats[field]
            for field in ("avg_exposure_pct", "sharpe", "max_dd_pct", "cagr_pct"):
                row[field] = mid[field]
            if not slip:
                reference, = [r for r in study["rows"] if config.items() <= r.items()]
                if any(reference[key] != value for key, value in row.items()
                       if key not in ("depth", "slip")):
                    raise ValueError(f"Unmatched base sizing result {config}")
            if any(t["qty"] > depth or round(100*(t["price"]-t["quote"])) != slip for t in trades):
                raise ValueError("Fill stress mismatch")
            rows.append(row)
    report = dict(grid_run=study["run_id"], capital=10000, rows=rows,
                  early_run=study["early_run"], dynamic_run=study["dynamic_run"],
                  method="Two strikes maximum. Apply adverse cents after selection. Cap contracts "
                         "per strike and leave any unfilled budget in cash. Recompute fees, "
                         "future budgets and daily midpoint marks. No borrowing.")
    report["run_id"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16]
    (grid.DATA / "size_fill_stress.json").write_text(
        json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(report["run_id"], len(rows), "runs")


if __name__ == "__main__":
    publish()
