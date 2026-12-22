"""Fixed-contract NO veto study. Run with PYTHONPATH=src from repository root."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import binomtest

from rt_quant.backtest.phase6 import paired, replay
if __package__:
    from .run_variants import CAPITAL, HORIZONS, select
else:
    from run_variants import CAPITAL, HORIZONS, select

THRESHOLDS = (0, 10, 20, 30, 40)
DEPTH = 100_000


def vetoes(d):
    """Use the fee estimate at decision time. Actual replay charges rounded order fees."""
    if d["model"] == "cold_start":
        return None, []
    if d["model"] != "cat60_ridge40":
        raise ValueError("Expected a strict independent film forecast")
    gap = 100 * (d["cost"] - d["fundamental_no"])
    return gap, [k for k in THRESHOLDS if gap > k + 1e-7]


def sign_tests(rows, variant, base):
    """Two-sided tests on close-week sums in integer cents. Zero weeks cancel."""
    week = {r.event_id: (int(r.close_ts)//86400+3)//7 for r in rows}
    delta = defaultdict(int)
    for sign, book in ((1, variant), (-1, base)):
        for t in book:
            delta[week[t["event_id"]]] += sign*round(100*t["pnl"])
    x = np.array([v for _, v in sorted(delta.items()) if v], dtype=np.int64)
    n = len(x)
    if n <= 16:
        null = np.zeros(1, dtype=np.int64)
        for v in x:
            null = np.concatenate([null + v, null - v])
        p = float(np.mean(abs(null) >= abs(x.sum())))
    else:
        null = np.random.default_rng(1206).choice([-1, 1], size=(49999, n)) @ x
        p = (1 + int(np.sum(abs(null) >= abs(x.sum()))))/50000
    positive = int((x > 0).sum())
    return dict(p_raw=p, nonzero_weeks=n, positive_weeks=positive,
                sign_p_raw=float(binomtest(positive, n).pvalue) if n else 1.)


def holm(results, key, dest):
    bound = 0.
    for i, r in enumerate(sorted(results, key=lambda r: r[key])):
        bound = max(bound, min(1., (len(results)-i)*r[key]))
        r[dest] = bound


def study(frame, forecasts, h):
    if set(forecasts) != set(frame.event_id):
        raise ValueError("Missing or unexpected forecast")
    chosen, decisions = select(frame, forecasts)
    universe = list(frame.itertuples())
    results, comparisons, books = [], [], {}
    for d in decisions.values():
        # Discard unused calibrated gates from the shared selector.
        for key in ("A", "B", "C", "D", "calibrated_no"):
            d.pop(key)
        gap, reject = vetoes(d)
        d.update(gap_cents=gap, forecast_yes=None if gap is None else 1-d["fundamental_no"],
                 breakeven_yes=1-d["cost"], vetoes=reject)
    for k in (None, *THRESHOLDS):
        strategy = "A" if k is None else f"V{k}"
        admitted = [r for r in chosen if k not in decisions[r.event_id]["vetoes"]]
        summary, trades = replay(admitted, "NO", CAPITAL, depth=DEPTH)
        books[strategy] = trades
        rejected = [t for t in books["A"] if k in decisions[t["event_id"]]["vetoes"]]
        summary.update(strategy=strategy, horizon=h, threshold=k, opportunities=frame.event_id.nunique(),
                       candidates=len(chosen), vetoes=len(chosen)-len(admitted),
                       net_pnl=round(summary["ending_equity"]-CAPITAL, 2),
                       avoided_losses=sum(1-t["win"] for t in rejected),
                       missed_wins=sum(t["win"] for t in rejected),
                       loss_saved=round(-sum(t["pnl"] for t in rejected if not t["win"]), 2),
                       profit_missed=round(sum(t["pnl"] for t in rejected if t["win"]), 2))
        results.append(summary)
        if k is not None:
            comparisons.append(dict(horizon=h, strategy=strategy, control="A", threshold=k,
                **paired(universe, trades, books["A"]), **sign_tests(universe, trades, books["A"])))
    baseline = {t["event_id"]: t for t in books["A"]}
    for e, d in decisions.items():
        t = baseline.get(e, {})
        d.update(baseline_pnl=t.get("pnl"), baseline_win=t.get("win"))
    return results, comparisons, books, list(decisions.values())


def run():
    data = Path("data")
    phase6 = json.loads((data/"phase6.json").read_text(encoding="utf8"))
    forecasts = json.loads((data/"fundamental_pit.json").read_text(encoding="utf8"))
    out = dict(phase6_run=phase6["run_id"], capital=CAPITAL, depth=DEPTH, horizon=7, focus=20,
               thresholds=THRESHOLDS, results=[], comparisons=[], trades={}, decisions={},
               assumptions="One fixed NO per event. Veto only when model YES exceeds break-even YES "
               "by strictly more than the threshold. Cold starts pass. Depth is hypothetical. "
               "Saved losses and missed profits use baseline size. Remaining trades compound independently.",
               inference="Paired dollars per event including abstentions. Pointwise 95% intervals from "
               "10000 close-week bootstrap draws. Two-sided p_raw flips weekly sums under symmetry "
               "(exact through 16 nonzero weeks, otherwise 49999 draws). sign_p_raw counts positive "
               "versus negative weeks. Holm adjustment separately across 20 contrasts per test. "
               "Shared equity creates dependence, so this is exploratory.")
    inputs = [data/"fundamental_pit.json", Path("scripts/run_variants.py"), Path("scripts/veto_study.py"),
              Path("src/rt_quant/backtest/phase6.py"), Path("scripts/fundamental_pit.py")]
    for h in HORIZONS:
        path = data/"pit_store"/f"phase6_{h}_pure.parquet"
        inputs.append(path)
        selected = [f for f in forecasts if f["horizon"] == h]
        mapping = {f["event_id"]: f for f in selected}
        if len(mapping) != len(selected):
            raise ValueError("Duplicate forecast")
        results, comparisons, books, decisions = study(duckdb.read_parquet(str(path)).df(), mapping, h)
        out["results"].extend(results)
        out["comparisons"].extend(comparisons)
        out["trades"].update({f"{h}-{key}": trades for key, trades in books.items()})
        out["decisions"][str(h)] = decisions
    holm(out["comparisons"], "p_raw", "p_adj")
    holm(out["comparisons"], "sign_p_raw", "sign_p_adj")
    out["hashes"] = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    out["run_id"] = hashlib.sha256(json.dumps(out["hashes"], sort_keys=True).encode()).hexdigest()[:16]
    (data/"veto.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    print(out["run_id"])
    for r in out["results"]:
        print(r["horizon"], r["strategy"], r["n_trades"], r["net_pnl"])


if __name__ == "__main__":
    run()
