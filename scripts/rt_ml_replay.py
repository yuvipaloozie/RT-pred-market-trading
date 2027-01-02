"""Offline ML comparisons on the audited $10k S3-NO Protected account.

The caller supplies out-of-time YES probabilities on the full dynamic panel.
Only these probabilities can change. Training cutoffs for the candidate models
are checked upstream. Execution stresses keep the fitted models unchanged.
No paper ledger, scanner or archived report is written here.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import audit_paper_timing as audit
else:
    import audit_paper_timing as audit


ACCOUNT = "S3-NO Protected"
REFERENCE = "S3-NO"
KEY = ["event_id", "ticker", "entry_ts"]
# Public report name, maximum age of entry quote in hours, entry depth.
CASES = {
    "base": ("Base", 24, 100000),
    "depth100": ("100 contracts", 24, 100),
    "no_conflict": ("Consistent schedules", 24, 100000),
    "fresh12h": ("12h", 12, 100000),
    "fresh6h": ("6h", 6, 100000),
}
METRICS = ("ending_equity", "net_pnl", "return_pct", "max_dd_pct", "sharpe",
           "peak_exposure_pct", "films", "n_trades", "contracts", "triggered",
           "exited", "entry_fees", "exit_fees")


def _align(panel, canonical, values):
    """Match forecasts by scan and strike, even when feature rows were sorted."""
    if isinstance(values, pd.Series) and not values.index.equals(panel.index):
        raise ValueError("Forecast index differs from the supplied panel")
    p = np.asarray(values, dtype=float)
    if p.shape != (len(panel),) or not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Expected one finite YES probability in [0,1] per row")
    source = pd.MultiIndex.from_frame(panel[KEY])
    target = pd.MultiIndex.from_frame(canonical[KEY])
    if (not source.is_unique or not target.is_unique or len(source) != len(target)
            or not target.isin(source).all()):
        raise ValueError("Forecasts must cover the full frozen scan panel exactly once")
    return pd.Series(p, index=source).reindex(target).to_numpy()


def _scenarios(data, scans, conflicts):
    """Rebuild each account, including retries, cash recycling and daily marks."""
    result = {}
    for case, (_, hours, depth) in CASES.items():
        selected = [(key, [r for r in group if 0 <= r.entry_ts-r.snapshot_ts <= hours*3600])
                    for key, group in scans if case != "no_conflict" or key[1] not in conflicts]
        paths, trades = audit.account(data, selected, ACCOUNT, depth)
        audit.reconcile(data, selected, paths, trades, stop=True)
        row = {k: paths[k] for k in METRICS}
        if case == "base":
            # Pair every film across models, including films that either one skips.
            cents = {event: 0 for (_, event), _ in scans}
            for t in trades:
                cents[t["event_id"]] += round(t["pnl"]*100)
            if sum(cents.values()) != round(paths["net_pnl"]*100):
                raise ValueError("Film P&L failed to reconcile")
            row["film_pnl"] = {film: v/100 for film, v in cents.items()}
            nav = paths["nav"]
        result[case] = row
    return result, nav


def _verify_reference(data, base, nav):
    report = json.loads(Path("data/rt_timing.json").read_bytes())
    if report["stop_run"] != audit.stop_caps.load(".")["run_id"]:
        raise ValueError("Stale timing audit")
    with Path("data/paper_rules_replay.csv").open() as stream:
        daily = list(csv.DictReader(stream))
    if [r["date"] for r in daily] != list(data.dates) or [float(r[ACCOUNT]) for r in daily] != nav:
        raise ValueError("S3-NO daily path differs from the published benchmark")
    for case, (label, _, _) in CASES.items():
        metrics = base[case]
        compared = dict(equity=metrics["ending_equity"], orders=metrics["n_trades"], films=metrics["films"])
        if compared != report["cases"][label][ACCOUNT]:
            raise ValueError(f"Reference replay disagrees with timing audit for {label}")


def compare(panel, forecasts):
    """Return metrics by model and scenario. Supply vectors in panel row order."""
    if not __debug__:
        raise RuntimeError("The timing audit requires assertions")
    if REFERENCE in forecasts:
        raise ValueError("S3-NO is reserved for the frozen reference")
    canonical = audit.engine.grid.load_rows()
    aligned = {name: _align(panel, canonical, p) for name, p in forecasts.items()}
    conflicts = audit.conflicting_schedules()
    output = {}
    for name, p in [(REFERENCE, canonical.p_s3), *aligned.items()]:
        rows = list(canonical.assign(p_s3=p).itertuples(index=False))
        if name == REFERENCE:
            audit.verify_settlements(rows)
        data, scans = audit.stop_caps.prepare(audit.engine, rows)
        output[name], nav = _scenarios(data, scans, conflicts)
        if name == REFERENCE:
            _verify_reference(data, output[name], nav)
    return output
