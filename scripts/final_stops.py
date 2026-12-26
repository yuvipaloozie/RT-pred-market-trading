"""Last downside-only sensitivity check, using the original exit replay and fees."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import read_exits
else:
    import read_exits


STOPS = (40, 50, 55, 60, 65, 70, 75, 80, 90, 100)
SCENARIOS = ("base", "frozen", "slip2", "slip5", "thin", "delay")
SOURCE = Path("scripts/final_stops.py")
OUTPUT = Path("data/final_stops.json")


def checksum(report):
    payload = {k: v for k, v in report.items() if k != "run_id"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def load(root):
    """Read the published grid without the raw quote archive."""
    root = Path(root)
    previous = read_exits.load(root)
    report = json.loads((root / OUTPUT).read_bytes())
    source = (root / SOURCE).read_bytes().replace(b"\r\n", b"\n")
    if (report["exit_run"] != previous["run_id"] or report["run_id"] != checksum(report)
            or hashlib.sha256(source).hexdigest() != report["source_sha256"]):
        raise ValueError("Stale stop study. Rebuild scripts/final_stops.py")
    return report


def fill_losses(trades, stop):
    """One observation per sold leg at its actual execution price before fees."""
    drops = [100 * (1 - t["exit_price"] / t["price"]) for t in trades if t["exit_qty"]]
    return dict(median_drop_pct=median(drops) if drops else None,
                past_trigger_count=sum(drop > stop + 1e-7 for drop in drops))


def run():
    if __package__:
        from . import exit_engine as engine, exit_study as study
    else:
        import exit_engine as engine, exit_study as study

    previous = read_exits.load(".")
    for path, expected in previous["hashes"].items():
        if study.digest(Path(path)) != expected:
            raise ValueError(f"Changed exit-study input {path}")
    accounts = engine.load()
    dates, cutoff = study.cohort_dates(accounts.books)
    old = {(r["strategy"], r["rule"], r["scenario"]): r for r in previous["rows"]}
    rows, tests = [], []
    for name in study.NAMES:
        hold = accounts.books[name]
        for stop in STOPS:
            kind, threshold = ("hold", 0) if stop == 100 else ("relative", stop)
            rule = "hold" if stop == 100 else f"relative{stop}"
            group = []
            for scenario in SCENARIOS:
                settings, _ = study.SCENARIOS[scenario]
                metrics, trades = engine.replay(accounts, name, kind, threshold, **settings)
                row = study.snapshot(name, rule, scenario, metrics, trades, hold)
                if rule in study.RULES and row != old[name, rule, scenario]:
                    raise ValueError(f"Replay changed {name} {rule} {scenario}")
                group.append(dict(row, stop=stop, **fill_losses(trades, stop)))
                if scenario == "base" and stop != 100:
                    paired = study.paired(hold, trades, dates, cutoff)
                    test = dict(strategy=name, rule=rule, stop=stop, **paired)
            rows.extend(group)
            if stop != 100:
                test["positive_scenarios"] = sum(r["delta"] > 0 for r in group)
                tests.append(test)

    # The initial study already included the 40%, 50% and 60% thresholds.
    study.holm(tests, "p", "p_holm")
    family = {(t["strategy"], t["rule"]): t for t in previous["diagnostics"]}
    for t in tests:
        key = t["strategy"], t["rule"]
        if key in family and family[key]["p"] != t["p"]:
            raise ValueError(f"Changed paired test {key}")
        family[key] = t
    study.holm(family.values(), "p", "p_holm_all")
    report = dict(
        capital=previous["capital"], early_run=previous["early_run"], dynamic_run=previous["dynamic_run"],
        exit_run=previous["run_id"], source_sha256=study.digest(SOURCE),
        seed=study.SEED, draws=study.DRAWS, family_size=len(family),
        split_date=datetime.fromtimestamp(cutoff, timezone.utc).date().isoformat(),
        stops=STOPS, scenarios=SCENARIOS, rows=rows, diagnostics=tests,
        method="100 means hold to settlement. All other values are percentage declines from entry. "
               "Entry signals stay fixed. Drops use the sale price before fees, equally weighted by sold leg. Paired changes use "
               "whole films grouped into 28-day entry blocks. Holm corrections cover this grid and "
               "the union with the prior exit study separately. Both reuse the same history.")
    report["run_id"] = checksum(report)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(report["run_id"], len(rows), "accounts", len(tests), "paired comparisons")


if __name__ == "__main__":
    run()
