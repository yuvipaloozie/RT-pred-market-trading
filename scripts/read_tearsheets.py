"""Read and cross-check the three published, offline research reports."""
import hashlib
import json
from pathlib import Path


def load(root):
    root = Path(root)
    report = json.loads((root/"data/tearsheets.json").read_bytes())
    parts = {"data/daily_marks.json":"marks", "data/edge_frequency.json":"frequency"}
    inputs = {*parts, "data/early.json", "data/dynamic.json",
              "scripts/daily_marks.py", "scripts/edge_frequency.py", "scripts/tearsheets.py",
              "scripts/dynamic_replay.py", "scripts/overlay_replay.py", "scripts/four_stress.py"}
    if set(report["hashes"]) != inputs:
        raise ValueError("Unexpected report inputs")
    for name, expected in report["hashes"].items():
        raw = (root/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected and hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest() != expected:
            raise ValueError(f"Stale report input {name}. Rebuild the tearsheets.")
        if name in parts:
            report[parts[name]] = json.loads(raw)
    marks, frequency = report["marks"], report["frequency"]
    if (marks["start"],marks["end"]) != (frequency["start"],frequency["end"]):
        raise ValueError("Different research calendars")
    for k, stats in report["events"].items():
        paths = marks["strategies"][k]
        for field in ("nav","bid_nav","settled_nav","cash"):
            curve = paths[field]
            if len(curve)!=len(marks["dates"]) or abs(curve[-1]-10000-stats["net_pnl"]) > .005:
                raise ValueError(f"Unreconciled {k} {field}")
        cohorts = frequency["strategies"][k]
        if abs(sum(cohorts[b]["net_pnl"] for b in ("low","high"))-stats["net_pnl"]) > .005:
            raise ValueError(f"Unreconciled {k} frequency cohorts")
    return report
