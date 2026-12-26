"""Load the exit study without needing the raw candles on the dashboard."""
import hashlib
import json
from pathlib import Path

if __package__:
    from . import read_tearsheets
else:
    import read_tearsheets


def validate(report, baseline):
    if report["capital"] != 10000 or any(report[k] != baseline[k] for k in ("early_run","dynamic_run")):
        raise ValueError("Exit report and hold accounts have different inputs")
    names = set(baseline["events"])
    rules = {x["id"] for x in report["rules"]}
    scenarios = {x["id"] for x in report["scenarios"]}
    if not {"hold","stop30","refresh","time1","film30","partial20"} <= rules or not {
            "base","frozen","slip1","slip2","slip5","depth100","delay","thin"} <= scenarios:
        raise ValueError("Missing required exit comparisons")
    expected = {(name,r,s) for name in names for r in rules for s in scenarios}
    for row in report["rows"]:
        name,r,s = row["strategy"],row["rule"],row["scenario"]
        if (name,r,s) not in expected:
            raise ValueError("Unknown or repeated exit account")
        expected.remove((name,r,s))
        hold = baseline["events"][name]
        net = row["net_pnl"]
        if abs(net-hold["net_pnl"]-row["delta"])>.005 or abs(net/100-row["return_pct"])>.005:
            raise ValueError("Exit profit mismatch")
        if not 0 <= row["winners_sold"] <= row["exit_legs"] <= hold["legs"]:
            raise ValueError("Inconsistent exit counts")
        if s=="frozen" and row["contracts"] != hold["contracts"]:
            raise ValueError("Changed frozen quantity")
        if r=="hold":
            mid = baseline["marks"]["strategies"][name]["metrics"]["mid"]
            if net != hold["net_pnl"] or row["exit_legs"] or row["exit_fees"] or any(
                    abs(row[k]-mid[k])>.0001 for k in ("sharpe","max_dd_pct")):
                raise ValueError("Changed hold account")
    tests = report["diagnostics"]
    if expected or len(tests)!=len(names)*(len(rules)-1) or {
            (t["strategy"],t["rule"]) for t in tests} != {(k,r) for k in names for r in rules-{"hold"}}:
        raise ValueError("Incomplete exit study")


def load(root):
    root = Path(root)
    report = json.loads((root/"data/exit_study.json").read_bytes())
    validate(report, read_tearsheets.load(root))
    payload = {k:v for k,v in report.items() if k!="run_id"}
    if hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()[:16] != report["run_id"]:
        raise ValueError("Exit report checksum mismatch")
    for path in ["scripts/exit_engine.py","scripts/exit_study.py","scripts/dynamic_inputs.py",
                 "scripts/sizing_grid.py","scripts/veto_study.py","src/rt_quant/backtest/phase6.py",
                 "data/daily_marks.json","data/early.json","data/dynamic.json"]:
        raw = (root/path).read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(raw).hexdigest()!=report["hashes"][path]:
            raise ValueError(f"Stale exit report. Rebuild after changes to {path}")
    return report


if __name__=="__main__":
    print("Exit study",load(".")["run_id"])
