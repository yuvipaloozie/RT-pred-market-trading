"""Validate matched research before serving it offline or in Notebook 6."""
import hashlib
import json
from pathlib import Path

if __package__:
    from . import read_tearsheets
else:
    import read_tearsheets

FILES = {"calibration":"side_calibration", "stress":"common_stress",
         "sizing":"sizing_grid", "fills":"size_fill_stress"}


def load(root):
    root = Path(root)
    base = read_tearsheets.load(root)
    h = hashlib.sha256(base["run_id"].encode())
    data = {}
    for key, name in FILES.items():
        raw = (root/"data"/(name+".json")).read_bytes().replace(b"\r\n", b"\n")
        h.update(raw)
        d = data[key] = json.loads(raw)
        if any(d[field] != base[field] for field in ("early_run","dynamic_run")) or d["capital"] != 10000:
            raise ValueError(f"Different replay inputs for {name}")
    trials = data["calibration"]["replays"]
    thresholds = data["calibration"]["thresholds"]
    expected = {("A2",None,None)} | {("S3-NO",None,t) for t in thresholds}
    expected.update(("S3-2",y,n) for y in thresholds for n in thresholds)
    if len(trials)!=len(expected) or {(x["strategy"],x["yes_cents"],x["no_cents"]) for x in trials} != expected:
        raise ValueError("Incomplete threshold sweep")
    grid = data["sizing"]["rows"]
    combos = {(k,s,f,p,m) for k in base["events"] for s in [1,2,3] for f in [1,3,5,10]
              for p in [10,25,50,100] for m in ([None] if k=="A2" else [5,15,25,50])}
    keys = ("strategy","strikes","film_cap_pct","portfolio_cap_pct","kelly_pct")
    if len(grid)!=len(combos) or {tuple(row[k] for k in keys) for row in grid} != combos:
        raise ValueError("Incomplete sizing grid")
    for name, event in base["events"].items():
        sizing = next(x for x in grid if x["strategy"]==name and x["strikes"]==2 and
                      x["film_cap_pct"]==3 and x["portfolio_cap_pct"]==100 and x["kelly_pct"] in (None,15))
        trial = next(x for x in trials if x["strategy"]==name and x["yes_cents"] in (None,3)
                     and x["no_cents"] in (None,3))
        mid = base["marks"]["strategies"][name]["metrics"]["mid"]
        for row, field in [(sizing,"max_dd_pct"),(trial,"mid_dd_pct"),
                           (data["stress"]["scenarios"]["base"][name],"mid_dd_pct")]:
            if row["net_pnl"]!=event["net_pnl"] or abs(row[field]-mid["max_dd_pct"])>1e-6:
                raise ValueError(f"{name} baseline mismatch")
    data["run_id"] = h.hexdigest()[:16]
    return data


if __name__ == "__main__":
    print("Matched accounts",load(".")["run_id"])
