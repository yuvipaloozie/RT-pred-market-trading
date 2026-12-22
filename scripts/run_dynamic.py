"""Daily first-eligible film portfolios on frozen historical observations."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import duckdb
from dynamic_replay import STRATEGIES, replay
from dynamic_coverage import SOURCES, audit
from veto_study import holm, sign_tests
from rt_quant.backtest.phase6 import paired

CONTRASTS = (("S3-2","S3-1"), ("S3-L","S3-2"), ("A2","A1"),
             ("S3-1","A1"), ("S3-2","A2"))
DATA = Path("data")
PANEL = DATA/"pit_store/dynamic_pure.parquet"


def run():
    frame = duckdb.read_parquet(str(PANEL)).df().sort_values(["entry_ts","event_id","strike"])
    universe = list(frame.drop_duplicates("event_id").itertuples())
    files = [*SOURCES, PANEL, DATA/"dynamic_inputs.json", DATA/"phase6.json",
             Path("src/rt_quant/backtest/phase6.py"),
             *(Path("scripts")/name for name in ("dynamic_inputs.py","dynamic_replay.py",
                                                "run_dynamic.py","veto_study.py"))]
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    rid = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    phase = json.loads((DATA/"phase6.json").read_text(encoding="utf8"))["run_id"]
    out = dict(run_id=rid, phase6_run=phase, hashes=hashes, capital=10000, depth=100000,
               opportunities=len(universe), observations=len(frame), results=[], trades={},
               comparisons=[], sensitivity={}, window=[14,5],
               assumptions="Daily completed quotes and full fills. Historical pre-embargo proxy only. "
                           "No verified contemporaneous zero-review history. S3 refitted point in time.",
               inference="Paired dollars per film with zero for abstention. 10,000 close-week bootstrap "
                         "draws, pointwise intervals. Two-sided week sign flips adjusted over five tests. "
                         "Compounding and overlapping positions limit independence.")
    books = out["trades"]
    for key in STRATEGIES:
        result, book = replay(frame, key)
        films = Counter(t["event_id"] for t in book)
        results = dict(result, strategy=key, dual_films=sum(v==2 for v in films.values()),
                       yes_count=sum(t["side"]=="YES" for t in book),
                       no_count=sum(t["side"]=="NO" for t in book))
        out["results"].append(results)
        books[key] = book
        out["sensitivity"][key] = {}
        for name, rows, slip in (("t7",frame[frame.horizon_days==7],0), ("slip1",frame,1)):
            check,_ = replay(rows,key,slip=slip)
            out["sensitivity"][key][name] = {k:check[k] for k in ("films","net_pnl","max_dd_pct")}
        print(key, len(films), results["dual_films"],result["net_pnl"],result["max_dd_pct"])
    for strategy, control in CONTRASTS:
        v, a = books[strategy], books[control]
        out["comparisons"].append(dict(strategy=strategy, control=control,
            **paired(universe,v,a), **sign_tests(universe,v,a)))
    holm(out["comparisons"],"p_raw","p_adj")
    holm(out["comparisons"],"sign_p_raw","sign_p_adj")
    out["coverage"] = audit(frame, books["S3-2"])
    tmp = DATA/"dynamic.tmp"
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(DATA/"dynamic.json")
    print("Dynamic run",rid)


if __name__ == "__main__":
    run()
