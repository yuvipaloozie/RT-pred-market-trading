"""A2 stake reductions, NO-only selection and matched controls. No tuning."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np

from overlay_replay import replay
from rt_quant.backtest.phase6 import paired
from veto_study import holm, sign_tests

DATA = Path("data")
PANEL = DATA/"pit_store/overlay_forecasts.parquet"
SIZING = ("Light","Half","Steps")
POLICIES = ("A2",*SIZING,"S3-NO","S3-2")


def read(path):
    return path.read_text(encoding="utf8")


def summarize(stats, book):
    counts = Counter(t["event_id"] for t in book)
    return dict(stats, dual_films=sum(n==2 for n in counts.values()),
                yes_count=sum(t["side"]=="YES" for t in book),
                no_count=sum(t["side"]=="NO" for t in book),
                reduced=sum(t.get("multiplier",1)<1 for t in book),
                pnl_by_year={str(year):round(sum(t["pnl"] for t in book
                    if datetime.fromtimestamp(t["label_ts"],timezone.utc).year==year),2)
                    for year in sorted({datetime.fromtimestamp(t["label_ts"],timezone.utc).year for t in book})})


def brier_gain(frame):
    """Paired change in squared probability error. Average within film, then across films."""
    sample = frame[frame.a2_selected & ~frame.film_cold].copy()
    sample["week"] = (sample.close_ts.astype(int)//86400+3)//7
    sample["gain"] = (sample.p_s3_no_film-sample.outcome_yes)**2-(sample.p_s3-sample.outcome_yes)**2
    films = sample.groupby("event_id").agg(week=("week","min"),gain=("gain","mean"))
    values = films.groupby("week").gain.agg(["sum","count"]).to_numpy()
    draws = np.random.default_rng(612).integers(len(values),size=(10000,len(values)))
    boot = values[draws].sum(axis=1)
    return dict(mean=float(films.gain.mean()),ci=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
                weeks=len(values),films=len(films))


def run():
    dynamic = json.loads(read(DATA/"dynamic.json"))
    metrics = json.loads(read(DATA/"overlay_metrics.json"))
    if metrics["dynamic_run"] != dynamic["run_id"]:
        raise ValueError("Stale forecasts")
    frame = duckdb.read_parquet(str(PANEL)).df().sort_values(["entry_ts","event_id","strike"])
    files = [PANEL, DATA/"dynamic.json",DATA/"overlay_metrics.json",
             *(Path("scripts")/s for s in ("overlay_forecasts.py","overlay_replay.py","run_overlays.py",
                                            "dynamic_replay.py","veto_study.py"))]
    hashes = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    run_id = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    films = list(frame.drop_duplicates("event_id").itertuples())
    books, controls, control_books, results = {}, {}, {}, []
    matches = {r["strategy"]:r for r in dynamic["results"]}
    for s in POLICIES:
        if s=="S3-2":
            stats, book = matches[s], dynamic["trades"][s]
        else:
            stats, book = replay(frame,s)
        books[s] = book
        r = summarize(stats, book)
        r.update(strategy=s,vs_a2=round(r["net_pnl"]-matches["A2"]["net_pnl"],2),vs_flat=None)
        if s!="S3-2" and r["yes_count"]:
            raise ValueError("Unexpected YES")
        if s=="A2" or s in SIZING:
            fields = ["event_id","ticker","side","price","entry_ts","label_ts"]
            if s=="A2":
                fields += ["qty","stake","fee","pnl","equity"]
            def extract(rows):
                return sorted(tuple(t[k] for k in fields) for t in rows)
            if extract(book)!=extract(dynamic["trades"]["A2"]):
                raise ValueError("A2 selections changed")
        if s in SIZING:
            # Weight the one or two legs equally within each film.
            counts = Counter(t["event_id"] for t in book)
            m = sum(t["multiplier"]/counts[t["event_id"]] for t in book)/len(counts)
            flat, ledger = replay(frame,"A2",multiplier=m)
            controls["Flat"+s] = dict(flat,strategy="Flat"+s,multiplier=m)
            control_books["Flat"+s] = ledger
            r.update(vs_flat=round(r["net_pnl"]-flat["net_pnl"],2),mean_target_pct=3*m)
        results.append(r)
        print(s,r["films"],r["net_pnl"],r["max_dd_pct"],r["vs_flat"])
    price, control_books["S3-price"] = replay(frame.assign(p_s3=frame.p_s3_no_film),"S3-NO")
    controls["S3-price"] = dict(price,strategy="S3-price")
    pairs = [(s,"A2") for s in (*SIZING,"S3-NO")]+[(s,"Flat"+s) for s in SIZING]
    pairs.extend([("S3-NO","S3-2"),("S3-NO","S3-price")])
    comparisons = []
    for s,c in pairs:
        v, a = books[s], books[c] if c in books else control_books[c]
        comparisons.append(dict(strategy=s, control=c,**paired(films,v,a),**sign_tests(films,v,a)))
    holm(comparisons,"p_raw","p_adj")
    holm(comparisons,"sign_p_raw","sign_p_adj")
    out = dict(run_id=run_id, hashes=hashes, dynamic_run=dynamic["run_id"], phase6_run=dynamic["phase6_run"],
               capital=10000, opportunities=len(films), results=results, trades=books, controls=controls,
               control_trades=control_books, comparisons=comparisons, metrics=metrics,
               brier_gain=brier_gain(frame), window=[14,5],
               inference="Dollars per film including abstentions. 10,000 closing-week bootstrap replicates. "
                         "Nominal 95% intervals, weekly sign flips with Holm correction over nine comparisons. "
                         "Flat controls use full-sample average target stakes for attribution only. "
                         "Historical rule exploration and compounding limit inference.")
    temp = DATA/"overlays.tmp"
    temp.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(DATA/"overlays.json")
    print(run_id,out["brier_gain"])


if __name__=="__main__":
    run()
