"""Offline model-only comparison. From repo root: python -m scripts.rt_ml_study."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from . import dynamic_inputs as dyn, fundamental_pit as film, sizing_grid as grid
from . import rt_ml_candidates as candidates

MODELS = (*candidates.NAMES,"full_ridge","cat_only")
BASE = "S3-NO"
CONTROL = "no_film"
OUTPUT = Path("data/rt_ml_study.json")
CUTOFF = 1767225600  # first scan in 2026 or later
KEY = ["event_id", "horizon_days"]


def histories(raw):
    wiki = duckdb.read_parquet(str(dyn.STORE/"wiki_revisions_pit.parquet")).df().set_index("movie_id").to_dict("index")
    prod = duckdb.read_parquet(str(dyn.DATA/"phase2b/wiki_t14_production.parquet")).df().set_index("movie_id").to_dict("index")
    for table, path in [(wiki, dyn.REVISIONS), (prod, dyn.PRODUCTION)]:
        for key, value in json.loads(path.read_bytes()).items():
            table.setdefault(key, value)
    for h, day in raw.groupby("horizon_days"):
        day = day.sort_values(["entry_ts", "event_id", "strike"])
        rows = []
        for r in day.drop_duplicates("event_id").itertuples():
            fields = film.features(r.title, r.entry_ts, wiki.get(r.movie_id), prod.get(r.movie_id))
            rows.append(dict(**fields, event_id=r.event_id, entry_ts=r.entry_ts, label_ts=r.label_ts,
                             final_rt_score=r.actual_score, source="kalshi",
                             release_date=str(pd.Timestamp(r.entry_ts, unit="s").date())))
        yield h, day, pd.DataFrame(rows).set_index("event_id")


def forecast_day(h, day, history):
    models = extra = None
    n = last = 0
    out = []
    if not ((history.entry_ts < history.label_ts) & (history.wiki_ts < history.entry_ts)
            & (history.production_ts < history.entry_ts)).all():
        raise ValueError("Invalid observation clock")
    for event, quotes in day[day.is_festival_premiere == 0].groupby("event_id", sort=False):
        row = history.loc[event]
        train = film.eligible(history, row.entry_ts)
        if len(train) >= 10 and len(train) >= n+6:
            models = film.fit(train, film.FEATURES)
            extra = candidates.fit(train, int(row.entry_ts))
            n, last = len(train), int(train.label_ts.max())
        if last >= row.entry_ts:
            raise ValueError("Premature outcome")
        features = row.drop(["final_rt_score", "label_ts"])
        incumbent = film.forecast(models, features, quotes[["strike","ticker"]])["score"]
        values = candidates.predict(extra, features, incumbent)
        for i, name in enumerate(("cat_only","full_ridge")):
            values[name] = float(models[i].predict_dist(features).mean_score) if models else incumbent
        out.append(dict(event_id=event, horizon_days=h, latest=last, n=n, **{BASE:incumbent}, **values))
    return pd.DataFrame(out)


def align(panel, predictions):
    forecasts = predictions.set_index(KEY).loc[pd.MultiIndex.from_frame(panel[KEY])].reset_index(drop=True)
    np.testing.assert_allclose(forecasts[BASE], panel.film_mean, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(forecasts.n, panel.film_train_n)
    np.testing.assert_array_equal(forecasts.latest, panel.film_train_ts)
    return forecasts


def calibrate(panel, scores):
    """Original S3 calibrator. Only the film-minus-market column varies."""
    if not panel.index.equals(pd.RangeIndex(len(panel))) or not panel.entry_ts.is_monotonic_increasing:
        raise ValueError("Unsorted calibration panel")
    if not ((panel.snapshot_ts <= panel.entry_ts) & (panel.entry_ts < panel.label_ts)).all():
        raise ValueError("Invalid quote or settlement time")
    ref = panel.loc[panel.horizon_days == 7].copy()
    diff = (np.asarray(scores)-panel.mkt_mean.to_numpy())/25
    ref["diff"] = diff[ref.index]
    X = panel[["lp","diff","hype","live_drift"]].to_numpy(copy=True)
    X[:,1] = diff
    values = np.empty(len(panel))
    for entry, ix in panel.groupby("entry_ts").indices.items():
        theta, last = dyn.legacy_fit(ref, entry)
        if last >= entry:
            raise ValueError("Calibration includes unsettled labels")
        values[ix] = theta[0] + X[ix] @ theta[1:]
    return np.clip([dyn.p6.sigmoid(v) for v in values], .005, .995)


def build(panel, raw):
    preds = []
    for h, day, history in histories(raw):
        preds.append(forecast_day(h, day, history))
        print("T-",h,"complete",flush=True)
    scores = align(panel,pd.concat(preds))
    scores[CONTROL] = panel.mkt_mean
    probs = {name:calibrate(panel, scores[name]) for name in [BASE, CONTROL, *MODELS]}
    np.testing.assert_allclose(probs[BASE],panel.p_s3,atol=1e-10,rtol=0)
    return scores, probs


def film_losses(panel, p, score):
    # A movie gets one vote. Average its strikes within a scan, then its scans.
    p = np.clip(np.asarray(p), 1e-9, 1-1e-9)
    y = panel.outcome_yes.to_numpy()
    losses = panel[KEY].copy()
    losses["brier"] = (y-p)**2
    losses["log_loss"] = -y*np.log(p)-(1-y)*np.log1p(-p)
    losses["bias"] = p-y
    losses["mae"] = abs(panel.actual_score-score)
    return losses.groupby(KEY).mean()


def paired(values, weeks):
    """Resample entire closing weeks, preserving event counts and pairing."""
    table = pd.DataFrame({"delta":values, "week":weeks})
    if table.isna().any().any():
        raise ValueError("Unmatched film")
    g = table.groupby("week").delta.agg(["sum","size"])
    rng = np.random.default_rng(20270102)
    ix = rng.integers(len(g),size=(10000,len(g)))
    boots = g["sum"].to_numpy()[ix].sum(1)/g["size"].to_numpy()[ix].sum(1)
    leave = (values.sum()-g["sum"])/(len(values)-g["size"])
    return dict(delta=float(values.mean()), weeks=len(g), ci=np.quantile(boots,[.025,.975]).tolist(),
                omit_week=[float(leave.min()),float(leave.max())])


def summarize(panel, scores, probs, trades):
    scans = panel.drop_duplicates(KEY).set_index(KEY)
    dates = panel.groupby("event_id").agg(entry=("entry_ts","min"), close=("close_ts","min"))
    dates["week"] = pd.to_datetime(dates.close,unit="s").dt.to_period("W")
    dates["year"] = pd.to_datetime(dates.entry,unit="s").dt.year
    held = dates.entry >= CUTOFF
    roster = {BASE:probs[BASE],**probs,"midpoint":panel.mid_price}
    results = {}
    for name,p in roster.items():
        losses = film_losses(panel,p,scores[name] if name in scores else panel.mkt_mean)
        movies = losses.groupby(level=0).mean()
        if name == BASE:
            reference = movies
        if not movies.index.equals(dates.index):
            raise ValueError("Mismatched film samples")
        diff = movies.brier-reference.brier
        first = losses.loc[scans.groupby(level=0).entry_ts.idxmin()].mean()
        by_day = losses.groupby(level=1).mean()
        year = movies.groupby(dates.year).mean()
        row = dict(all=movies.mean().to_dict(), first=first.to_dict(),
                   late=movies[held].mean().to_dict(), by_year=year.to_dict("index"),
                   days=by_day.to_dict("index"), paired=paired(diff,dates.week),
                   late_paired=paired(diff[held],dates.week[held]))
        if name in trades:
            cases = trades[name]
            pnl = pd.Series(cases["base"]["film_pnl"])-pd.Series(trades[BASE]["base"]["film_pnl"])
            row["cash_delta"] = paired(pnl,dates.week)
            row["late_cash_delta"] = paired(pnl[held],dates.week[held])
            row["scenarios"] = {k:{key:v for key,v in vals.items() if key!="film_pnl"} for k,vals in cases.items()}
        results[name]=row
    matched = {}
    for small,full in [("compact_ridge","full_ridge"), ("compact_trees","extra_trees")]:
        gain = film_losses(panel,probs[small],scores[small]).brier - film_losses(panel,probs[full],scores[full]).brier
        matched[small] = paired(gain.groupby(level=0).mean(), dates.week)
    return dict(feature_comparison=matched,films=len(dates), late_films=int(held.sum()), scans=len(scans), quotes=len(panel),
                years=dates.groupby("year").size().to_dict(), results=results,
                production=scans.groupby(level=1).production_ts.agg(lambda x:int((x>0).sum())).to_dict(),
                counts=scans.groupby(level=1).size().to_dict(),
                cold=int((scans.film_train_n==0).sum()))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_inputs():
    manifest = json.loads(Path("data/dynamic_inputs.json").read_bytes())
    for path, expected in manifest["hashes"].items():
        if digest(path)!=expected:
            raise ValueError("Input changed: "+path)
    if digest(grid.PANEL)!=manifest["parquet_sha256"]:
        raise ValueError("Unexpected forecast panel")
    return manifest["run_id"]


def report(panel, scores, probs):
    from . import rt_ml_replay
    source_id = verify_inputs()
    np.testing.assert_allclose(probs[BASE],panel.p_s3,atol=1e-10,rtol=0)
    trades = rt_ml_replay.compare(panel,{k:v for k,v in probs.items() if k!=BASE})
    result = summarize(panel,scores,probs,trades)
    result.update(source_id=source_id, primary="expanded", cutoff=CUTOFF,
                  compact=list(candidates.COMPACT), full=list(candidates.FULL),
                  code={Path(m).name:hashlib.sha256(Path(m).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                        for m in [__file__,candidates.__file__,rt_ml_replay.__file__]})
    result = json.loads(json.dumps(result,allow_nan=False))
    result["run_id"]=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Saved",result["run_id"],flush=True)


if __name__ == "__main__":
    verify_inputs()
    panel = grid.load_rows().reset_index(drop=True)
    report(panel,*build(panel,dyn.load()))

