"""Estimate YES midpoint minus payoff. Reuse the frozen A2 trading clock and ledger."""
from pathlib import Path
import hashlib
import json
from collections import Counter

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

if __package__:
    from . import dynamic_replay as engine
    from .veto_study import holm, sign_tests
else:
    import dynamic_replay as engine
    from veto_study import holm, sign_tests
from rt_quant.backtest.phase6 import paired

DATA = Path("data")
PANEL = DATA/"pit_store/dynamic_pure.parquet"
FEATURES = DATA/"early/features.json"
MODELS = ("Price","T30","T21")
MIN_FILMS = 20
ALPHA = 20.
EDGE = .03


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def design(row, entry):
    """The T14 prefix is inherited from the production parser, not the retrieval date."""
    if not row or row.get("status")!="ok":
        return [np.nan]*5
    cutoff = int(row["cutoff_ts"])
    if cutoff >= entry:
        raise ValueError("Future feature cutoff")
    for key in ("latest_rev_ts","t14_rev_ts"):
        if not pd.Timestamp(row[key]).timestamp() < cutoff:
            raise ValueError("Revision after cutoff")
    return [np.log1p(row["wiki_edits_30d"]), np.log1p(row["wiki_bytes_pre"]),
            np.log1p(row["t14_prod_section_bytes"]), row["t14_prod_trouble_score"],
            row["t14_source_prestige_score"]]


def candidates(panel, features):
    # Only price, strike, quote validity and the existing eligibility proxy select candidates.
    rows = []
    for r in panel.itertuples(index=False):
        c = engine._candidate(r,True)
        if c:
            rows.append(dict(event_id=r.event_id, movie_id=r.movie_id, ticker=r.ticker,
                entry_ts=r.entry_ts,label_ts=r.label_ts,close_ts=r.close_ts,
                horizon_days=r.horizon_days, strike=r.strike, price=c[-1]/100,
                mid_price=r.mid_price, outcome_yes=r.outcome_yes, distance=-c[0]))
    frame = pd.DataFrame(rows).sort_values(["entry_ts","event_id","distance","strike","ticker"])
    frame = frame.groupby(["entry_ts","event_id"],sort=False).head(2).reset_index(drop=True)
    for d in ("30","21"):
        frame[[f"T{d}_{i}" for i in range(5)]] = np.asarray(
            [design(features[r.movie_id].get(d),r.entry_ts) for r in frame.itertuples()])
    return frame


def predict(frame):
    """At each scan, give each prior film one vote across all its days and strikes."""
    frame = frame.reset_index(drop=True).copy()
    x = frame[["mid_price"]+[f"T{d}_{i}" for d in ("30","21") for i in range(5)]].to_numpy(float)
    y = (frame.mid_price-frame.outcome_yes).to_numpy(float)
    label = frame.label_ts.to_numpy()
    ids = frame.event_id.to_numpy()
    probs = np.full((len(frame),3),np.nan)
    n, last = np.zeros(len(frame),int), np.zeros(len(frame),int)
    fitted = {}
    for entry, idx in frame.groupby("entry_ts",sort=True).indices.items():
        past = label < entry
        if not past.any():
            continue
        cutoff = int(label[past].max())
        if cutoff not in fitted:
            counts = Counter(ids[past])
            weights = np.array([1/counts[e] for e in ids[past]])
            fits = []
            if len(counts)>=MIN_FILMS:
                for cols in ([0], [0,1,2,3,4,5], [0,6,7,8,9,10]):
                    train = x[past][:,cols]
                    valid = np.isfinite(train)
                    w = weights[:,None]*valid
                    mu = (w*np.nan_to_num(train)).sum(0)/w.sum(0).clip(min=1e-12)
                    centered = np.where(valid,train-mu,0.)
                    sd = np.sqrt(np.average(centered**2,axis=0,weights=weights))
                    sd[sd < 1e-8] = 1.
                    fit = Ridge(alpha=ALPHA).fit(centered/sd,y[past],sample_weight=weights)
                    fits.append((cols,mu,sd,fit))
            fitted[cutoff] = len(counts), fits
        count, fits = fitted[cutoff]
        n[idx],last[idx] = count,cutoff
        for j,(cols,mu,sd,fit) in enumerate(fits):
            test = np.nan_to_num((x[idx][:,cols]-mu)/sd)
            gap = fit.predict(test)
            probs[idx,j] = np.clip(x[idx,0]-gap,.005,.995)
    frame["n_train"],frame["last_label"] = n,last
    for i,name in enumerate(MODELS):
        frame[name] = probs[:,i]
    return frame


def forecast_metrics(frame, baseline):
    selected = {(t["ticker"],t["entry_ts"]) for t in baseline}
    fixed = frame[[key in selected for key in zip(frame.ticker,frame.entry_ts)]]
    assert len(fixed)==len(baseline)
    test = fixed[fixed.n_train>=MIN_FILMS].copy()
    weights = 1/test.groupby("event_id").ticker.transform("size").to_numpy()
    y = test.outcome_yes.to_numpy()
    scores = {}
    for name in ("market",*MODELS):
        p = test["mid_price" if name=="market" else name].to_numpy()
        scores[name] = dict(brier=float(np.average((p-y)**2,weights=weights)),
            log_loss=float(np.average(-y*np.log(p)-(1-y)*np.log1p(-p),weights=weights)),
            bias=float(np.average(p-y,weights=weights)))
    return dict(films=test.event_id.nunique(),contracts=len(test),models=scores,
                min_train=int(test.n_train.min()),max_train=int(test.n_train.max()),
                first_ts=int(test.entry_ts.min()))


def simulate(panel, predictions, name):
    # NO at 1 - YES bid. The gap must pay the actual half-spread and estimated fee.
    cost = predictions.price
    edge = 1-predictions[name]-cost-.07*cost*(1-cost)
    accepted = predictions[(predictions.n_train < MIN_FILMS) | (edge >= EDGE-1e-9)]
    keys = ["ticker","entry_ts"]
    subset = panel.merge(accepted[keys],on=keys,how="inner",validate="one_to_one")
    stats, book = engine.replay(subset,"A2")
    lookup = accepted.set_index(keys)
    for t in book:
        row = lookup.loc[t["ticker"],t["entry_ts"]]
        p = row[name]
        t.update(strategy=name, n_train=int(row.n_train), last_label=int(row.last_label),
                 predicted_yes=None if pd.isna(p) else float(p),
                 prob=float(1-p) if pd.notna(p) else t["prob"])
    stats.update(strategy=name, opportunities=panel.event_id.nunique(),
                 dual_films=stats["n_trades"]-stats["films"],
                 warmup=len({t["event_id"] for t in book if t["predicted_yes"] is None}))
    return stats,book


def run():
    old = read(DATA/"overlays.json")
    parent = read(DATA/"dynamic.json")
    assert digest(PANEL)==parent["hashes"][PANEL.as_posix()] and old["dynamic_run"]==parent["run_id"]
    panel = duckdb.read_parquet(str(PANEL)).df()
    features = read(FEATURES)
    scans = panel.drop_duplicates(["movie_id","entry_ts"])
    coverage = {}
    for d in ("21","30"):
        available = [r.movie_id for r in scans.itertuples()
                     if np.isfinite(design(features[r.movie_id].get(d),r.entry_ts)).all()]
        coverage[d] = dict(films=len(set(available)),scans=len(available))
    frame = predict(candidates(panel,features))
    path = DATA/"pit_store/early_predictions.parquet"
    with duckdb.connect() as db:
        # DuckDB treats the "Price" model and the "price" quote as the same identifier.
        db.from_df(frame.rename(columns={"price":"no_ask"})).write_parquet(str(path))
    books = {s:old["trades"][s] for s in ("A2","S3-NO")}
    results = [dict(r) for r in old["results"] if r["strategy"] in books]
    base = results[0]["net_pnl"]
    for name in MODELS:
        r,books[name] = simulate(panel,frame,name)
        results.append(dict(r,vs_a2=round(r["net_pnl"]-base,2),no_count=r["n_trades"],yes_count=0))
    universe = list(panel.sort_values(["entry_ts","event_id"]).drop_duplicates("event_id").itertuples())
    comparisons = []
    for s,c in [("Price","A2")]+[(s,c) for s in ("T30","T21") for c in ("A2","S3-NO","Price")]:
        comparisons.append(dict(strategy=s,control=c,**paired(universe,books[s],books[c]),
                                **sign_tests(universe,books[s],books[c])))
    holm(comparisons,"p_raw","p_adj")
    paths = [PANEL,FEATURES,path,DATA/"dynamic.json",DATA/"overlays.json",
             *(Path("scripts")/s for s in ("early_study.py","early_features.py","dynamic_replay.py","veto_study.py"))]
    hashes = {p.as_posix():digest(p) for p in paths}
    rid = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    out = dict(run_id=rid,overlay_run=old["run_id"],dynamic_run=parent["run_id"],phase6_run=parent["phase6_run"],
        capital=10000,opportunities=len(universe),scans=len(scans),hashes=hashes,coverage=coverage,
        metrics=forecast_metrics(frame,books["A2"]),trades=books,results=results,comparisons=comparisons,
        settings=dict(alpha=ALPHA,min_films=MIN_FILMS,net_edge=EDGE,window=[14,5]),
        method="One vote per training film. Target is YES midpoint minus payout. Each date tests up to two "
               "NO asks nearest 50 cents. Before 20 settled films follow A2. Forecast scores use common "
               "A2 entries after warmup. Weekly paired bootstrap and Holm correction across seven tests.")
    tmp = DATA/"early.tmp"
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(DATA/"early.json")
    print(rid,coverage,out["metrics"])
    for r in results:
        print(r["strategy"],r["films"],r["net_pnl"],r["max_dd_pct"])


if __name__ == "__main__":
    run()
