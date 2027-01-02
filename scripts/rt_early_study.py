"""Offline T−14 intervention. Hold every later scan and the T−7 calibration rule fixed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from . import rt_ml_study as ml, rt_ml_replay as replay
from . import rt_early_inputs as inputs, rt_early_models as models

BASE = ml.BASE
RIDGE = "compact_ridge"
OUT = Path("data/rt_early_study.json")
S3_FAMILY = {BASE,"matched_s3","t30_s3","early_s3"}
BASELINE = {BASE:BASE,RIDGE:RIDGE}
MATCHED = {"early_s3":"matched_s3", "t30_s3":"matched_s3", "early_ridge":"matched_ridge",
           "t30_ridge":"matched_ridge","trend_ridge":"early_ridge",
           "pca_ridge":"trend_ridge","robust_ridge":"trend_ridge","shrink_ridge":"early_ridge","pooled_mean":"matched_ridge"}


def paired_ids(history, archive):
    return [eid for eid in history.index if all(
        archive.get("kalshi:"+eid,{}).get(h,{}).get("status")=="ok" for h in ("21","30"))]


def roll(day, history, fit, predict):
    """Only one observation per film per horizon. Target and settlement never enter prediction."""
    if history.index.has_duplicates or not (history.entry_ts < history.label_ts).all():
        raise ValueError("Invalid training clock or duplicate film")
    scans = day.loc[day.is_festival_premiere==0].drop_duplicates("event_id")
    state, n, last = None, 0, 0
    rows = {}
    for scan in scans.sort_values(["entry_ts","event_id"]).itertuples():
        row = history.loc[scan.event_id]
        if scan.entry_ts != row.entry_ts or last >= row.entry_ts:
            raise ValueError("Mismatched model cutoff")
        train = ml.film.eligible(history,scan.entry_ts)
        if len(train)>=10 and len(train)>=n+6:
            state = fit(train,int(scan.entry_ts))
            n,last = len(train),int(train.label_ts.max())
        rows[scan.event_id]=predict(state,row.drop(["final_rt_score","label_ts"]))
    return pd.DataFrame.from_dict(rows,orient="index").rename_axis("event_id")


def shrink(history, forecasts):
    """Learn how much to trust old first-day Ridge signals, never from today's result.

    Forecasts used for the slope are themselves walk-forward predictions.
    The prior is the running mean of settled films. Cap the slope to avoid
    extrapolation and use the prior alone until 20 past predictions settle.
    """
    frames = history.loc[forecasts.index]
    results = {}
    for eid,row in frames.iterrows():
        past = ml.film.eligible(history,row.entry_ts)
        prior = float(past.final_rt_score.mean()) if len(past)>=10 else 60.
        known = ml.film.eligible(frames,row.entry_ts)
        slope = 0.
        if len(known)>=20:
            x = forecasts.loc[known.index].to_numpy()-prior
            y = known.final_rt_score.to_numpy()-prior
            slope = np.clip((x@y)/max(1e-9,x@x),0.,1.)
        results[eid] = {"pooled_mean":prior,"shrink_ridge":prior+slope*(forecasts[eid]-prior)}
    return pd.DataFrame.from_dict(results,orient="index").rename_axis("event_id")


def day14(day, history, archive):
    """Keep original full-training baselines and explicitly matched controls."""
    matched = history.loc[paired_ids(history,archive)]
    targets = set(day.loc[day.is_festival_premiere==0,"event_id"])
    if targets-set(matched.index):
        raise ValueError("Unverified evaluation records; do not silently change the sample")
    def plain(frame):
        return roll(day,frame,models.plain_fit,models.plain_predict)
    original = plain(history)
    controls = original if len(matched)==len(history) else plain(matched)
    older = plain(inputs.enrich(matched,archive,horizon=30,only_missing=True))
    newer = roll(day, models.pair(matched,archive),models.fit,models.predict)
    result = pd.concat([original.rename(columns={"early_s3":BASE,"early_ridge":RIDGE}),
                        controls.rename(columns=lambda k:k.replace("early_","matched_")),
                        older.rename(columns=lambda k:k.replace("early_","t30_")),newer,
                        shrink(matched,newer.early_ridge)],axis=1)
    if set(result.index)!=targets or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Incomplete early forecasts")
    return result


def build(panel,raw,archive):
    if not panel.index.equals(pd.RangeIndex(len(panel))) or panel.duplicated(["ticker","entry_ts"]).any():
        raise ValueError("Invalid scan index")
    scores = pd.DataFrame({BASE:panel.film_mean,RIDGE:np.nan})
    info = {}
    for h,day,history in ml.histories(raw):
        mask = panel.horizon_days==h
        if h==14:
            first = day14(day,history,archive)
            info["pool"] = len(history)
            info["matched_pool"] = len(paired_ids(history,archive))
            info["missing"] = sorted(set(history.index)-set(paired_ids(history,archive)))
            info["t14_films"] = len(first)
            info["production_before"] = int(history.loc[first.index,"production"].sum())
            info["wiki_before"] = int(history.loc[first.index,"wiki"].sum())
            rich = models.pair(history.loc[first.index],archive)
            info["production_after"] = int(rich.production.sum())
            info["wiki_after"] = int(rich.wiki.sum())
            np.testing.assert_allclose(panel.loc[mask,"event_id"].map(first[BASE]),
                                       panel.loc[mask,"film_mean"],rtol=0,atol=1e-9)
            values = first[RIDGE]
        else:
            values = roll(day,history,models.compact_fit,
                          lambda model,row:{RIDGE:models.compact_predict(model,row)})[RIDGE]
        scores.loc[mask,RIDGE] = panel.loc[mask,"event_id"].map(values)
    mask = panel.horizon_days==14
    for name in first.columns:
        if name in BASELINE:
            continue
        scores[name] = scores[BASE if name in S3_FAMILY else RIDGE]
        scores.loc[mask,name] = panel.loc[mask,"event_id"].map(first[name])
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing film forecast")
    probs = {k:ml.calibrate(panel,scores[k]) for k in scores}
    np.testing.assert_allclose(probs[BASE],panel.p_s3,atol=1e-10,rtol=0)
    for name,p in probs.items():
        anchor = BASE if name in S3_FAMILY else RIDGE
        np.testing.assert_array_equal(p[~mask],probs[anchor][~mask])
    return scores,probs,info


CALIBRATION = (BASE,RIDGE,"early_s3","early_ridge","t30_s3","t30_ridge","pca_ridge")


def aligned_probabilities(panel, scores, original, *, train_day=14, drift="rolling", film=True):
    """Exploratory T14-only fit using historical T14 forecasts and same-clock drift."""
    if not panel.index.equals(pd.RangeIndex(len(panel))) or not panel.entry_ts.is_monotonic_increasing:
        raise ValueError("Invalid probability alignment")
    if not ((panel.snapshot_ts<=panel.entry_ts)&(panel.entry_ts<panel.label_ts)).all():
        raise ValueError("Invalid quote or label")
    frame = panel.copy()
    frame["diff"] = (np.asarray(scores)-frame.mkt_mean)/25 if film else 0.
    if drift=="rolling":
        frame["cal_drift"] = frame.live_drift
    elif drift=="none":
        frame["cal_drift"] = frame["live_drift"] = 0.
    else:
        raise ValueError("Unexpected drift specification")
    ref = frame.loc[frame.horizon_days==train_day]
    values = np.array(original,copy=True,dtype=float)
    for entry,g in frame.loc[frame.horizon_days==14].groupby("entry_ts"):
        theta,last=ml.dyn.legacy_fit(ref,entry)
        if last>=entry:
            raise ValueError("Unsettled calibration label")
        z=theta[0]+g[["lp","diff","hype","live_drift"]].to_numpy()@theta[1:]
        values[g.index]=np.clip([ml.dyn.p6.sigmoid(v) for v in z],.005,.995)
    return values


def calibration_check(panel,scores,probs):
    """Change unknown outcomes and later prices, including ties at three cutoffs."""
    out={}
    times=panel.loc[panel.horizon_days==14,"entry_ts"].drop_duplicates()
    specs={"aligned_"+name:(name,{}) for name in CALIBRATION}
    specs.update(t7_rolling=(BASE,dict(train_day=7)), t14_static=(BASE,dict(drift="none")),
                 t14_no_film=(BASE,dict(film=False)), t14_price=(BASE,dict(film=False,drift="none")))
    for alias,(name,kwargs) in specs.items():
        result=aligned_probabilities(panel,scores[name],probs[name],**kwargs)
        for q in (.25,.50,.75):
            cut=times.quantile(q,interpolation="higher")
            changed=panel.copy()
            unknown=panel.label_ts>=cut
            changed.loc[unknown,"outcome_yes"]=1-panel.loc[unknown,"outcome_yes"]
            future=panel.entry_ts>cut
            changed.loc[future,["lp","live_drift","mkt_mean"]]=-5.
            altered=aligned_probabilities(changed,scores[name].mask(future,99.),probs[name],**kwargs)
            np.testing.assert_allclose(altered[~future],result[~future],atol=1e-10,rtol=0)
        out[alias]=result
    return out


def day_stats(panel,p,mu):
    mask = panel.horizon_days==14
    sub = panel.loc[mask]
    by_film=ml.film_losses(sub,np.asarray(p)[mask],np.asarray(mu)[mask]).droplevel(1)
    first=panel.assign(mu=np.asarray(mu)).drop_duplicates(ml.KEY)
    t14=first[first.horizon_days==14].set_index("event_id")
    by_film["score_error"]=t14.mu-t14.actual_score
    by_film["square_error"]=by_film.score_error**2
    following=first[first.horizon_days==13].set_index("event_id").mu
    by_film["next_move"]=abs(t14.mu-following)
    # Follow identical strikes. Distinguish a price move from a changing model edge.
    quotes=panel.assign(prediction=np.asarray(p))
    left=quotes.loc[mask,["event_id","ticker","prediction","mid_price"]]
    right=quotes.loc[panel.horizon_days==13,left.columns]
    pair=left.merge(right,on=["event_id","ticker"],validate="one_to_one")
    dp=pair.prediction_y-pair.prediction_x
    dm=pair.mid_price_y-pair.mid_price_x
    move=pair.assign(prob_move=abs(dp),edge_move=abs(dp-dm))
    by_film[["prob_move","edge_move"]]=move.groupby("event_id")[["prob_move","edge_move"]].mean()
    return by_film


def compare_weeks(series, weeks):
    """Paired estimate and a sign randomization test on weekly clusters."""
    x=series.dropna()
    w=weeks.loc[x.index]
    result=ml.paired(x,w)
    totals=x.groupby(w).sum().to_numpy()
    rng=np.random.default_rng(20270103)
    null=rng.choice([-1.,1.],size=(19999,len(totals)))@totals
    result["p"]=float((1+(np.abs(null)>=abs(totals.sum())-1e-12).sum())/20000)
    return result


def holm(p):
    """Family-wise adjustment for comparisons after viewing results."""
    best=0.
    out={}
    for i,k in enumerate(sorted(p,key=p.get)):
        best=max(best,min(1.,(len(p)-i)*p[k]))
        out[k]=best
    return out


def summarize(panel,scores,probabilities,info):
    if info["pool"]!=info["matched_pool"] or info["missing"]:
        raise ValueError("Rebuild incomplete early inputs before publication")
    for name,matched in [(BASE,"matched_s3"),(RIDGE,"matched_ridge")]:
        np.testing.assert_allclose(probabilities[name],probabilities[matched],atol=1e-10,rtol=0)
    p={k:v for k,v in probabilities.items() if not k.startswith("matched_")}
    aligned=calibration_check(panel,scores,p)
    p.update(aligned)
    economics=replay.compare(panel,{k:v for k,v in p.items() if k!=BASE})
    old=json.loads(ml.OUTPUT.read_bytes())
    for name in [BASE,RIDGE]:
        for case,stats in economics[name].items():
            if stats["net_pnl"]!=old["results"][name]["scenarios"][case]["net_pnl"]:
                raise ValueError("Reference portfolio changed")
    meta=panel.groupby("event_id").agg(entry=("entry_ts","min"),close=("close_ts","min"))
    week=pd.to_datetime(meta.close,unit="s").dt.to_period("W")
    late=meta.entry>=ml.CUTOFF
    warm=panel.loc[panel.horizon_days==14].drop_duplicates("event_id").set_index("event_id").film_train_n>0
    stats={}
    comparisons={}
    for name,prob in {**p,"midpoint":panel.mid_price}.items():
        parent=name.removeprefix("aligned_")
        mu=panel.mkt_mean if name=="midpoint" else scores[parent if parent in scores else BASE]
        daily=day_stats(panel,prob,mu)
        stats[name]=daily
        a=daily.mean().to_dict()
        a["rmse"]=float(np.sqrt(a.pop("square_error")))
        a["paired_prob"]=int(daily.prob_move.count())
        a["paired_next"]=int(daily.next_move.count())
        a["all_brier"]=float(ml.film_losses(panel,prob,mu).groupby(level=0).brier.mean().mean())
        a["warm_brier"]=float(daily.loc[warm,"brier"].mean())
        a["late_brier"]=float(daily.loc[late,"brier"].mean())
        if name in economics:
            a["scenarios"]={c:{k:v for k,v in row.items() if k!="film_pnl"}
                            for c,row in economics[name].items()}
        comparisons[name]=a
    for name,a in comparisons.items():
        ref=MATCHED.get(name,BASE).replace("matched_s3",BASE).replace("matched_ridge",RIDGE)
        if name in aligned:
            ref=name.removeprefix("aligned_") if name.startswith("aligned_") else BASE
        a["reference"]=ref
        for metric in ("mae","brier","log_loss","next_move","prob_move","edge_move"):
            a[metric+"_test"]=compare_weeks(stats[name][metric]-stats[ref][metric],week)
        if name in economics:
            pnl=pd.Series(economics[name]["base"]["film_pnl"])-pd.Series(economics[ref]["base"]["film_pnl"])
            a["profit_test"]=compare_weeks(pnl,week)
            a["late_profit_delta"]=float(pnl.loc[late].sum())
            a["top3_removed_delta"]=float(pnl.sort_values().iloc[:-3].sum())
            a["changed_films"]=int((abs(pnl)>.0001).sum())
    family=[k for k in p if k!=BASE]
    for field in ["mae_test","brier_test","profit_test","next_move_test","prob_move_test","edge_move_test"]:
        adjusted=holm({k:comparisons[k][field]["p"] for k in family})
        for k,v in adjusted.items():
            comparisons[k][field]["holm"]=v
    info["paired_quotes"]=int(panel.loc[panel.horizon_days==14,"ticker"].isin(
        panel.loc[panel.horizon_days==13,"ticker"]).sum())
    info.update(films=len(meta),quotes=len(panel),t14_quotes=int((panel.horizon_days==14).sum()),
                t14_warm=int(warm.sum()),t14_late=int(late.loc[warm.index].sum()),
                first_week=str(week.min()),last_week=str(week.max()))
    return comparisons,p



def run():
    from . import rt_early_lock, rt_early_stress
    source_id=ml.verify_inputs()
    panel=ml.grid.load_rows().reset_index(drop=True)
    raw=ml.dyn.load()
    archive=inputs.load(raw)
    scores,probs,info=build(panel,raw,archive)
    results,p=summarize(panel,scores,probs,info)
    locked=rt_early_lock.run(raw,archive,panel,scores)
    stress=rt_early_stress.run(panel,p)
    for key,cases in stress.items():
        if cases["base"]["net_pnl"]!=results[key]["scenarios"]["base"]["net_pnl"]:
            raise ValueError("Stress replay did not reconcile for "+key)
    paths=[Path("data")/folder/name for folder in ("early","rt_early_extra")
           for name in ("features.json","identities.json")]
    paths.extend(Path("scripts").glob("rt_early_*.py"))
    hashes={path.as_posix():hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for path in sorted(paths) if path.stem not in ("rt_early_panels","rt_early_audit")}
    report=dict(results=results,coverage=info,source_id=source_id,hashes=hashes,
                baseline_id=json.loads(ml.OUTPUT.read_bytes())["run_id"],locked=locked,
                stress={k:{s:r["net_pnl"] for s,r in cases.items()} for k,cases in stress.items()})
    report=json.loads(json.dumps(report,allow_nan=False))
    report["run_id"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(OUT,report["run_id"])


if __name__=="__main__":
    run()
