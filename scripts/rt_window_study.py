"""Same protected S3 account on four entry windows. No paper state or broker calls."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if not __package__:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    __package__="scripts"

from . import rt_early_stress as stress
from . import rt_ml_study as ml, rt_early_study as early, rt_window_models as models
from . import rt_window_quotes as quotes, rt_window_replay as replay

WINDOWS = ((14,5),(21,5),(30,5),(30,15))
OUT = Path("data/rt_window_study.json")
PANEL = Path("data/rt_window_daily.parquet")
KEY = ["ticker","entry_ts"]
ORDER = ["entry_ts","event_id","strike"]


def window(panel,start,end):
    """Anchor the review proxy to the first observed ladder within each strategy."""
    f=panel.loc[panel.horizon_days.between(end,start)].sort_values(ORDER).copy()
    m=f.mkt_mean.round(2)
    f["implied_shift_pts"]=(m-m.groupby(f.event_id).transform("first")).round(2)
    f["embargo_proxy_ok"]=f.implied_shift_pts.abs()<8
    return f


def probabilities(priors):
    """S3 learns only from settled T7 examples. Never project the T14 anchor backwards."""
    f=priors.sort_values(ORDER).reset_index(drop=True)
    if f.duplicated(["ticker","horizon_days"]).any() or not (
        (f.opened<=f.snapshot_ts)&(f.snapshot_ts<=f.entry_ts)&
        (f.entry_ts<f.label_ts)&(f.entry_ts<f.close_ts)).all():
        raise ValueError("Invalid daily scan")
    groups=["entry_ts","event_id"]
    ladder={}
    for key,g in f.groupby(groups):
        if g.horizon_days.nunique()!=1 or g.strike.duplicated().any():
            raise ValueError("Repeated ladder at "+str(key))
        ladder[key]=ml.dyn.p6.market_ladder_to_beta(list(zip(g.strike,g.mid_price))).mean_score
    f["mkt_mean"]=[ladder[key] for key in zip(f.entry_ts,f.event_id)]
    f["lp"]=f.mid_price.clip(.01,.99).map(ml.dyn.p6.logit)
    f["hype"]=0.
    f["diff"]=(f.film_mean-f.mkt_mean)/25
    f["cal_drift"]=0.
    anchor=f[f.horizon_days==14].set_index("ticker")
    ref=f.loc[f.horizon_days==7].copy()
    if (ref.ticker.map(anchor.entry_ts)>=ref.entry_ts).any():
        raise ValueError("Late calibration anchor")
    ref["cal_drift"]=(ref.mid_price-ref.ticker.map(anchor.mid_price)).fillna(0.)
    f.loc[ref.index,"cal_drift"]=ref.cal_drift
    x=f[["lp","diff","hype","live_drift"]].to_numpy()
    z=np.empty(len(f))
    times=np.zeros(len(f),dtype='int64')
    for entry,ix in f.groupby("entry_ts").indices.items():
        theta,latest=ml.dyn.legacy_fit(ref,entry)
        z[ix]=theta[0]+x[ix]@theta[1:]
        times[ix]=latest
    f["s3_train_ts"]=times
    f["max_train_ts"]=np.maximum(f.film_train_ts,times)
    f["p_s3"]=np.clip([ml.dyn.p6.sigmoid(v) for v in z],.005,.995)
    for c in ("max_train_ts","wiki_ts","production_ts"):
        if not (f[c]<f.entry_ts).all():
            raise ValueError("Late model input "+c)
    return f


def check_prefix(priors,full):
    for frac in (.25,.5,.75):
        cut=full.entry_ts.quantile(frac,interpolation="higher")
        past=priors.loc[priors.entry_ts<=cut].copy()
        ix=past.label_ts>=cut
        past.loc[ix,"outcome_yes"]=1-past.loc[ix,"outcome_yes"]
        shorter=probabilities(past)
        expected=full.loc[full.entry_ts<=cut]
        pd.testing.assert_frame_equal(shorter[KEY],expected[KEY])
        np.testing.assert_allclose(shorter.p_s3,expected.p_s3,rtol=0,atol=1e-10)


def archive_daily(daily,panel):
    features=models.feature_rows(daily[daily.status!="schedule_conflict"]).rename(columns={"entry_ts":"feature_scan_ts"})
    full=daily.merge(features,on=["event_id","movie_id","horizon_days"],how="left",validate="m:1")
    conflict=full.status=="schedule_conflict"
    full.loc[conflict,features.columns.difference(["event_id","movie_id","horizon_days"])]=np.nan
    if not (conflict | ((full.feature_scan_ts<=full.entry_ts)&(full.wiki_ts<full.entry_ts)&
            (full.production_ts<full.entry_ts))).all():
        raise ValueError("Late feature in merged archive")
    cols=["ticker","horizon_days","entry_ts","film_mean","mkt_mean","p_s3","film_train_ts",
          "s3_train_ts","film_train_n"]
    joined=full.merge(panel[cols],on=["ticker","horizon_days"],how="left",validate="1:1",
                      suffixes=("","_model"))
    scored=joined.p_s3.notna()
    if scored.sum()!=len(panel) or not (joined.loc[scored,"entry_ts_model"]<=joined.loc[scored,"entry_ts"]).all():
        raise ValueError("Mismatch between archive and forecast clocks")
    for k in ("wiki_ts","production_ts"):
        np.testing.assert_array_equal(joined.loc[scored].set_index(["ticker","horizon_days"])[k].sort_index(),
                                      panel.set_index(["ticker","horizon_days"])[k].sort_index())
    with duckdb.connect() as db:
        db.from_df(joined).write_parquet(str(PANEL))
    return len(joined)


def summary(frame,metrics,trades):
    legs=pd.DataFrame(trades)
    by_film=legs.drop_duplicates("event_id")
    q=frame.set_index(KEY,drop=False).loc[pd.MultiIndex.from_frame(legs[KEY])]
    pnl=legs.groupby("event_id").pnl.sum().round(2)
    if round(pnl.sum(),2)!=metrics["net_pnl"]:
        raise ValueError("Bad attribution")
    end=legs.exit_ts.fillna(legs.label_ts)
    return dict(**{k:metrics[k] for k in ("net_pnl","max_dd_pct","sharpe","contracts","n_trades",
                "films","exited","peak_exposure_pct","entry_fees","exit_fees")},
                early_films=int((by_film.horizon_days>=15).sum()),
                early_profit=round(legs.loc[legs.horizon_days>=15,"pnl"].sum(),2),
                day_counts=by_film.horizon_days.value_counts().sort_index().to_dict(),
                median_day=float(by_film.horizon_days.median()),eligible=frame.event_id.nunique(),
                avg_hold=float(((end-legs.entry_ts)/86400).mean()),
                spread=float(q.spread.median()*100),age=float((q.entry_ts-q.snapshot_ts).median()/3600),
                vol=float(q.volume.median()),over_volume=int((legs.qty.to_numpy()>q.volume.to_numpy()).sum()),
                zero_volume=int((q.volume==0).sum()),median_size=float(legs.qty.median())),pnl


def report(panel,span):
    windows={}
    pnl={}
    entries={}
    conflicts=replay.audit.conflicting_schedules()
    for start,end in WINDOWS:
        name=f"{start}-{end}"
        frame=window(panel,start,end)
        metrics,trades,nav=replay.run(frame,calendar=span)
        row,pnl[name]=summary(frame,metrics,trades)
        entries[name]={t["event_id"]:t["entry_ts"] for t in trades}
        prices=stress._cases(*replay._prepare(frame,span,24,False))
        row["worse"]=prices["slip2"]["net_pnl"]
        row.update(nav=nav,dates=metrics["dates"])
        row["prefix"]=replay.verify_prefix(frame,calendar=span)
        for key,subset,opts in [
            ("cap",frame,{"depth":100}),("active",frame[frame.volume>=100],{"depth":100}),("clean",frame[~frame.event_id.isin(conflicts)],{}),
            ("fresh6",frame,{"max_age_hours":6}),("fresh12",frame,{"max_age_hours":12})]:
            result=replay.run(subset,calendar=span,**opts)[0]
            row[key]=result["net_pnl"]
        windows[name]=row
        print(name,row["net_pnl"],row["films"],row["cap"],flush=True)
    dates=windows["14-5"]["dates"]
    weeks=pd.to_datetime(panel.groupby("event_id").close_ts.min(),unit="s").dt.to_period("W")
    for name,row in windows.items():
        if row.pop("dates")!=dates:
            raise ValueError("Unequal replay dates")
        if name!="14-5":
            delta=(pnl[name].reindex(weeks.index,fill_value=0)-pnl["14-5"].reindex(weeks.index,fill_value=0))
            row["paired"]=early.compare_weeks(delta,weeks)
            shared=entries[name].keys() & entries["14-5"].keys()
            row["moved_up"]=sum(entries[name][k]<entries["14-5"][k] for k in shared)
            row["additional"]=len(pnl[name].index.difference(pnl["14-5"].index))
            row["lost"]=len(pnl["14-5"].index.difference(pnl[name].index))
            row["drop3"]=round(delta.sort_values().iloc[:-3].sum(),2)
    for k,v in early.holm({k:r["paired"]["p"] for k,r in windows.items() if "paired" in r}).items():
        windows[k]["paired"]["holm"]=v
    return dates,windows


def run():
    source=ml.verify_inputs()
    old=ml.grid.load_rows()
    original=replay.run(window(old,14,5),original_only=True)[0]
    if original["net_pnl"]!=json.loads(ml.OUTPUT.read_bytes())["results"][ml.BASE]["scenarios"]["base"]["net_pnl"]:
        raise ValueError("Failed published reference")
    if not quotes.EXTRA.exists():
        raise ValueError("Restore the Kalshi supplement before running")
    raw,coverage,daily=quotes.load(return_daily=True)
    if coverage["missing_contracts"]:
        raise ValueError("Incomplete archived price history")
    print("Archive",coverage["contracts"],coverage["missing_contracts"],len(raw),flush=True)
    priors=models.film_priors(raw,consolidated=True)
    print("Consolidated priors",len(priors),flush=True)
    panel=probabilities(priors)
    check_prefix(priors,panel)
    rows=archive_daily(daily,panel)
    span=replay.calendar(panel)
    dates,windows=report(panel,span)
    # Recover the original feature policy on the repaired quotes to separate effects.
    unchanged=probabilities(models.film_priors(raw,original_only=True))
    # Isolate repaired marks and stop fills from changes in the available offers.
    old_path,_,_=replay.run(window(old,14,5))
    fixed=window(unchanged,14,5)
    cal=old[old.horizon_days==7]
    for t,g in fixed.groupby("entry_ts"):
        theta,last=ml.dyn.legacy_fit(cal,t)
        if last>=t:
            raise ValueError("Late reference calibration")
        z=theta[0]+g[["lp","diff","hype","live_drift"]].to_numpy()@theta[1:]
        fixed.loc[g.index,"p_s3"]=np.clip([ml.dyn.p6.sigmoid(v) for v in z],.005,.995)
    original_fit=replay.run(fixed)[0]
    _,new_book,_=replay.run(window(unchanged,14,5))
    old_keys=set(map(tuple,old[KEY].to_numpy()))
    recovered=[t for t in new_book if (t["ticker"],t["entry_ts"]) not in old_keys]
    bridge=dict(marks=old_path["net_pnl"],old_cal=original_fit["net_pnl"],
                old_quotes=len(old),new_quotes=len(fixed),new_count=len(recovered),
                new_profit=round(sum(t["pnl"] for t in recovered),2))
    for start,end in WINDOWS:
        f=window(unchanged,start,end)
        result=replay.run(f,calendar=span)[0]
        windows[f"{start}-{end}"]["original_features"]=result["net_pnl"]
    for day,group in panel.groupby("horizon_days"):
        film=group.drop_duplicates("event_id")
        c=coverage["days"][str(day)]
        c.update(wiki=int((film.wiki_ts>0).sum()),production=int((film.production_ts>0).sum()),
                 trained=int((film.film_train_n>0).sum()),median_train=float(film.film_train_n.median()))
        if c["quoted_films"]!=len(film):
            raise ValueError("Coverage mismatch")
    paths=[quotes.EXTRA,*[Path("data")/d/p for d in ("early","rt_early_extra") for p in ("features.json","identities.json")],
           *sorted(Path("scripts").glob("rt_window_*.py"))]
    hashes={p.as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in paths if p.stem!="rt_window_panels"}
    output=dict(bridge=bridge,source_id=source,coverage=coverage,windows=windows,dates=dates,rows=rows,
                original=original["net_pnl"],hashes=hashes,events=panel.event_id.nunique(),scans=len(panel))
    output=json.loads(json.dumps(output,allow_nan=False))
    output["run_id"]=hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    print(OUT,output["run_id"])


if __name__=="__main__":
    run()
