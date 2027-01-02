"""Offline comparison of five policies on one repaired, frozen T14..T5 panel."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import rt_ev_forecasts, rt_ev_replay, rt_ev_audit
from .rt_final_panel import PANEL
from .rt_early_study import compare_weeks, holm

NAMES=("A2-Protected","S3-NO","S3-EV","S3-Adaptive","S3-Conservative")
OUT=Path("data/rt_ev_study.json")
SIDES=("YES","NO")
METRICS=("net_pnl","ending_equity","return_pct","max_dd_pct","sharpe","sortino","calmar",
         "films","n_trades","contracts","avg_days","exited","peak_exposure_pct","worse")


def period(legs):
    """Decompose each leg from midpoint to the actual sale or payout."""
    result={"films":len({r["event_id"] for r in legs}),"orders":len(legs)}
    for side in SIDES:
        rows=[r for r in legs if r["side"]==side]
        result[side]=dict(orders=len(rows),pnl=round(sum(r["pnl"] for r in rows),2),
                          wins=sum(r["pnl"]>0 for r in rows))
    midpoint=sum(r["qty"]*(r["win"]-r["side_mid"]) for r in legs)
    spread=sum(r["qty"]*(r["price"]-r["side_mid"]) for r in legs)
    stops=sum(r["exit_qty"]*(r["exit_price"]-r["win"]) for r in legs if r["exit_qty"])
    fees=sum(r["fee"]+r["exit_fee"] for r in legs)
    net=round(sum(r["pnl"] for r in legs),2)
    if abs(midpoint-spread+stops-fees-net)>1e-5:
        raise ValueError("Failed to reconcile costs")
    result.update(staked=round(sum(t["stake"] for t in legs),2),pnl=net,midpoint=round(midpoint,2),spread=round(spread,2),
                  stop_effect=round(stops,2),fees=round(fees,2),
                  above_volume=sum(r["qty"]>r["prior_volume"] for r in legs))
    return result


def by_year(metrics,trades,panel):
    lookup=panel.set_index(["ticker","entry_ts"])
    if lookup.index.has_duplicates:
        raise ValueError("Ambiguous quote")
    for r in trades:
        q=lookup.loc[(r["ticker"],r["entry_ts"])]
        r["side_mid"]=q.mid_price if r["side"]=="YES" else 1-q.mid_price
        r["prior_volume"]=float(q.volume)
        r["year"]=pd.Timestamp(r["entry_ts"],unit="s").year
        if r["year"]!=pd.Timestamp(r["exit_ts"] or r["label_ts"],unit="s").year:
            raise ValueError("Year-end open position requires mark attribution")
    nav=pd.Series(metrics["nav"],index=pd.to_datetime(metrics["dates"]))
    annual={}
    opening=10000
    for year,history in nav.groupby(nav.index.year):
        row=period([t for t in trades if t["year"]==year])
        if abs(history.iloc[-1]-opening-row["pnl"])>.0001:
            raise ValueError("Year and equity curve disagree")
        row.update(opening=opening,return_pct=round(100*row["pnl"]/opening,4),ending=history.iloc[-1])
        annual[str(year)]=row
        opening=history.iloc[-1]
    return annual


def diagnostic(f):
    """Forecast errors are scored on all observed ladders before entry selection."""
    d=f.drop_duplicates(["event_id","entry_ts"])
    result=dict(films=f.event_id.nunique(),quotes=len(f),history=float(d.adapt_n.median()),
                weight=float(d.adapt_weight.mean()),bias=float(d.adapt_bias.mean()),
                buffer=float(d.uncertainty.median()))
    for col in ("mid_price","p_s3","p_adaptive"):
        err=f[col]-f.outcome_yes
        movie=pd.DataFrame(dict(error=err,brier=err**2)).groupby([f.event_id,f.entry_ts]).mean().groupby(level=0).mean()
        result[col]=movie.mean().to_dict()
    return result


def paired(books,films):
    """Keep all strikes together and skipped films at zero. Do not resize history."""
    weeks=pd.to_datetime(films.close_ts,unit="s").dt.to_period("W")
    profits=pd.DataFrame(0.,index=films.index,columns=NAMES)
    for k,legs in books.items():
        for trade in legs:
            profits.loc[trade["event_id"],k]+=trade["pnl"]
    tests={}
    for a,b in zip(NAMES[1:],NAMES):
        difference=profits[a]-profits[b]
        trial=compare_weeks(difference,weeks)
        trial.update(reference=b,total=round(difference.sum(),2),
                     ex_top3=round(difference.sort_values().iloc[:-3].sum(),2))
        tests[a]=trial
    adjusted=holm({k:t["p"] for k,t in tests.items()})
    for k,t in tests.items():
        t["holm"]=adjusted[k]
    return tests,profits


def activity_check(books):
    """Post hoc 2025 comparison at the adaptive film count, retaining realized sizes."""
    def positions(name):
        return pd.DataFrame([r for r in books[name] if r["year"]==2025]).groupby("event_id")[["pnl","stake"]].sum()
    target=positions("S3-Adaptive")
    result={}
    for name in NAMES[:3]:
        ref=positions(name)
        rng=np.random.default_rng(202503)
        draws=np.argsort(rng.random((20000,len(ref))),axis=1)[:,:len(target)]
        comparison=ref.pnl.to_numpy()[draws].sum(axis=1)
        keep=ref.index.intersection(target.index)
        result[name]=dict(n=len(target),shared=len(keep),shared_pnl=round(ref.loc[keep].pnl.sum(),2),
                          skipped_pnl=round(ref.loc[~ref.index.isin(keep)].pnl.sum(),2),
                          median=round(float(np.median(comparison)),2),
                          pct_at_least_as_good=round(float((comparison>=target.pnl.sum()-1e-7).mean()*100),2),
                          matched_turnover=round(ref.pnl.sum()*target.stake.sum()/ref.stake.sum(),2))
    return result


def run():
    digest=hashlib.sha256(PANEL.read_bytes()).hexdigest()
    reference=json.loads(Path("data/rt_final_accounts.json").read_bytes())
    if digest!=reference["panel_sha256"]:
        raise ValueError("Frozen inputs changed")
    p=duckdb.read_parquet(str(PANEL)).df()
    if not p.horizon_days.between(5,14).all():
        raise ValueError("Outside original window")
    f=rt_ev_forecasts.forecast(p)
    pd.testing.assert_frame_equal(p,f[p.columns])
    if not (f.adapt_last_ts.fillna(0)<f.entry_ts).all():
        raise ValueError("Late forecast")
    checks=rt_ev_forecasts.check_prefix(p)
    diagnostics={str(year):diagnostic(g) for year,g in f.groupby(pd.to_datetime(f.close_ts,unit="s").dt.year)}
    accounts,books,curves={},{},{}
    for name in NAMES:
        adaptive=name in NAMES[3:]
        probability=f.p_adaptive.to_numpy() if adaptive else None
        buffer=f.uncertainty.to_numpy() if name==NAMES[-1] else None
        data,scans=rt_ev_replay.prepare(p,name,probability,buffer)
        m,t=rt_ev_replay.simulate(data,scans,name)
        check=rt_ev_audit.verify(data,scans,m,t,name,parity=name in NAMES[:2])
        limited,small=rt_ev_replay.simulate(data,scans,name,depth=100)
        rt_ev_audit.verify(data,scans,limited,small,name)
        for paths in (m,limited):
            if list(paths["dates"])!=reference["dates"]:
                raise ValueError("Unequal calendars")
        if name in NAMES[:2]:
            np.testing.assert_allclose(m["nav"],reference["results"][name]["nav"],rtol=0,atol=1e-6)
        years=by_year(m,t,p)
        accounts[name]={**{key:m[key] for key in METRICS}, "annual":years,"audit":check,
                        "cap100":limited["net_pnl"],"all":period(t),
                        "limited_annual":by_year(limited,small,p)}
        curves[name]=m["nav"]
        books[name]=t
        print(name,m["net_pnl"],years["2025"]["pnl"],period(t)["YES"],flush=True)
    films=p.groupby("event_id").agg(close_ts=("close_ts","min"),title=("title","first"))
    tests,profits=paired(books,films)
    paths=sorted(Path("scripts").glob("rt_ev_*.py"))
    report=dict(activity=activity_check(books),prefix=checks,diagnostics=diagnostics,panel_sha256=digest,accounts=accounts,paired=tests,
                source=reference["run_id"],code={s.name:hashlib.sha256(s.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                                                for s in paths if s.stem!="rt_ev_display"})
    report["run_id"]=hashlib.sha256(json.dumps(report,sort_keys=True,allow_nan=False).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    pd.DataFrame([dict(strategy=k,year=year,opening=r["opening"],ending=r["ending"],films=r["films"],
                       net_pnl=r["pnl"],return_pct=r["return_pct"],yes_orders=r["YES"]["orders"],
                       yes_pnl=r["YES"]["pnl"],no_orders=r["NO"]["orders"],no_pnl=r["NO"]["pnl"],
                       turnover=r["staked"],fees=r["fees"],stop_effect=r["stop_effect"])
                  for k,v in accounts.items() for year,r in v["annual"].items()]).to_csv("data/rt_ev_annual.csv",index=False)
    pd.DataFrame(curves,index=reference["dates"]).to_csv("data/rt_ev_daily.csv",index_label="date")
    films["year"]=pd.to_datetime(films.close_ts,unit="s").dt.year
    films[["year","title"]].join(profits.round(2)).to_csv("data/rt_ev_films.csv")
    pd.DataFrame([dict(t,strategy=k) for k,legs in books.items() for t in legs]).to_csv("data/rt_ev_orders.csv",index=False)


if __name__=="__main__":
    run()
