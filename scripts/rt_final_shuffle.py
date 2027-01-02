"""Conditional film-forecast placebo. These permutations are never trading inputs."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .rt_final_panel import PANEL
from . import rt_window_study as study

OUT=Path("data/rt_final_shuffle.json")
SEED=27182


def assignments(panel):
    events=panel.groupby("event_id").agg(close=("close_ts","min"),level=("mkt_mean","first"),
                                           days=("horizon_days",lambda x:tuple(sorted(x.unique()))))
    year=pd.to_datetime(events.close,unit="s").dt.year
    blocks=events.groupby([year,events.level//20,events.days]).indices
    paths=panel.pivot_table(index="event_id",columns="horizon_days",values="film_mean").reindex(events.index)
    return paths,blocks


def score(panel):
    # Fit once per decision time, always to settled real T7 forecasts. The placebo
    # only breaks the mapping from a test movie to its own as-of score trajectory.
    reference=panel[panel.horizon_days==7]
    alpha=np.zeros(len(panel))
    beta=np.zeros(len(panel))
    for ts,ix in panel.groupby("entry_ts").indices.items():
        weights,last=study.ml.dyn.legacy_fit(reference,ts)
        if last>=ts:
            raise ValueError("Late calibration")
        g=panel.iloc[ix]
        alpha[ix]=weights[0]+g.lp*weights[1]-g.mkt_mean*weights[2]/25+g.live_drift*weights[4]
        beta[ix]=weights[2]/25
    return alpha,beta


def run(n=999):
    p=duckdb.read_parquet(str(PANEL)).df().sort_values(study.ORDER).reset_index(drop=True)
    paths,blocks=assignments(p)
    idx=paths.index.get_indexer(p.event_id)
    day=paths.columns.get_indexer(p.horizon_days)
    matrix=paths.to_numpy()
    rng=np.random.default_rng(SEED)
    a,b=score(p)
    data,scans=study.replay._prepare(p,study.replay.calendar(p),24,False)
    full=[r for _,group in scans for r in group]
    if [(r.ticker,r.entry_ts) for r in full]!=list(zip(p.ticker,p.entry_ts)):
        raise ValueError("Scan order changed")
    weights=1/p.groupby(["event_id","entry_ts"]).ticker.transform("size")
    weights/=p.groupby("event_id").entry_ts.transform("nunique")*len(paths)
    weights=weights.to_numpy()
    y=p.outcome_yes.to_numpy()
    # Filter only rows that fail the original static execution constraints.
    groups=[]
    i=0
    for key,group in scans:
        valid=[(j,r) for j,r in enumerate(group,i) if r.embargo_proxy_ok and 0<r.spread<=.06
               and .35-1e-9<=1-r.yes_bid<=.92+1e-9]
        groups.append((key,valid))
        i+=len(group)
    def evaluate(prob):
        rows=[(k,[r._replace(p_s3=float(prob[j])) for j,r in g]) for k,g in groups]
        # The protected 60% stop depends only on price after entry.
        pnl=study.replay.audit.account(data,rows,study.replay.ACCOUNT)[0]["net_pnl"]
        return dict(pnl=pnl,brier=float(weights@((y-prob)**2)))

    outcomes=[]
    for i in range(n+1):
        donor=np.arange(len(paths))
        if i:
            for ids in blocks.values():
                donor[ids]=rng.permutation(ids)
        mu=matrix[donor[idx],day]
        if not np.isfinite(mu).all():
            raise ValueError("Mismatched donated horizon")
        prob=np.clip(1/(1+np.exp(-(a+b*mu))),.005,.995)
        if not i:
            np.testing.assert_allclose(p.p_s3,prob,rtol=0,atol=1e-10)
        outcomes.append(evaluate(prob))
    actual=outcomes[0]
    if actual["pnl"]!=study.replay.run(p)[0]["net_pnl"]:
        raise ValueError("Placebo baseline failed")
    nofilm=study.ml.calibrate(p,p.mkt_mean)
    report=dict(n=n,seed=SEED,panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
                interchangeable=sum(len(g) for g in blocks.values() if len(g)>1),
                actual=actual,no_film=evaluate(nofilm),midpoint_brier=float(weights@((y-p.mid_price)**2)))
    for metric,sign in (("pnl",1),("brier",-1)):
        null=np.array([r[metric] for r in outcomes[1:]])
        report[metric]=dict(median=float(np.median(null)),interval=np.quantile(null,[.025,.975]).tolist(),
                            p=float((1+(sign*null>=sign*actual[metric]).sum())/(n+1)))
    report["profits"]=[x["pnl"] for x in outcomes[1:]]
    OUT.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in report.items() if k!="profits"})


if __name__=="__main__":
    run()
