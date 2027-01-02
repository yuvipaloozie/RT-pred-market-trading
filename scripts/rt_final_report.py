"""Paired inference, annual results and portable five-account tearsheets."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import rt_early_study as early
from .rt_final_panel import PANEL

DATA=Path("data")
OUT=DATA/"rt_final_tearsheets.json"
PAIRS={"stop":("A2-Protected","A2"),"selection":("S3-Fixed","A2-Protected"),
       "sizing":("S3-NO","S3-Fixed"),"cap":("S3-NO-6","S3-NO")}
FIELDS=("ending_equity","net_pnl","return_pct","cagr_pct","vol_pct","sharpe","weekly_sharpe","sortino",
        "max_dd_pct","trough","calmar","films","n_trades","contracts","profit_factor","win_rate_pct",
        "expectancy","avg_exposure_pct","peak_exposure_pct","avg_days","exited","entry_fees","exit_fees")


def annual(nav):
    opening=10000
    values={}
    for year,series in nav.groupby(nav.index.year):
        values[str(year)]=round(100*(series.iloc[-1]/opening-1),3)
        opening=series.iloc[-1]
    return values


def comparisons(profits,weeks):
    rows={}
    for name,(a,b) in PAIRS.items():
        delta=profits[a]-profits[b]
        rows[name]=dict(early.compare_weeks(delta,weeks),net=round(delta.sum(),2),
                        ex_top3=round(delta.sort_values().iloc[:-3].sum(),2))
    for k,v in early.holm({k:r["p"] for k,r in rows.items()}).items():
        rows[k]["holm"]=v
    return rows


def run():
    accounts,shuffle,bias,cal=[json.loads((DATA/f"rt_final_{name}.json").read_bytes())
                               for name in ("accounts","shuffle","bias","calibration")]
    digest=hashlib.sha256(PANEL.read_bytes()).hexdigest()
    if any(s["panel_sha256"]!=digest for s in (accounts,shuffle,bias,cal)):
        raise ValueError("Mismatched panel fingerprints")
    p=duckdb.read_parquet(str(PANEL)).df()
    weeks=pd.to_datetime(p.groupby("event_id").close_ts.min(),unit="s").dt.to_period("W")
    results=accounts["results"]
    profits=pd.DataFrame({k:r["film_pnl"] for k,r in results.items()})
    if profits.isna().any().any() or set(profits.index)!=set(weeks.index):
        raise ValueError("Every film needs a paired outcome, including skips")
    dates=pd.to_datetime(accounts["dates"])
    nav=pd.DataFrame({k:r["nav"] for k,r in results.items()},index=dates)
    rows={}
    for k,r in results.items():
        if round(nav[k].iloc[-1]-10000,2)!=round(profits[k].sum(),2):
            raise ValueError("Cash and daily ledger do not match")
        rows[k]={key:r[key] for key in FIELDS}
        rows[k].update(annual(nav[k]),without_best_three=round(profits[k].sort_values().iloc[:-3].sum(),2))
        rows[k]["weekly_ci"]=early.ml.paired(profits[k],weeks.loc[profits.index])["ci"]
    if shuffle["actual"]["pnl"]!=results["S3-NO"]["net_pnl"]:
        raise ValueError("Shuffle reference changed")
    comparison=comparisons(profits,weeks)
    report=dict(rows=rows,paired=comparison,films=len(weeks),weeks=weeks.nunique(),quotes=len(p),
                dates=[accounts["dates"][0],accounts["dates"][-1]],panel_sha256=digest,
                accounts=accounts["run_id"],bias=bias["run_id"],calibration=cal["run_id"],
                shuffle_sha256=hashlib.sha256((DATA/"rt_final_shuffle.json").read_bytes()).hexdigest())
    report["run_id"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    nav.to_csv(DATA/"rt_final_daily.csv",index_label="date")
    frame=pd.DataFrame.from_dict(rows,orient="index").drop(columns="weekly_ci")
    for j,col in enumerate(("low_per_eligible_film","high_per_eligible_film")):
        frame[col]=[r["weekly_ci"][j] for r in rows.values()]
    frame.join(pd.DataFrame.from_dict({k:r["scenarios"] for k,r in results.items()},orient="index")
               .add_prefix("pnl_")).round(5).to_csv(DATA/"rt_final_tearsheets.csv",index_label="strategy")
    print(report["run_id"],comparison)
    print(frame[["2024","2025","2026","without_best_three","low_per_eligible_film","high_per_eligible_film"]].to_string())


if __name__=="__main__":
    run()
