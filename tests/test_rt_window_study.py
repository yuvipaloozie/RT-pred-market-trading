"""The extended scan must never use a future T14 price or a later label."""
import hashlib
import json

import numpy as np
import pandas as pd

from scripts import rt_window_study as study


def test_shift_anchor_restarts_at_first_quote_inside_window():
    frame=pd.DataFrame(dict(event_id=["a"]*3,entry_ts=[1,2,3],strike=[60]*3,
                            horizon_days=[28,19,11],mkt_mean=[50.,60.,62.]))
    assert study.window(frame,30,5).embargo_proxy_ok.tolist()==[True,False,False]
    assert study.window(frame,21,5).embargo_proxy_ok.tolist()==[True,True]
    assert study.window(frame,30,15).entry_ts.tolist()==[1,2]


def test_no_backwards_drift_or_label_at_cutoff():
    data=[]
    for n in range(12):
        for day in [30,14,7]:
            entry=100*n+31-day
            for strike in [50,65,85]:
                data.append(dict(entry_ts=entry,close_ts=100*n+31,opened=100*n,snapshot_ts=entry-1,
                                 label_ts=100*n+101,horizon_days=day,event_id=str(n),
                                 ticker=f"{n}-{strike}",strike=strike,mid_price=(100-strike+day/10)/100,
                                 outcome_yes=int(strike<65),film_mean=59.,film_train_ts=0,live_drift=0.,
                                 wiki_ts=0,production_ts=0))
    frame=pd.DataFrame(data)
    baseline=study.probabilities(frame)
    assert (baseline.loc[baseline.horizon_days>7,"cal_drift"]==0.).all()
    assert (baseline.s3_train_ts < baseline.entry_ts).all()
    assert baseline.s3_train_ts.max()>0
    study.check_prefix(frame,baseline)
    frame.loc[frame.horizon_days==14,"mid_price"]+=.05
    changed=study.probabilities(frame)
    same=baseline.entry_ts<=1001
    # Only the last movie's future T14 should be invisible to its first forecast.
    future=frame.copy()
    future.loc[future.entry_ts>1001,"mid_price"]-=.04
    np.testing.assert_allclose(changed.loc[same,"p_s3"],study.probabilities(future).loc[same,"p_s3"])


def test_research_summary():
    d=json.loads(study.OUT.read_bytes())
    run=d.pop("run_id")
    assert run==hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
    assert d["rows"]==31*d["coverage"]["contracts"]
    assert set(d["windows"])=={"14-5","21-5","30-5","30-15"}
    for name,w in d["windows"].items():
        start,end=map(int,name.split("-"))
        assert all(end<=int(day)<=start for day in w["day_counts"])
        assert len(w["nav"])==len(d["dates"])
        assert len(w["prefix"])==3
        assert round(w["nav"][-1]-10000,2)==w["net_pnl"]
        assert sum(w["day_counts"].values())==w["films"]
