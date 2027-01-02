"""Regression checks independent of local Kalshi history."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import rt_final_report as report, rt_final_shuffle as shuffle


def test_swaps_keep_the_same_horizon_history_and_price_band():
    panel=pd.DataFrame(dict(event_id=list("aabbccd"),horizon_days=[14,13,14,13,14,13,13],
                            film_mean=[50,51,54,55,68,69,58],close_ts=[1]*7,
                            mkt_mean=[61,62,69,70,41,41,64]))
    paths,blocks=shuffle.assignments(panel)
    assert sorted(map(len,blocks.values()))==[1,1,2]
    donors=next(g for g in blocks.values() if len(g)>1)
    assert set(paths.index[donors])=={"a","b"}
    assert paths.loc["a",13]==51


def test_year_boundary_preserves_open_equity():
    nav=pd.Series([11000,12100,9900],index=pd.to_datetime(["2024-12-31","2025-01-01","2025-12-31"]))
    assert report.annual(nav)=={"2024":10.,"2025":-10.}


def test_final_reports_share_panel_and_restore_equity():
    def read(name):
        return json.loads(Path("data/rt_final_"+name+".json").read_bytes())
    d=read("tearsheets")
    assert d.pop("run_id")==hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
    a=read("accounts")
    for name in ("bias","calibration","accounts","shuffle"):
        m=read(name)
        assert d["panel_sha256"]==m["panel_sha256"]
        if name!="shuffle":
            assert d[name]==m["run_id"]
    assert set(a["results"])==set(d["rows"]) and len(d["rows"])==5
    daily=pd.read_csv("data/rt_final_daily.csv")
    assert list(daily.date)==a["dates"]
    for k,r in a["results"].items():
        np.testing.assert_allclose(daily[k],r["nav"])
        assert len(r["film_pnl"])==d["films"]
        assert round(sum(r["film_pnl"].values()),2)==d["rows"][k]["net_pnl"]
    assert a["results"]["S3-NO"]["net_pnl"]==read("shuffle")["actual"]["pnl"]
    assert d["paired"]["selection"]["net"]==a["attribution"]["selection"]
    assert d["paired"]["sizing"]["net"]==a["attribution"]["sizing"]
