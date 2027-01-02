"""Small-data checks and published experiment invariants. No private inputs needed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import rt_ml_study as study


def test_equal_film_weights_and_clock():
    frame = pd.DataFrame(dict(event_id=list("aaab"), horizon_days=[14,14,13,14],
                              actual_score=[50]*4, outcome_yes=[0]*4))
    loss = study.film_losses(frame,[1.,1.,0.,0.],np.array([50]*4))
    assert loss.groupby(level=0).mean().brier.mean() == pytest.approx(.25)
    weeks = pd.Series([1,1,2,3])
    delta = pd.Series([1.,-1.,.5,-.5])
    result = study.paired(delta,weeks)
    assert result["weeks"]==3 and result["delta"]==0
    assert result["omit_week"]==pytest.approx([-1/6,1/6])
    with pytest.raises(ValueError,match="Unmatched"):
        study.paired(delta, weeks.iloc[:-1])


def test_calibration_ignores_labels_settling_at_entry():
    frame = pd.DataFrame(dict(entry_ts=[1]*30+[2,3], label_ts=[2]*30+[4,4],
        snapshot_ts=[1]*32, horizon_days=[7]*32, outcome_yes=[0,1]*16,
        lp=np.linspace(-1,1,32), mkt_mean=[60.]*32, diff=[0.]*32, hype=[0.]*32,
        cal_drift=[0.]*32, live_drift=[0.]*32))
    scores = np.full(32,60.)
    p=study.calibrate(frame,scores)
    frame.loc[:10,"outcome_yes"]=1
    changed=study.calibrate(frame,scores)
    np.testing.assert_array_equal(p[:31],changed[:31])
    assert p[-1]!=changed[-1]
    frame.loc[0,"snapshot_ts"]=2
    with pytest.raises(ValueError,match="Invalid quote"):
        study.calibrate(frame,scores)


def test_published_study():
    d=json.loads(study.OUTPUT.read_bytes())
    run=d.pop("run_id")
    assert run==hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
    assert d["source_id"]==json.loads(Path("data/dynamic_inputs.json").read_bytes())["run_id"]
    for name, value in d["code"].items():
        assert value==hashlib.sha256((Path("scripts")/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert d["films"]==sum(d["years"].values())
    assert set(d["results"])=={study.BASE,study.CONTROL,"midpoint",*study.MODELS}
    base=d["results"][study.BASE]
    assert base["scenarios"]["base"]["ending_equity"]==17443.64
    for name,row in d["results"].items():
        assert row["paired"]["delta"]==pytest.approx(row["all"]["brier"]-base["all"]["brier"])
        if name!="midpoint":
            assert row["cash_delta"]["delta"]*d["films"]==pytest.approx(
                row["scenarios"]["base"]["ending_equity"]-17443.64)

