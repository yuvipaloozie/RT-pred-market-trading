"""Synthetic prospective timing and equal-film checks, independent of private data."""
import numpy as np
import pandas as pd
import pytest

from scripts.rt_ev_forecasts import FIELDS, check_prefix, forecast


def row(film, entry, settle, y=0, mid=.6, s3=.5, horizon=14, strike=60):
    return dict(event_id=film, ticker=f"{film}-{strike}", horizon_days=horizon,
                entry_ts=entry, snapshot_ts=entry-1, label_ts=settle,
                p_s3=s3, mid_price=mid, outcome_yes=y, film_train_ts=0)


def test_equal_film_weights_shrink_then_blend():
    frame=pd.DataFrame([row("a",1,2,mid=.8,s3=.8,strike=i) for i in range(9)] +
                       [row("b",2,3,y=1,mid=.4,s3=.4),row("c",4,9)])
    last=forecast(frame).iloc[-1]
    assert last.adapt_n==2
    assert last.adapt_bias==pytest.approx(.1*2/32)
    assert last.adapt_weight==0
    assert last.p_adaptive==pytest.approx(.6-.1*2/32)
    assert last.uncertainty==pytest.approx(.7)


def test_settlement_ties_cold_start_and_clipped_slope():
    frame=pd.DataFrame([row("a",1,4),row("b",4,7),row("c",5,9),
                        row("d",8,10,horizon=13)])
    f=forecast(frame)
    assert f.adapt_n.tolist()==[0,0,1,0]
    assert f.adapt_last_ts.tolist()==[0,0,4,0]
    assert (f.uncertainty==1.).all()
    assert f.adapt_weight.iloc[2]==pytest.approx(1/31)
    assert f.p_adaptive.iloc[2]==pytest.approx((30/31)*(.6-.6/31)+.5/31)
    assert f.p_adaptive.iloc[3]==.6


def test_only_latest_thirty_settled_movies_and_input_order():
    frame=pd.DataFrame([row(str(i),i+1,i+3,y=int(i<11)) for i in range(44)])
    shuffled=frame.sample(frac=1,random_state=13)
    result=forecast(shuffled)
    assert result.index.equals(shuffled.index)
    assert result.loc[43,"adapt_n"]==30
    assert result.loc[43,"adapt_weight"]==.5
    assert result.loc[43,"adapt_bias"]==pytest.approx(.3)
    pd.testing.assert_frame_equal(result[FIELDS].sort_index(),forecast(frame)[FIELDS])
    assert len(check_prefix(shuffled))==3


def test_no_positive_skill_means_zero_s3_weight():
    f=forecast(pd.DataFrame([row("a",1,2,y=1),row("b",3,5)]))
    assert f.adapt_weight.iloc[-1]==0.
    assert f.p_adaptive.iloc[-1]>.6


@pytest.mark.parametrize("field,value",[("snapshot_ts",2),("film_train_ts",1),
                                         ("label_ts",1),("p_s3",np.nan)])
def test_invalid_inputs_fail_closed(field,value):
    bad=row("a",1,3)
    bad[field]=value
    with pytest.raises(ValueError):
        forecast(pd.DataFrame([bad]))
