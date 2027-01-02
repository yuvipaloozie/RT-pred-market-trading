"""Synthetic quote chronology tests. No archived metadata or network needed."""
import json

import pandas as pd
import pytest

from scripts import rt_window_quotes as q


def bar(ts, bid=.3, ask=.4):
    return dict(ts=ts, bid=bid, ask=ask, vol="2.50")


def test_open_and_candle_clocks_exclude_precreation_and_forward_quotes():
    bars = [bar(8),bar(11),bar(15)]
    times = [8,11,15]
    assert q._observation(bars,times,10,9)=={"status":"unlisted"}
    assert q._observation(bars,times,10,10)=={"status":"no_bar"}
    r = q._observation(bars,times,10,14)
    assert (r["snapshot_ts"],r["volume"],r["mid_price"])==(11,2.5,.35)
    assert q._observation(bars,times,10,15+q.DAY)["status"]=="ok"
    assert q._observation(bars,times,10,16+q.DAY)["status"]=="stale"


@pytest.mark.parametrize("bid,ask,status",[(.51,.50,"invalid_market"),(.25,None,"missing_side"),
                                           (0,.30,"invalid_market"),(.30,1,"invalid_market")])
def test_unavailable_latest_quote_does_not_fall_back(bid,ask,status):
    quote = q._observation([bar(2),bar(3,bid,ask)],[2,3],1,3)
    assert quote=={"status":status,"snapshot_ts":3}


def test_repair_adds_only_unseen_times_and_rejects_duplicate_keys():
    old = dict(ticker="A",event_ticker="film",candles=[bar(4)])
    new = dict(old,candles=[bar(1),bar(4,.31)])
    assert q._combine(old,new)["candles"]==[bar(1),bar(4)]
    with pytest.raises(ValueError, match="Mismatched"):
        q._combine(old,dict(new,event_ticker="different"))
    with pytest.raises(ValueError, match="Repeated"):
        q._combine(old,dict(new,candles=[bar(2),bar(2)]))


def test_repair_distinguishes_internal_gaps_and_dst():
    day = q.DAY
    assert not q._needs_repair([day,2*day+3600],0,3*day)
    assert q._needs_repair([day,3*day],0,3*day)
    assert q._needs_repair([2*day,3*day],0,3*day)
    assert q._needs_repair([day],0,3*day)
    assert q._needs_repair([],0,3*day)
    # T-35 through close covers every scan but truncates T-30 drift.
    assert q._needs_repair(list(range(5*day,41*day,day)),0,40*day)
    assert not q._needs_repair(list(range(day,41*day,day)),0,40*day)


def test_universe_keeps_unopened_strikes_but_only_scores_known_films(monkeypatch):
    day = q.DAY
    def stamp(t):
        return pd.Timestamp(t,unit="s",tz="UTC").isoformat()
    record = dict(event_ticker="film",title="Film Rotten Tomatoes score?",open_time=stamp(day),
                  created_time=stamp(2*day),close_time=stamp(32*day),settlement_ts=stamp(33*day),
                  floor_strike=55,expiration_value="65",result="yes")
    markets = {"A":record,"B":dict(record,open_time=stamp(31*day)),
               "C":dict(record,event_ticker="unknown")}
    def archive(_):
        return (markets,{"kalshi:film":0},{"film":34*day,"unknown":33*day},
                {key:[bar(day),bar(3*day),bar(33*day)] for key in markets})
    monkeypatch.setattr(q,"_inputs",archive)
    raw, coverage, daily = q.load(return_daily=True)
    assert len(daily)==3*31
    assert set(raw.ticker)=={"A"}
    assert raw.snapshot_ts.eq(3*day).all()
    assert raw.label_ts.eq(34*day).all()
    assert raw.horizon_days.tolist()==[29,28]
    assert coverage["days"]["30"]["statuses"]=={"unlisted":1,"no_bar":1}
    assert coverage["days"]["29"]["quotes"]==1
    assert coverage["unknown_films"]==1
    json.dumps(coverage,allow_nan=False)

