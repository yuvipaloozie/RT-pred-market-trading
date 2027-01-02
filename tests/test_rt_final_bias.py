"""First-scan selection and per-contract pricing in the RT-01 replay."""
import hashlib
import json

import pandas as pd
import pytest

from scripts import rt_final_bias as bias


def row(film, ticker, day, bid, yes, shift=True):
    entry = (20-day)*86400
    return dict(event_id=film, ticker=ticker, entry_ts=entry, opened=0,
                snapshot_ts=entry-600, close_ts=20*86400, label_ts=21*86400,
                is_festival_premiere=0, horizon_days=day, yes_bid=bid, yes_ask=bid+.02,
                outcome_yes=yes, embargo_proxy_ok=shift)


def test_first_eligible_keeps_entire_permitted_ladder():
    panel = pd.DataFrame([row("f","a",12,.3,0), row("f","a",14,.7,0),
                          row("f","a",13,.55,0), row("f","b",13,.50,1),
                          row("f","c",13,.65,1,False)])
    broad, eligible = bias.samples(panel)
    assert broad.horizon_days.tolist() == [14]
    assert eligible.ticker.tolist() == ["a","b"]
    x = eligible.iloc[1]
    assert x.premium == pytest.approx(-49)
    assert x.before_fee == -50
    assert x.net == -51.75
    assert x.single == -52
    panel["outcome_yes"] = 1-panel.outcome_yes
    assert bias.samples(panel)[1].index.tolist() == eligible.index.tolist()


def test_one_vote_per_film():
    _, qualified = bias.samples(pd.DataFrame([row("a","x",11,.5,1),row("b","y",12,.5,0),
                                              row("b","z",12,.5,0)]))
    result = bias.summarize(qualified,pd.Series(pd.to_datetime(["2025-05-01"]*2),index=["a","b"]))
    assert result["films"] == 2
    assert result["premium"] == pytest.approx(1)
    assert result["net"] == pytest.approx(-1.75)


def test_invalid_quote_clocks_and_duplicates_rejected():
    quote = row("a","x",14,.5,0)
    with pytest.raises(ValueError):
        bias.samples(pd.DataFrame([quote,quote]))
    with pytest.raises(ValueError):
        bias.samples(pd.DataFrame([dict(quote,snapshot_ts=quote["entry_ts"]+1)]))


def test_bias_report_consistency():
    result = json.loads(bias.OUT.read_bytes())
    assert result.pop("run_id") == hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    assert result["all_first"]["films"] >= result["eligible"]["films"]
    assert sum(r["films"] for r in result["year"].values()) == result["eligible"]["films"]
    for prefix,group in (("all_first","yes_bins"),("eligible","no_bins")):
        sample = result[prefix]
        assert sum(r["strikes"] for r in result[group].values()) == sample["strikes"]
        assert sample["premium"] >= sample["before_fee"] >= sample["net"] >= sample["single"]
