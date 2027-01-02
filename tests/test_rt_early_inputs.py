"""All fixtures are derived from committed revision summaries, never a live query."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from scripts import rt_early_inputs as early


MID = "kalshi:KXRTMOANA2"
EVENT = MID.split(":")[1]
TITLE = "Moana 2"


def _snapshot():
    rows = json.loads((early.EXTRA/"features.json").read_bytes())[MID]
    day = pd.Timestamp(rows["21"]["close_date"], tz="UTC")
    entry = int((day-pd.Timedelta(days=14)).timestamp())
    return rows,entry


def _history():
    _,entry = _snapshot()
    row = early.film.features(TITLE,entry)
    return pd.DataFrame([dict(**row, entry_ts=entry,label_ts=entry+123456,
                              final_rt_score=68)],index=[EVENT])


def test_complete_archives():
    originals = json.loads((early.ORIGINAL/"features.json").read_bytes())
    supplement = json.loads((early.EXTRA/"features.json").read_bytes())
    assert not originals.keys() & supplement.keys()
    assert (len(originals),len(supplement)) == (118,38)
    rows = []
    for mid, pair in {**originals,**supplement}.items():
        ref = pair["21"]
        close = int(pd.Timestamp(ref["close_date"],tz="UTC").timestamp())
        rows.append(dict(movie_id=mid,title=ref["wiki_article"],close_ts=close,entry_ts=close-14*86400))
    archive = early.load(pd.DataFrame(rows))
    assert len(archive)==156 and all(set(r)=={"21","30"} for r in archive.values())


def test_wrong_article_rejected_and_reported():
    _,entry = _snapshot()
    raw = pd.DataFrame([dict(movie_id=MID,title="Unrelated film",close_ts=entry+14*86400,entry_ts=entry)])
    with pytest.raises(ValueError, match="Article title mismatch"):
        early.load(raw)
    assert early.load(raw,allow_partial=True)=={MID:{}}
    assert early.issues(raw)=={MID:{"21":"Article title mismatch","30":"Article title mismatch"}}


def test_identity_and_clocks():
    rows,entry = _snapshot()
    ids=json.loads((early.EXTRA/"identities.json").read_bytes())
    row=rows["21"]
    def verify(**changes):
        early._validate({**row,**changes},ids,MID,TITLE,row["close_date"],21,entry)
    verify()
    with pytest.raises(ValueError,match="identity"):
        verify(source="https://en.wikipedia.org/w/index.php?oldid=999999999999")
    with pytest.raises(ValueError,match="timestamp"):
        verify(latest_rev_ts=row["cutoff_date"]+"T00:00:00Z")
    with pytest.raises(ValueError,match="timestamp"):
        stamp=pd.Timestamp(row["cutoff_ts"],unit="s",tz="UTC").isoformat()
        verify(latest_rev_ts=stamp,t14_rev_ts=stamp)
    with pytest.raises(ValueError,match="cutoff"):
        early._clock(row,21,row["cutoff_ts"])
    with pytest.raises(ValueError,match="cutoff"):
        verify(cutoff_ts=entry+1)
    with pytest.raises(ValueError,match="cutoff"):
        verify(cutoff_t14="2024-01-01")


def test_fill_by_family_and_t30_fallback():
    rows,_ = _snapshot()
    hist = _history()
    hist.loc[EVENT,["production","production_ts","t14_wiki_bytes"]]=[1,hist.loc[EVENT,"entry_ts"]-1,5.]
    original=deepcopy(hist)
    enriched=early.pair(hist,{MID:rows})
    pd.testing.assert_frame_equal(hist,original)
    assert enriched.loc[EVENT,"t14_wiki_bytes"]==5.
    assert enriched.loc[EVENT,"wiki_ts"]==rows["21"]["cutoff_ts"]
    for h in ("21","30"):
        assert enriched.loc[EVENT,"t"+h+"_edits"]==pytest.approx(np.log1p(rows[h]["wiki_edits_30d"]))
        assert enriched.loc[EVENT,"t"+h+"_production_ts"]==rows[h]["cutoff_ts"]
    assert enriched.loc[EVENT,"final_rt_score"]==68
    assert enriched.loc[EVENT,"length"]==len(TITLE)
    fallback=early.pair(hist,{MID:{"30":rows["30"]}})
    assert fallback.loc[EVENT,"wiki_ts"]==rows["30"]["cutoff_ts"]
    assert fallback.loc[EVENT,"t21_wiki_ts"]==0
    assert fallback.loc[EVENT,"t30_wiki_ts"]==rows["30"]["cutoff_ts"]

