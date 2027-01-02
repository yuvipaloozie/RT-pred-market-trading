"""Rebuild the original S3 feature policy on the repaired, daily T14..5 sample."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import rt_window_study as study

PANEL=Path("data/rt_final_panel.parquet")


def run():
    prior=json.loads(study.OUT.read_bytes())
    if prior["source_id"]!=study.ml.verify_inputs():
        raise ValueError("Original vintage changed")
    for path,digest in prior["hashes"].items():
        if hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=digest:
            raise ValueError("Window study source changed: "+path)
    raw,_=study.quotes.load()
    raw=raw[raw.horizon_days.between(5,14)]
    priors=study.models.film_priors(raw,original_only=True)
    full=study.probabilities(priors)
    study.check_prefix(priors,full)
    panel=study.window(full,14,5).reset_index(drop=True)
    # Check all original-only feature clocks and the exact previously reported result.
    expected=prior["windows"]["14-5"]["original_features"]
    if study.replay.run(panel)[0]["net_pnl"]!=expected:
        raise ValueError("Repaired S3 reference failed")
    archived=duckdb.read_parquet(str(study.PANEL)).df()
    check=archived[archived.horizon_days.between(5,14)&archived.p_s3.notna()]
    keys=study.KEY
    cols=["yes_bid","yes_ask","volume","snapshot_ts","label_ts","outcome_yes"]
    pd.testing.assert_frame_equal(check.set_index(keys)[cols].sort_index(),panel.set_index(keys)[cols].sort_index(),
                                  check_dtype=False)
    with duckdb.connect() as db:
        db.from_df(panel).write_parquet(str(PANEL))
    print(len(panel),panel.event_id.nunique(),expected)


if __name__=="__main__":
    run()
