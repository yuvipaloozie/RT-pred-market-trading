"""Read-only adversarial replay: python -m scripts.rt_ml_prefix from the repo root."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import rt_ml_study as study


def change_unknown(frame, cut):
    """Change even outcomes of movies already open at the cutoff."""
    frame = frame.copy()
    unknown = frame.label_ts >= cut
    if not (unknown & (frame.entry_ts <= cut)).any():
        raise ValueError("Cutoff has no outstanding labels")
    frame.loc[unknown, "actual_score"] = (frame.loc[unknown, "actual_score"] + 53) % 101
    frame.loc[unknown, "outcome_yes"] = (
        frame.loc[unknown, "actual_score"] > frame.loc[unknown, "strike"]).astype(int)
    return frame


def replay_prefix(cut):
    """Refit on a truncated panel, with hidden source observations poisoned."""
    dyn = study.dyn
    original_bars, original_features = dyn.combined_bars, dyn.film.features

    def bars(extra):
        for record in original_bars(extra):
            record["volume"] = 10**10
            for candle in record["candles"]:
                if candle["ts"] > cut:
                    candle.update(bid=.01, ask=.03, c=.02, vol=10**9)
            yield record

    def features(title, entry, wiki, prod):
        def hidden(row, key):
            return (row and row["status"] == "ok" and
                    pd.Timestamp(row[key], tz="UTC").timestamp() + 86400 >= entry)

        if hidden(wiki, "cutoff_date"):
            wiki = dict(wiki, wiki_edits_30d=10**8, wiki_bytes_pre=10**9, trouble_nlp_count=999)
        if hidden(prod, "cutoff_t14"):
            prod = dict(prod, **dict.fromkeys(dyn.film.PRODUCTION, 999))
        return original_features(title, entry, wiki, prod)

    with patch.object(dyn, "combined_bars", bars), patch.object(dyn.film, "features", features):
        raw = dyn.load()
        prefix = change_unknown(raw[raw.entry_ts <= cut], cut)
        forecasts = pd.concat([study.forecast_day(h, day, history)
                               for h, day, history in study.histories(prefix)])
    return prefix, forecasts


def audit():
    panel = study.grid.load_rows()
    raw = study.dyn.load()
    scores, probs = study.build(panel, raw)
    if set(probs) != {study.BASE, study.CONTROL, *study.MODELS}:
        raise ValueError("Incomplete probability comparison")
    scans = panel.drop_duplicates(["event_id", "entry_ts"])
    for q in (.25, .50, .75):
        cut = int(scans.entry_ts.quantile(q, interpolation="higher"))
        prefix, forecasts = replay_prefix(cut)
        fields = raw.columns.drop(["actual_score", "outcome_yes"])
        pd.testing.assert_frame_equal(raw.loc[raw.entry_ts <= cut, fields].reset_index(drop=True),
                                      prefix[fields].reset_index(drop=True), check_exact=True)
        before = panel[panel.entry_ts <= cut]
        rebuilt = study.align(before, forecasts)
        pd.testing.assert_frame_equal(rebuilt, scores.loc[before.index, rebuilt.columns],
                                      rtol=0, atol=1e-10)
        # Deliberately retain future rows in calibration, unlike the truncated
        # model fit. Even a full-panel statistic would then change pre-cut scores.
        altered = change_unknown(panel, cut)
        later = altered.entry_ts > cut
        altered.loc[later, ["lp", "diff", "live_drift", "cal_drift", "hype"]] = -7.
        altered.loc[later, "mkt_mean"] = 1.
        rebuilt[study.CONTROL] = before.mkt_mean
        for name, expected in probs.items():
            changed = scores[name].copy()
            changed.loc[later] = 99.
            changed.loc[before.index] = rebuilt[name]
            actual = study.calibrate(altered, changed)
            np.testing.assert_allclose(actual[:len(before)], expected[:len(before)],
                                       atol=1e-10, rtol=0, err_msg=name)
        print(pd.Timestamp(cut, unit="s", tz="UTC"), len(before), "quotes,",
              int((before.label_ts >= cut).sum()), "unsettled rows,",
              before.horizon_days.nunique(), "horizons,", len(probs), "probability paths invariant",
              flush=True)


if __name__ == "__main__":
    audit()
