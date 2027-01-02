"""Read-only prefix audit. Run python -m scripts.rt_early_audit from the repo root."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import rt_early_study as study
from .rt_ml_prefix import change_unknown

ml = study.ml


def _hidden_features(original):
    """Poison later Wiki windows, even for a movie already trading."""
    def changed(title, entry, revision=None, production=None):
        def hidden(record, field):
            return (record and record["status"] == "ok" and
                    pd.Timestamp(record[field], tz="UTC").timestamp() + 86400 >= entry)

        if hidden(revision, "cutoff_date"):
            revision = dict(revision, wiki_edits_30d=10**7, wiki_bytes_pre=10**8, trouble_nlp_count=999)
        if hidden(production, "cutoff_t14"):
            production = dict(production, **dict.fromkeys(ml.film.PRODUCTION, 999))
        return original(title, entry, revision, production)
    return changed


def _raw_prefix(raw, cut):
    bars = ml.dyn.combined_bars

    def altered(extra):
        for record in bars(extra):
            record["volume"] = 10**10
            for candle in record["candles"]:
                if candle["ts"] > cut:
                    candle.update(bid=.01, ask=.03, c=.02, vol=10**9)
            yield record

    with patch.object(ml.dyn, "combined_bars", altered):
        rebuilt = ml.dyn.load()
    prefix = rebuilt.loc[rebuilt.entry_ts <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(raw.loc[raw.entry_ts <= cut].reset_index(drop=True),
                                  prefix, check_exact=True)
    return change_unknown(prefix, cut)


def compare_prefix(panel, scores, probs, cut, observed, actual):
    """Check the two stages separately, including a deliberately altered T−7 panel."""
    if not panel.entry_ts.is_monotonic_increasing:
        raise ValueError("Audit requires the same chronological order")
    if set(scores.columns) != set(probs) or set(actual) != set(probs):
        raise ValueError("Missing model path")
    future = panel.entry_ts > cut
    n = int((~future).sum())
    pd.testing.assert_frame_equal(scores.iloc[:n], observed, rtol=0, atol=1e-10)
    poisoned = change_unknown(panel, cut)
    poisoned.loc[future, ["lp","diff","live_drift","cal_drift","hype"]] = -7.
    poisoned.loc[future, "mkt_mean"] = 1.
    for name, values in probs.items():
        expected = np.asarray(values)[:n]
        np.testing.assert_allclose(actual[name], expected, rtol=0, atol=1e-10, err_msg=name)
        changed = scores[name].copy()
        changed.loc[future] = 99.
        checked = ml.calibrate(poisoned, changed)
        np.testing.assert_allclose(checked[:n], expected, rtol=0, atol=1e-10, err_msg=name)


def compare_aligned(aligned, before, observed, actual):
    """Recompute every alignment on a history ending at the cutoff."""
    replay = study.calibration_check(before, observed, actual)
    if not aligned or set(aligned) != set(replay):
        raise ValueError("Missing calibration path")
    for name, path in aligned.items():
        np.testing.assert_allclose(replay[name], path[:len(before)],
                                   rtol=0, atol=1e-10, err_msg=name)


def audit():
    ml.verify_inputs()
    panel = ml.grid.load_rows().reset_index(drop=True)
    raw = ml.dyn.load()
    archive = study.inputs.load(raw)
    scores, probs, info = study.build(panel, raw, archive)
    if info["matched_pool"] != info["pool"]:
        raise ValueError("Coverage differs between training groups")
    print("Full replay:", info, list(probs), flush=True)
    aligned = study.calibration_check(panel, scores, probs)
    print("Additional calibration paths:", list(aligned), flush=True)
    scans = panel.drop_duplicates(["event_id","entry_ts"])
    for quantile in (.25, .50, .75):
        cut = int(scans.entry_ts.quantile(quantile, interpolation="higher"))
        prefix = _raw_prefix(raw, cut)
        before = change_unknown(panel[panel.entry_ts <= cut].reset_index(drop=True), cut)
        # Drop all later movies from the feature cache. This also catches transformations
        # fitted to the whole archive before the chronological training loop.
        snapshots = {mid:archive[mid] for mid in prefix.movie_id.unique()}
        with patch.object(ml.film, "features", _hidden_features(ml.film.features)):
            observed, actual, _ = study.build(before, prefix, snapshots)
        compare_prefix(panel, scores, probs, cut, observed, actual)
        compare_aligned(aligned, before, observed, actual)
        print(pd.Timestamp(cut, unit="s", tz="UTC"), len(before), "quotes,",
              int((before.horizon_days == 14).sum()), "T14 quotes,",
              int((before.label_ts >= cut).sum()), "unsettled rows,",
              len(actual), "original and", len(aligned), "aligned paths invariant", flush=True)


if __name__ == "__main__":
    audit()
