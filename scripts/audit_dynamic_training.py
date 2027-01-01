"""Offline prefix replay of the dynamic forecasts. No changes to stored data."""
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from scripts import dynamic_inputs as dyn, audit_paper_timing as paper


def replay_prefix(cut):
    """Poison later quotes, final volume, unreleased features and unsettled labels."""
    bars, features = dyn.combined_bars, dyn.film.features

    def changed_bars(extra):
        for record in bars(extra):
            record["volume"] = 10**10
            for bar in record["candles"]:
                if bar["ts"] > cut:
                    bar.update(bid=.01, ask=.03, vol=10**10, c=.02)
            yield record

    def changed_features(title, entry, wiki, production):
        if wiki and wiki["status"] == "ok" and pd.Timestamp(
                wiki["cutoff_date"], tz="UTC").timestamp() + 86400 >= entry:
            wiki = dict(wiki, wiki_edits_30d=10**8, wiki_bytes_pre=10**9, trouble_nlp_count=999)
        if production and production["status"] == "ok" and pd.Timestamp(
                production["cutoff_t14"], tz="UTC").timestamp() + 86400 >= entry:
            production = dict(production, **dict.fromkeys(dyn.film.PRODUCTION, 999))
        return features(title, entry, wiki, production)

    with patch.object(dyn, "combined_bars", changed_bars), patch.object(dyn.film, "features", changed_features):
        frame = dyn.load()
        frame = frame[frame.entry_ts <= cut].copy()
        unknown = frame.label_ts >= cut
        if not unknown.any():
            raise ValueError("No unsettled movies at this cutoff")
        frame.loc[unknown, "actual_score"] = 100 - frame.loc[unknown, "actual_score"]
        frame.loc[unknown, "outcome_yes"] = (frame.loc[unknown, "actual_score"] >
                                             frame.loc[unknown, "strike"]).astype(int)
        return dyn.predict(dyn.film_priors(frame))


def eligibility():
    """Rebuild both training and entry samples. Keep the same strategy parameters."""
    raw = dyn.load()
    conflicts = paper.conflicting_schedules()
    for label, rows in [
        ("No festival exclusion", raw.assign(is_festival_premiere=0)),
        ("Consistent schedules", raw[~raw.event_id.isin(conflicts)]),
    ]:
        frame = dyn.predict(dyn.film_priors(rows))
        offers = list(frame.itertuples(index=False))
        paper.verify_settlements(offers)
        data, scans = paper.stop_caps.prepare(paper.engine, offers)
        last = int(frame.label_ts.max()) // paper.DAY
        data.dates = [datetime.fromtimestamp(i*paper.DAY, timezone.utc).date().isoformat()
                      for i in range(data.day0, last+1)]
        for name, (_, _, stop) in paper.ACCOUNTS.items():
            paths, book = paper.account(data, scans, name)
            paper.reconcile(data, scans, paths, book, stop)
            print(label, frame.event_id.nunique(), name, paths["films"], paths["ending_equity"], flush=True)


def audit():
    full = dyn.predict(dyn.film_priors(dyn.load()))
    saved = paper.engine.grid.load_rows()
    pd.testing.assert_frame_equal(full.reset_index(drop=True), saved.reset_index(drop=True),
                                  check_dtype=False, rtol=0, atol=1e-10)
    scans = full.drop_duplicates(["entry_ts", "event_id"])
    for cut in scans.entry_ts.quantile([.25, .5, .75, 1], interpolation="higher"):
        expected = full[full.entry_ts <= cut]
        actual = replay_prefix(cut)
        # Outcomes were deliberately changed. Every decision field must agree.
        fields = full.columns.drop(["actual_score", "outcome_yes"])
        pd.testing.assert_frame_equal(expected[fields].reset_index(drop=True),
                                      actual[fields].reset_index(drop=True),
                                      rtol=0, atol=1e-10)
        print(pd.Timestamp(cut, unit="s", tz="UTC"), len(actual), "rows invariant", flush=True)


if __name__ == "__main__":
    audit()
    eligibility()
