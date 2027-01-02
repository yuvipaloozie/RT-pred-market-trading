"""Point-in-time S3 film priors and daily feature history for the window study."""
import json

import duckdb
import pandas as pd

from . import dynamic_inputs as dyn, fundamental_pit as film, rt_early_inputs as early


KEY = ["event_id", "horizon_days"]
FAMILIES = {
    "wiki": ["wiki", "edits", "bytes", "trouble", "wiki_ts"],
    "production": ["production", *film.PRODUCTION, "production_ts", "production_rev_ts"],
}


def _original():
    def read(path, supplement):
        rows = duckdb.read_parquet(str(path)).df().set_index("movie_id").to_dict("index")
        for mid, record in json.loads(supplement.read_bytes()).items():
            rows.setdefault(mid, record)
        return rows
    return (read(dyn.STORE / "wiki_revisions_pit.parquet", dyn.REVISIONS),
            read(dyn.DATA / "phase2b/wiki_t14_production.parquet", dyn.PRODUCTION))


def load_archive(scans):
    """Validate identities and revision clocks once. Availability is scan-specific."""
    # early.load expects the *first* supplied timestamp to follow both cutoffs.
    # Use close for identity validation only. _features gates every actual read.
    return early.load(scans.assign(entry_ts=scans.close_ts), allow_partial=True)


def _features(scan, wiki, prod, archive):
    mid, entry = scan.movie_id, scan.entry_ts
    fields = film.features(scan.title, entry, wiki.get(mid), prod.get(mid))
    for family in FAMILIES:
        fields[family + "_source"] = "original" if fields[family] else "none"
    for h in early.VINTAGES:
        record = archive.get(mid, {}).get(str(h))
        if not record or record["cutoff_ts"] >= entry:
            continue
        if record["movie_id"] != mid or record["status"] != "ok":
            raise ValueError("Invalid early feature source")
        early._clock(record, h, entry)
        fresh = film.features(scan.title, entry, record, record)
        for family, columns in FAMILIES.items():
            clock = family + "_ts"
            if fresh[clock] > fields[clock]:
                fields.update({c: fresh[c] for c in columns})
                fields[family + "_source"] = "T" + str(h)
        break  # The first eligible validated snapshot contains both families.
    return fields


def feature_rows(raw, archive=None, *, consolidated=True, original_only=False):
    """One as-of row per film and day, including days with no usable quotes."""
    scans = raw.sort_values(["entry_ts", "event_id"]).drop_duplicates(KEY)
    if not scans.horizon_days.isin(range(31)).all():
        raise ValueError("Expected T-30 through T-0")
    wiki, prod = _original()
    if archive is None and not original_only:
        archive = load_archive(scans)
    rows = []
    for scan in scans.itertuples():
        use = not original_only and (consolidated or scan.horizon_days > 14)
        features = _features(scan, wiki, prod, archive if use else {})
        rows.append(dict(event_id=scan.event_id, movie_id=scan.movie_id,
                         horizon_days=scan.horizon_days, entry_ts=scan.entry_ts, **features))
    return pd.DataFrame(rows)


def film_priors(raw, archive=None, *, consolidated=False, original_only=False):
    """Follow the existing fit schedule independently for each quoted horizon.

    The default preserves T−14 through T−5. Consolidated mode also uses eligible
    backfills on those days. Original-only mode disables all early backfills.
    """
    if (not raw.horizon_days.isin(range(5, 31)).all()
            or not ((raw.snapshot_ts <= raw.entry_ts) & (raw.entry_ts < raw.label_ts)).all()
            or raw.duplicated(["ticker", "horizon_days"]).any()):
        raise ValueError("Invalid training or quote clock")
    scans = feature_rows(raw, archive, consolidated=consolidated, original_only=original_only)
    labels = raw.groupby(KEY).agg(entry=("entry_ts", "max"), label_ts=("label_ts", "max"),
                                  final_rt_score=("actual_score", "first"))
    history = scans.join(labels, on=KEY)
    if not ((history.entry_ts == history.entry) & (history.wiki_ts < history.entry_ts)
            & (history.production_ts < history.entry_ts)).all():
        raise ValueError("Inconsistent scan clock")
    history["source"] = "kalshi"
    history["release_date"] = pd.to_datetime(history.entry_ts, unit="s").dt.strftime("%Y-%m-%d")
    history = history.set_index(KEY)
    output = []
    for h, day in raw.groupby("horizon_days"):
        # Historical festival films may train the model only after settlement.
        pool = history.xs(h, level="horizon_days")
        trade = day[day.is_festival_premiere == 0].sort_values(["entry_ts", "event_id", "strike"])
        model, n, latest = None, 0, 0
        for event, quotes in trade.groupby("event_id", sort=False):
            row = pool.loc[event]
            train = film.eligible(pool, row.entry_ts)
            if len(train) >= 10 and len(train) >= n + 6:
                columns = [*film.FEATURES, "final_rt_score", "source", "release_date"]
                model = film.fit(train[columns], film.FEATURES)
                n, latest = len(train), int(train.label_ts.max())
            if latest >= row.entry_ts:
                raise ValueError("Unsettled training label")
            score = film.forecast(model, row[film.FEATURES], quotes[["ticker", "strike"]])["score"]
            output.append(quotes.assign(film_mean=score, film_train_ts=latest, film_train_n=n,
                                        wiki_ts=int(row.wiki_ts), production_ts=int(row.production_ts)))
    return pd.concat(output, ignore_index=True)
