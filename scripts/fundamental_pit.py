"""Film-only prior. Execute from repository root with PYTHONPATH=src.

Venue title is assumed stable from listing. Model inputs exclude prices, strike
levels, final volume, review trajectories and undated credits. A Wiki record is
available only after the entire revision window has closed. Dated pageview
totals lack publication timestamps and are excluded. Only the explicitly
separate lag365 sensitivity uses auxiliary labels with assumed availability.
"""
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from rt_quant.models.distributional_gbdt import combine_beta_mixture
from rt_quant.models.gradient_boosted_priors import CatBoostDistributionalPrior
from rt_quant.models.prior import RegimeADistributionalPrior, beta_from_mean_std

DATA = Path("data")
STORE = DATA / "pit_store"
TITLE = ["length", "words", "sequel", "colon", "the", "sin_month", "cos_month"]
PRODUCTION = [
    "t14_wiki_bytes", "t14_prod_section_bytes", "t14_delay_count", "t14_moved_up",
    "t14_has_reshoots", "t14_has_churn", "t14_has_strike_impact", "t14_prod_trouble_score",
    "t14_is_literary_adapt", "t14_is_stage_adapt", "t14_is_biopic_true",
    "t14_is_comic_game_ip", "t14_has_prestige_pedigree", "t14_source_prestige_score",
]
BASE = TITLE + ["production"] + PRODUCTION
FEATURES = BASE + ["wiki", "edits", "bytes", "trouble"]


def features(title, entry, revision=None, production=None):
    # Month at the decision time, never a future actual release date.
    angle = datetime.fromtimestamp(entry, timezone.utc).month * math.pi / 6
    words = title.lower().split()
    row = dict(length=len(title), words=len(words), colon=int(":" in title),
               sequel=int(any(re.fullmatch(r"[2-9]|ii|iii|iv|part", w) for w in words)),
               the=int("the" in words), sin_month=math.sin(angle), cos_month=math.cos(angle),
               wiki=0, edits=0., bytes=0., trouble=0., wiki_ts=0)
    if revision and revision["status"] == "ok" and pd.notna(revision["latest_rev_ts"]):
        end = int(pd.Timestamp(revision["cutoff_date"], tz="UTC").timestamp()) + 86400
        latest = pd.Timestamp(revision["latest_rev_ts"]).timestamp()
        if latest < end < entry:
            row.update(wiki=1, edits=math.log1p(revision["wiki_edits_30d"]),
                       bytes=math.log1p(revision["wiki_bytes_pre"]),
                       trouble=float(revision["trouble_nlp_count"]), wiki_ts=end)
    row.update(dict.fromkeys(PRODUCTION, 0.))
    row.update(production=0, production_ts=0, production_rev_ts=0)
    if production and production["status"] == "ok" and pd.notna(production["t14_rev_ts"]):
        # The stored revision was chosen at day-end. Revisions from a
        # partially observed cutoff day cannot safely reconstruct that choice.
        end = int(pd.Timestamp(production["cutoff_t14"], tz="UTC").timestamp()) + 86400
        latest = pd.Timestamp(production["t14_rev_ts"]).timestamp()
        if latest < end < entry:
            row.update(production=1, production_ts=end, production_rev_ts=math.ceil(latest))
            for field in PRODUCTION:
                value = float(production[field])
                row[field] = math.log1p(value) if field.endswith("_bytes") else value
    return row


def fit(train, fields):
    cat = CatBoostDistributionalPrior(feature_cols=fields, cat_cols=[], iterations=220, depth=5,
                                     cohort_weighting=True)
    if cat.feature_cols != list(fields) or cat.cat_cols:
        raise ValueError("CatBoost must use only the explicit numeric feature list")
    cat.model.set_params(thread_count=2)
    cat.fit(train)
    ridge = RegimeADistributionalPrior(feature_cols=fields, ridge_alpha=30., scale_alpha=50.).fit(train)
    return cat, ridge


def forecast(models, row, quotes):
    if models is None:
        dist = beta_from_mean_std(60., 22.)
    else:
        dist = combine_beta_mixture([m.predict_dist(row) for m in models], weights=(.60, .40))
    return dict(score=float(dist.mean_score),
                p_yes={r.ticker: float(dist.survival(r.strike)) for r in quotes.itertuples()})


def eligible(history, entry):
    return history[(history.label_ts < entry) & (history.entry_ts < entry)]


def run():
    read = lambda name: duckdb.read_parquet(str(STORE / (name + ".parquet"))).df()
    wiki = read("wiki_revisions_pit").set_index("movie_id").to_dict("index")
    with (DATA/"kalshi_rt_markets.json").open(encoding="utf-8-sig") as f:
        opened = {m["ticker"]: int(pd.Timestamp(m["open_time"]).timestamp()) for m in json.load(f)}
    production = duckdb.read_parquet(str(DATA/"phase2b/wiki_t14_production.parquet")).df()
    production = production.set_index("movie_id").to_dict("index")
    raw = read("movies")
    aux = raw[~raw.movie_id.str.startswith("kalshi:")].dropna(subset=["final_rt_score","release_date"])
    aux = aux.drop_duplicates(["title", "release_date"])
    # Assume a one-year delay only for the sensitivity. Align its calendar
    # features to a pre-release decision date with only completed production revisions.
    auxiliary = []
    for m in aux.itertuples():
        release = int(pd.Timestamp(m.release_date, tz="UTC").timestamp())
        auxiliary.append(dict(**features(m.title, release-7*86400, production=production.get(m.movie_id)), entry_ts=release-7*86400,
                              label_ts=release+365*86400, final_rt_score=m.final_rt_score,
                              release_date=str(m.release_date)[:10], source="auxiliary"))
    auxiliary = pd.DataFrame(auxiliary)
    out = []
    sensitivity = {}
    for h in (14, 10, 7, 5):
        pure = read(f"phase6_{h}_pure")
        all_rows = read(f"phase6_{h}_all")
        if not (all_rows.snapshot_ts <= all_rows.entry_ts).all():
            raise ValueError("Future quote")
        films = []
        for r in all_rows.sort_values("entry_ts").drop_duplicates("event_id").itertuples():
            if opened[r.ticker] > r.entry_ts or r.entry_ts >= r.label_ts:
                raise ValueError(f"Invalid decision time for {r.ticker}")
            films.append(dict(**features(r.title, r.entry_ts, wiki.get(r.movie_id), production.get(r.movie_id)),
                              event_id=r.event_id, entry_ts=r.entry_ts, label_ts=r.label_ts,
                              final_rt_score=r.actual_score, source="kalshi",
                              release_date=str(pd.Timestamp(r.entry_ts, unit="s").date())))
        films = pd.DataFrame(films).set_index("event_id")
        last_fit = -1
        models = None
        for event, quotes in pure.sort_values("entry_ts").groupby("event_id", sort=False):
            row = films.loc[event]
            entry = int(row.entry_ts)
            if not (quotes.entry_ts == entry).all() or not (quotes.snapshot_ts <= entry).all():
                raise ValueError("Inconsistent snapshot")
            train = eligible(films, entry)
            if len(train) >= 10 and (models is None or len(train)-last_fit >= 6):
                models = fit(train, FEATURES)
                last_fit = len(train)
                latest = int(train.label_ts.max())
            # The same frozen auxiliary model serves all horizons in a quarter.
            quarter = pd.Timestamp(entry, unit="s").to_period("Q").start_time
            if quarter not in sensitivity:
                cutoff = int(quarter.tz_localize("UTC").timestamp())
                sample = eligible(auxiliary, cutoff)
                sensitivity[quarter] = fit(sample, BASE), len(sample), int(sample.label_ts.max()), int(sample.production.sum())
            alt, n, ts, covered = sensitivity[quarter]
            out.append(dict(event_id=event, horizon=h, entry_ts=entry,
                            **forecast(models, row, quotes),
                            model="cold_start" if models is None else "cat60_ridge40",
                            training_events=max(0, last_fit), max_train_ts=latest if models else 0,
                            feature_cutoff_ts=entry, coverage=dict(wiki=bool(row.wiki),
                            production=bool(row.production), production_cutoff_ts=int(row.production_ts),
                            production_rev_ts=int(row.production_rev_ts),
                            wiki_cutoff_ts=int(row.wiki_ts), title=True, pageviews=False),
                            lag365=dict(model="lag365", production_training_events=covered, **forecast(alt, row, quotes), training_events=n,
                                        max_train_ts=ts, label_assumption="release + 365 days, unverified")))
        print(h, len(out), flush=True)
    target = DATA/"fundamental_pit.json"
    target.write_text(json.dumps(out, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
