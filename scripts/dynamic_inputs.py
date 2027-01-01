"""Daily T14 through T5 scanner inputs, rebuilt from the local venue export."""
import hashlib
import json
import math
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from rt_quant.models import phase6 as p6
if __package__:
    from . import fundamental_pit as film
else:
    import fundamental_pit as film

DATA = Path("data")
STORE = DATA/"pit_store"
DAYS = range(14, 4, -1)
ARCHIVE = DATA/"backfill/kalshi"
FESTIVALS = DATA/"backfill/festivals.json"
PRODUCTION = DATA/"backfill/production.json"
REVISIONS = DATA/"backfill/revisions.json"
SUPPLEMENT = [ARCHIVE/name for name in ("validated_markets.json","candles.jsonl","prime_candles.jsonl")]


def recovered(resolved, flags):
    """Only the daily experiment receives the new archive. Keep the paper cohort frozen."""
    extra = json.loads(SUPPLEMENT[0].read_text(encoding="utf8"))
    tags = json.loads(FESTIVALS.read_text(encoding="utf8"))
    for m in extra:
        if m["ticker"] in resolved:
            raise ValueError("Unexpected overlap in historical supplement")
        resolved[m["ticker"]] = m
    bars = {}
    for path in SUPPLEMENT[1:]:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                record = json.loads(line)
                ticker = record["ticker"]
                event = resolved[ticker]["event_ticker"]
                if event != record["event_ticker"] or ticker in bars:
                    raise ValueError(f"Duplicate or mismatched {ticker}")
                # Earlier documented premieres outside the old festival regex.
                # See BECKER.md for the two contemporary programme sources.
                previous = event in {"KXRTPRIMATE","KXRT-WHI","KXRT-ANI"}
                flags.setdefault("kalshi:"+event, 1 if previous else tags[event]["flag"])
                bars[ticker] = record
    if set(bars) != {m["ticker"] for m in extra} | {t for t,m in resolved.items()
                                                    if m["event_ticker"]=="KXRTPRIMATE"}:
        raise ValueError("Incomplete historical supplement")
    return bars


def combined_bars(extra):
    for r in p6._candles(DATA):
        if r["ticker"] in extra:
            if r["candles"]:
                raise ValueError("Refusing to replace observed candles")
            continue
        yield r
    yield from extra.values()


def drift(candles, entry):
    """13282a8 live scanner uses first and last valid prices from prior ten days."""
    points = []
    for c in candles:
        if not entry - 864000 <= c["ts"] <= entry:
            continue
        value = c.get("c")
        if value in (None, ""):
            if any(c.get(k) in (None, "") for k in ("bid","ask")):
                continue
            value = (float(c["bid"]) + float(c["ask"]))/2
        points.append((c["ts"], round(float(value), 4)))
    points.sort()
    return round(points[-1][1]-points[0][1], 4) if len(points) >= 2 else 0.


def load():
    with (DATA/"kalshi_rt_markets.json").open(encoding="utf-8-sig") as f:
        resolved = {m["ticker"]: m for m in json.load(f)
                    if m.get("settlement_ts") and m.get("result") in ("yes","no")}
    movies = duckdb.read_parquet(str(STORE/"movies.parquet")).df()
    flags = movies.set_index("movie_id").is_festival_premiere.to_dict()
    extra = recovered(resolved, flags)
    labels = {}
    for m in resolved.values():
        event = m["event_ticker"]
        labels[event] = max(labels.get(event, 0), math.ceil(p6._ts(m["settlement_ts"])))
    rows, candles = [], {}
    for r in combined_bars(extra):
        m = resolved.get(r["ticker"])
        if not m or not r["candles"] or m.get("expiration_value") in (None, "") or r.get("strike_type") != "greater":
            continue
        if re.search(r"\bseason\s+\d+|^(the acolyte|duster) rotten tomatoes",r["title"],re.I):
            continue
        e = r["event_ticker"]
        mid = "kalshi:" + e
        close = int(p6._ts(r["close_time"]))
        score = float(m["expiration_value"])
        strike = float(r["floor_strike"])
        y = int(m["result"] == "yes")
        if y != int(score > strike) or e != m["event_ticker"]:
            raise ValueError("Inconsistent outcome")
        candles[r["ticker"]] = r["candles"] or []
        for h in DAYS:
            entry = close - h*86400
            c = max((c for c in candles[r["ticker"]] if entry-86400 <= c["ts"] <= entry),
                    key=lambda c: c["ts"], default=None)
            if not c or any(c.get(k) in ("", None) for k in ("bid","ask")):
                continue
            bid, ask = float(c["bid"]), float(c["ask"])
            if not 0 < bid <= ask < 1 or labels[e] <= entry:
                continue
            rows.append(dict(venue="kalshi", event_id=e, movie_id=mid,
                title=p6.normalize_movie_title(r["title"]), ticker=r["ticker"], strike=strike,
                horizon_days=h, snapshot_ts=int(c["ts"]), close_ts=close,
                mid_price=round((bid+ask)/2, 4), yes_bid=bid, yes_ask=ask,
                spread=round(ask-bid, 6), volume=float(c.get("vol") or 0),
                outcome_yes=y, actual_score=score, entry_ts=entry, label_ts=labels[e],
                is_festival_premiere=flags.get(mid), opened=p6._ts(m["open_time"])))
    frame = pd.DataFrame(rows)
    # KXRT-INS-75 closed a day before the rest. Do not mix mismatched
    # countdowns in the same ladder. Only use the common closing date.
    frame = frame[frame.ticker != "KXRT-INS-75"].copy()
    frame["entry_ts"] = frame.groupby(["event_id","horizon_days"]).entry_ts.transform("min")
    frame = frame[(frame.snapshot_ts <= frame.entry_ts) & (frame.opened <= frame.snapshot_ts)].copy()
    frame["live_drift"] = [drift(candles[r.ticker], r.entry_ts) if .05 <= r.mid_price <= .95 else 0.
                           for r in frame.itertuples()]
    return frame


def film_priors(frame):
    """Fit each horizon separately, never borrowing later movie snapshots."""
    wiki = duckdb.read_parquet(str(STORE/"wiki_revisions_pit.parquet")).df().set_index("movie_id")
    prod = duckdb.read_parquet(str(DATA/"phase2b/wiki_t14_production.parquet")).df().set_index("movie_id")
    wiki, prod = wiki.to_dict("index"), prod.to_dict("index")
    for movie, record in json.loads(REVISIONS.read_text(encoding="utf8")).items():
        wiki.setdefault(movie, record)
    for movie, record in json.loads(PRODUCTION.read_text(encoding="utf8")).items():
        prod.setdefault(movie, record)
    output = []
    for h, day in frame.groupby("horizon_days"):
        features = []
        # An unstable time-only sort reorders tied training examples when
        # later movies are appended. CatBoost is sensitive to example order.
        day = day.sort_values(["entry_ts", "event_id", "strike"])
        for r in day.drop_duplicates("event_id").itertuples():
            features.append(dict(**film.features(r.title, r.entry_ts, wiki.get(r.movie_id), prod.get(r.movie_id)),
                entry_ts=r.entry_ts, event_id=r.event_id, label_ts=r.label_ts,
                final_rt_score=r.actual_score, source="kalshi",
                release_date=str(pd.Timestamp(r.entry_ts, unit="s").date())))
        history = pd.DataFrame(features).set_index("event_id")
        models, n, latest = None, 0, 0
        pure = day[day.is_festival_premiere == 0]
        for e, g in pure.groupby("event_id", sort=False):
            row = history.loc[e]
            train = film.eligible(history, row.entry_ts)
            if len(train) >= 10 and (not models or len(train)-n >= 6):
                models = film.fit(train, film.FEATURES)
                n, latest = len(train), int(train.label_ts.max())
            prior = film.forecast(models, row, g)
            output.append(g.assign(film_mean=prior["score"], film_train_ts=latest,
                                   film_train_n=n, production_ts=int(row.production_ts),
                                   wiki_ts=int(row.wiki_ts)))
    return pd.concat(output, ignore_index=True)


def legacy_fit(cal, entry):
    past = cal[cal.label_ts < entry]
    if len(past) < 25 or past.outcome_yes.nunique() < 2:
        return np.array([-.15, 1., 0., 0., 0.]), 0
    theta = p6.fit_market_anchored_logit(
        past[["lp","diff","hype","cal_drift"]].to_numpy(), past.outcome_yes.to_numpy(), lam_feats=14.)
    theta[1] = np.clip(theta[1], .85, 1.90)
    return theta, int(past.label_ts.max())


def predict(frame):
    frame = frame.sort_values(["entry_ts","event_id","strike"]).copy()
    if frame.duplicated(["ticker","horizon_days"]).any() or not (frame.snapshot_ts <= frame.entry_ts).all():
        raise ValueError("Repeated, undated or late quote")
    if not (frame.entry_ts < frame.label_ts).all():
        raise ValueError("Invalid settlement time")
    t14 = frame[frame.horizon_days == 14].set_index("ticker")
    if (frame.ticker.map(t14.entry_ts) > frame.entry_ts).any():
        raise ValueError("Lookahead in T14 drift")
    frame["cal_drift"] = (frame.mid_price-frame.ticker.map(t14.mid_price)).fillna(0.)
    frame["lp"] = frame.mid_price.clip(.01,.99).map(p6.logit)
    frame["hype"] = 0.
    groups = ["entry_ts","event_id"]
    means = {key: p6.market_ladder_to_beta(list(zip(g.strike, g.mid_price))).mean_score
             for key, g in frame.groupby(groups)}
    frame["mkt_mean"] = [means[key] for key in zip(frame.entry_ts, frame.event_id)]
    frame["diff"] = (frame.film_mean-frame.mkt_mean)/25
    rounded = frame.mkt_mean.round(2)
    frame["implied_shift_pts"] = (rounded-rounded.groupby(frame.event_id).transform("first")).round(2)
    frame["embargo_proxy_ok"] = frame.implied_shift_pts.abs() < 8
    frame["rt_verified"] = False
    cal = frame[frame.horizon_days == 7]
    histories = {h: [] for h in p6.HORIZONS}
    out = []
    for (entry, event), g in frame.groupby(groups, sort=True):
        if g.horizon_days.nunique()!=1 or g.label_ts.nunique()!=1 or g.actual_score.nunique()!=1:
            raise ValueError("Inconsistent event scan")
        first = g.iloc[0]
        h = min(p6.HORIZONS, key=lambda x: abs(x-first.horizon_days))
        fitted = p6.fit(histories[h], entry)
        m2, m3, x, prior, design = p6.score(fitted, first.title, list(zip(g.strike, g.mid_price)))
        if h == first.horizon_days:
            histories[h].append(p6.Observation(int(first.label_ts), x, float(first.actual_score),
                                              design, g.outcome_yes.to_numpy()))
        theta, last = legacy_fit(cal, entry)
        z = theta[0] + g[["lp","diff","hype","live_drift"]].to_numpy() @ theta[1:]
        s3 = np.clip([p6.sigmoid(v) for v in z], .005, .995)
        out.append(g.assign(p_m2=m2, p_m3=m3, p_s3=s3, forecast_mean=prior, nearest_horizon=h,
                            training_events=fitted[4], max_train_ts=fitted[5], s3_train_ts=last))
    result = pd.concat(out, ignore_index=True)
    for key in ["max_train_ts", "s3_train_ts","film_train_ts","production_ts","wiki_ts"]:
        if not (result[key] < result.entry_ts).all():
            raise ValueError("Missing or late "+key)
    return result


def run():
    raw = load()
    frame = predict(film_priors(raw))
    target = STORE/"dynamic_pure.parquet"
    with duckdb.connect() as con:
        con.from_df(frame).write_parquet(str(target))
    scans = frame.drop_duplicates(["event_id","entry_ts"])
    files = [*SUPPLEMENT,FESTIVALS,PRODUCTION,REVISIONS,DATA/"kalshi_rt_markets.json", DATA/"kalshi_rt_candles.jsonl", DATA/"phase6_extra_candles.jsonl",
             DATA/"phase2b/wiki_t14_production.parquet", STORE/"movies.parquet", STORE/"wiki_revisions_pit.parquet",
             Path("scripts/dynamic_inputs.py"), Path("scripts/fundamental_pit.py"),
             *sorted(Path("src/rt_quant/models").glob("*.py")),
             Path("src/rt_quant/ingestion/tmdb.py"), Path("src/rt_quant/backtest/metrics.py")]
    hashes = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report = dict(hashes=hashes, run_id=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16],
        parquet_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), rows=len(frame),
        events=frame.event_id.nunique(), scans=len(scans), verified_rt_scans=0,
        all_events=raw.event_id.nunique(), proxy_pass=int(scans.embargo_proxy_ok.sum()),
        quoted_events=sorted(raw.event_id.unique()),
        quote_age_hours=((frame.entry_ts-frame.snapshot_ts)/3600).describe().to_dict(),
        days={int(h):dict(scans=len(g), production=int((g.production_ts>0).sum()),
                           cold=int((g.film_train_n==0).sum()), proxy_pass=int(g.embargo_proxy_ok.sum()))
              for h,g in scans.groupby("horizon_days")},
        limitations=[
            "Recovered films use dated production and edit revisions relative to close. Retrospective festival markers are used only for universe selection. KXRT-INS-75 closed on a different date and is excluded.",
            "Daily scans relative to historical close assume the schedule was known and stable. Missing days are skipped. Candle quotes up to 24 hours old do not establish executable depth.",
            "No verified as-of RT review counts. Festival metadata is retrospective. The proxy measures shifts from the first observed in-window ladder. Changing strike availability can move that mean. Strict verification would admit zero.",
            "p_s3 approximates 13282a8 with as-of 60/40 CatBoost and Ridge, no unverifiable hype or backfilled V2 inputs. The T7 calibrator uses T14-to-T7 drift in training and rolling ten-day drift for scoring, following the historical scanner.",
            "p_m2 and p_m3 use the nearest Phase 6 horizon. All fits require venue settlement strictly before decision time."])
    (DATA/"dynamic_inputs.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(report["run_id"], report["events"], report["scans"], report["rows"])


if __name__ == "__main__":
    run()

