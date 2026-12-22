"""Recover the frozen CatBoost/Ridge survival curves and audit paired A2 forecasts."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if __package__:
    from . import dynamic_inputs as dyn
else:
    import dynamic_inputs as dyn

DATA = Path("data")
SOURCE = DATA/"pit_store/dynamic_pure.parquet"
TARGET = DATA/"pit_store/overlay_forecasts.parquet"
KEYS = ["event_id","entry_ts","ticker"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover(frame):
    """Collect survival values from the original fit as it emits score means."""
    forecast = dyn.film.forecast
    records = []

    def capture(models, row, quotes):
        result = forecast(models, row, quotes)
        for r in quotes.itertuples():
            records.append((r.event_id, r.entry_ts, r.ticker, result["p_yes"][r.ticker]))
        return result

    # Scoped only to the isolated reconstruction. No change to fitting or selection.
    with patch.object(dyn.film, "forecast", capture):
        refit = dyn.film_priors(dyn.load())
    check = ["film_mean","film_train_ts","film_train_n","production_ts","wiki_ts"]
    pd.testing.assert_frame_equal(frame.set_index(KEYS)[check].sort_index(),
                                  refit.set_index(KEYS)[check].sort_index(), check_exact=True)
    curves = pd.DataFrame(records, columns=KEYS+["p_film_yes"])
    return frame.merge(curves, on=KEYS, validate="one_to_one", how="left")


def ablate(frame):
    """Remove the residual between film and market means in training and scoring."""
    cal = frame[frame.horizon_days == 7].assign(diff=0.)
    parts = []
    for entry, group in frame.groupby("entry_ts"):
        past = cal[cal.label_ts < entry]
        theta, last = dyn.legacy_fit(cal, entry)
        if not (group.s3_train_ts == last).all() or last >= entry:
            raise ValueError("Calibration clock mismatch")
        z = theta[0] + group[["lp","diff","hype","live_drift"]].assign(diff=0.).to_numpy() @ theta[1:]
        prob = np.clip([dyn.p6.sigmoid(v) for v in z], .005, .995)
        parts.append(group.assign(p_s3_no_film=prob, film_cold=group.film_train_n==0,
            s3_cold=last==0, s3_train_n=len(past) if last else 0,
            s3_train_events=past.event_id.nunique() if last else 0))
    return pd.concat(parts, ignore_index=True)


def build():
    study = json.loads((DATA/"dynamic.json").read_text(encoding="utf8"))
    if digest(SOURCE) != study["hashes"][SOURCE.as_posix()]:
        raise ValueError("Stale dynamic input")
    frame = ablate(recover(duckdb.read_parquet(str(SOURCE)).df()))
    selected = pd.DataFrame(study["trades"]["A2"])[KEYS]
    frame["a2_selected"] = frame.set_index(KEYS).index.isin(selected.set_index(KEYS).index)
    if frame.a2_selected.sum() != len(selected) or frame.p_film_yes.isna().any():
        raise ValueError("Incomplete forecast coverage")
    if (frame.film_train_ts >= frame.entry_ts).any() or (frame.s3_train_ts >= frame.entry_ts).any():
        raise ValueError("Late labels")
    with duckdb.connect() as con:
        con.from_df(frame).write_parquet(str(TARGET))
    return study, frame


def quality(frame):
    """Equal weight per event even if A2 entered two strikes."""
    out = dict(films=frame.event_id.nunique(), contracts=len(frame), models={})
    if not len(frame):
        return out
    y = frame.outcome_yes.to_numpy()
    w = 1/frame.groupby("event_id").ticker.transform("size").to_numpy()
    names = {"market":"mid_price", "s3":"p_s3", "s3_no_film":"p_s3_no_film",
             "film":"p_film_yes", "m2":"p_m2", "m3":"p_m3"}
    for key, column in names.items():
        p = frame[column].to_numpy()
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Invalid probability")
        q = np.clip(p, 1e-12, 1-1e-12)
        bins = []
        for i in range(5):
            mask = np.minimum((5*p).astype(int), 4) == i
            if mask.any():
                bins.append(dict(low=i/5, high=(i+1)/5, contracts=int(mask.sum()),
                    films=frame.loc[mask,"event_id"].nunique(),
                    predicted=float(np.average(p[mask], weights=w[mask])),
                    observed=float(np.average(y[mask], weights=w[mask]))))
        mean = {"market":"mkt_mean", "film":"film_mean"}.get(key)
        out["models"][key] = dict(
            brier=float(np.average((p-y)**2, weights=w)),
            log_loss=float(np.average(-y*np.log(q)-(1-y)*np.log1p(-q), weights=w)),
            auc=float(roc_auc_score(y,p,sample_weight=w)) if len(set(y)) > 1 else None,
            mae=float(np.average(abs(frame[mean]-frame.actual_score), weights=w)) if mean else None,
            bias=float(np.average(p-y, weights=w)), reliability=bins)
    return out


def audit(frame):
    def dates(values):
        dates = pd.to_datetime(values[values>0], unit="s", utc=True)
        return [dates.min().isoformat(), dates.max().isoformat()] if len(dates) else None

    def stats(g):
        one = g.drop_duplicates("event_id")
        trained = one[~one.film_cold]
        calibrated = one[~one.s3_cold]
        return dict(films=len(one), contracts=len(g), entry_dates=dates(g.entry_ts),
                    settlement_dates=dates(g.label_ts), film_cold=int(one.film_cold.sum()),
                    s3_cold=int(one.s3_cold.sum()), film_cutoffs=dates(one.film_train_ts),
                    s3_cutoffs=dates(one.s3_train_ts),
                    film_training_events=counts(trained.film_train_n),
                    calibration_contracts=counts(calibrated.s3_train_n),
                    calibration_events=counts(calibrated.s3_train_events),
                    production=int((one.production_ts>0).sum()), wiki=int((one.wiki_ts>0).sum()))

    def counts(x):
        return dict(min=int(x.min()), median=float(x.median()), max=int(x.max())) if len(x) else None

    fixed = frame[frame.a2_selected]
    if fixed.groupby("event_id").entry_ts.nunique().max() != 1:
        raise ValueError("A2 includes multiple entries for one film")
    return dict(universe=frame.event_id.nunique(), selected=stats(fixed),
                by_horizon={str(h):stats(g) for h,g in fixed.groupby("horizon_days")},
                matching_means=len(frame), calibration_pool_events=frame[frame.horizon_days==7].event_id.nunique(),
                calibration_pool_contracts=int((frame.horizon_days==7).sum()))


def publish(study, frame):
    selected = frame[frame.a2_selected]
    hashes = {p.as_posix():digest(p) for p in (SOURCE, DATA/"dynamic.json", Path("scripts/overlay_forecasts.py"))}
    rid = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    result = dict(run_id=rid, dynamic_run=study["run_id"], hashes=hashes, parquet_sha256=digest(TARGET),
                  audit=audit(frame), all=quality(selected), warm=quality(selected[~selected.film_cold]),
                  cold=quality(selected[selected.film_cold]),
                  both_warm=quality(selected[~selected.film_cold & ~selected.s3_cold]),
                  method="First eligible A2 orders only. Each film has unit weight split across strikes. "
                  "YES outcomes, natural logs, bias equals prediction minus outcome. Score MAE only for "
                  "the direct film and market means. Statistical dependence remains within films and weeks. "
                  "Warm means the film model was fit. Both warm also requires a fitted S3 calibration.",
                  training="Expanding windows, no random split. Film fits use all eligible settled labels at "
                  "the same horizon, starting at ten films and refreshing after six additional settlements. "
                  "Cold film fallback uses Beta moments 60 and 22. S3 fits all prior settled nonfestival T7 "
                  "contracts, minimum 25 with both classes. Before that, logit intercept is -0.15 with "
                  "unit market slope. The no-film refit zeros the film-to-market mean difference in both "
                  "training and scoring. This retrospective comparison is not a fresh forward holdout.")
    (DATA/"overlay_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(rid, result["audit"]["selected"])
    for k,v in result["warm"]["models"].items():
        print(k,v["brier"],v["log_loss"],v["mae"])


if __name__ == "__main__":
    publish(*build())
