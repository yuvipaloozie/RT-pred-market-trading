"""Freeze every fitted parameter on Jan 1, 2026. Keep earlier walk-forward
probabilities for fitting the calibrator. Start each replay with fresh cash.
This is a historical sensitivity analysis, not a previously unseen period.
"""
import numpy as np
import pandas as pd

from . import rt_ml_study as ml, rt_ml_replay as replay, rt_early_models as models
from . import rt_early_inputs as inputs

LOCK = ml.CUTOFF
BASE = ml.BASE
RIDGE = "compact_ridge"
KEYS = (BASE,RIDGE,"early_s3","early_ridge","t30_s3","t30_ridge","pca_ridge")


def fixed_scores(raw,archive,panel,scores):
    locked = scores[list(KEYS)].copy()
    counts={}
    for h,day,history in ml.histories(raw):
        later=day.loc[(day.entry_ts>=LOCK)&(day.is_festival_premiere==0)].drop_duplicates("event_id")
        def fit(frame,fit_fn):
            train=ml.film.eligible(frame,LOCK)
            if len(train)<10:
                raise ValueError("Insufficient pre-2026 labels")
            counts[int(h)]=len(train)
            return fit_fn(train,LOCK)
        control=fit(history,models.plain_fit)
        if h==14:
            pair=models.pair(history,archive)
            older=inputs.enrich(history,archive,horizon=30)
            new_fit=fit(pair,models.fit)
            old_fit=fit(older,models.plain_fit)
        for event in later.event_id:
            def row(frame):
                return frame.loc[event].drop(["final_rt_score","label_ts"])
            old=models.plain_predict(control,row(history))
            values={k:old["early_s3" if k in (BASE,"early_s3","t30_s3") else "early_ridge"] for k in KEYS}
            if h==14:
                v21=models.predict(new_fit,row(pair))
                v30=models.plain_predict(old_fit,row(older))
                values.update(early_s3=v21["early_s3"],early_ridge=v21["early_ridge"],
                              pca_ridge=v21["pca_ridge"],t30_s3=v30["early_s3"],t30_ridge=v30["early_ridge"])
            mask=(panel.event_id==event)&(panel.horizon_days==h)
            if not mask.any():
                raise ValueError("Unmatched forecast")
            locked.loc[mask,list(KEYS)]=[values[k] for k in KEYS]
    return locked,counts


def predict(panel,mu,aligned):
    """Fit exactly once per calibration horizon with strictly pre-lock settlements."""
    f=panel.copy()
    f["diff"]=(np.asarray(mu)-f.mkt_mean)/25
    def fit(h):
        ref=f.loc[f.horizon_days==h].copy()
        if h==14:
            ref["cal_drift"]=ref.live_drift
        theta,ts=ml.dyn.legacy_fit(ref,LOCK)
        if ts>=LOCK:
            raise ValueError("Late calibration label")
        return theta
    x=f[["lp","diff","hype","live_drift"]].to_numpy()
    theta=fit(7)
    z=theta[0]+x@theta[1:]
    if aligned:
        theta=fit(14)
        mask=f.horizon_days==14
        z[mask]=theta[0]+x[mask]@theta[1:]
    return np.clip([ml.dyn.p6.sigmoid(v) for v in z],.005,.995)


def run(raw,archive,panel,scores):
    locked,counts=fixed_scores(raw,archive,panel,scores)
    later=panel.groupby("event_id").entry_ts.transform("min")>=LOCK
    first=later&(panel.horizon_days==14)
    if not (panel.loc[later,"entry_ts"]>=LOCK).all():
        raise ValueError("Unaligned year")
    # Falsify every outcome unavailable on Jan 1. This must not alter the fit.
    altered=raw.copy()
    unknown=altered.label_ts>=LOCK
    altered.loc[unknown,"actual_score"]=100-altered.loc[unknown,"actual_score"]
    changed,_=fixed_scores(altered,archive,panel,scores)
    pd.testing.assert_frame_equal(locked,changed,atol=1e-10,rtol=0)
    poisoned=panel.copy()
    unknown=poisoned.label_ts>=LOCK
    poisoned.loc[unknown,"outcome_yes"]=1-poisoned.loc[unknown,"outcome_yes"]
    results={}
    for k in KEYS:
        for aligned in [False,True]:
            p=predict(panel,locked[k],aligned)
            np.testing.assert_allclose(p,predict(poisoned,locked[k],aligned),rtol=0,atol=1e-10)
            losses=ml.film_losses(panel[first],p[first],locked.loc[first,k])
            offers=panel[later].assign(p_s3=p[later])
            data, scans=replay.audit.stop_caps.prepare(replay.audit.engine,list(offers.itertuples(index=False)))
            row={"brier":float(losses.brier.mean()),"mae":float(losses.mae.mean())}
            for key,depth in [("base",100000),("depth100",100)]:
                nav,book=replay.audit.account(data,scans,replay.ACCOUNT,depth)
                replay.audit.reconcile(data,scans,nav,book,True)
                row[key]={name:nav[name] for name in ("net_pnl","films","n_trades","max_dd_pct")}
            results[("aligned_" if aligned else "")+k]=row
    return dict(year=2026,train_by_day=counts,films=panel[later].event_id.nunique(),
                first_films=panel[first].event_id.nunique(),results=results)

