"""Separate the calibration-history change from earliest feature backfills and execution."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from . import rt_window_study as study

PANEL = Path("data/rt_final_panel.parquet")
OUT = Path("data/rt_final_calibration.json")
KEY = ["ticker", "entry_ts"]
TERMS = ["constant", "market", "film", "hype", "drift"]


def histories(old, panel):
    """Preserve each original training key when swapping in the repaired inputs."""
    a = old[old.horizon_days == 7]
    b = panel[panel.horizon_days == 7]
    same = b.set_index(KEY, drop=False).loc[pd.MultiIndex.from_frame(a[KEY])].reset_index(drop=True)
    for field in ["event_id", "outcome_yes", "label_ts", "lp", "hype", "cal_drift"]:
        np.testing.assert_array_equal(a[field].to_numpy(), same[field].to_numpy())
    shared = b[b.event_id.isin(a.event_id)]
    counts = a.groupby("event_id").size()
    mass = shared.event_id.map(counts) / shared.groupby("event_id").ticker.transform("size")
    return {"old": a, "same_rows": same, "fixed_mass": shared.assign(mass=mass),
            "same_films": shared, "new": b}


def weighted_fit(ref, entry):
    """Match the anchored logit penalty while preserving each film's old total weight."""
    past = ref.loc[ref.label_ts < entry]
    w = past.mass.to_numpy()
    if round(w.sum()) < 25 or past.outcome_yes.nunique() < 2:
        return np.array([-.15, 1., 0., 0., 0.]), 0
    x = np.column_stack([np.ones(len(past)), past[["lp", "diff", "hype", "cal_drift"]]])
    y = past.outcome_yes.to_numpy()
    center = np.array([0., 1., 0., 0., 0.])
    penalty = np.array([2., 4., 14., 14., 14.])
    def objective(theta):
        z = x @ theta
        residual = theta - center
        loss = w @ (np.logaddexp(0., z) - y*z) + .5 * penalty @ residual**2
        grad = x.T @ (w * (1/(1+np.exp(-z)) - y)) + penalty * residual
        return loss, grad
    fit = minimize(objective, center, jac=True, method="BFGS", tol=1e-7)
    if np.linalg.norm(fit.jac) > 1e-4:
        raise ValueError("Unconverged weighted calibration")
    theta = fit.x
    theta[1] = np.clip(theta[1], .85, 1.90)
    return theta, int(past.label_ts.max())


def calibrate(panel, ref):
    """Fit once at each unique decision time. X is fixed across replays."""
    if not ((ref.entry_ts < ref.label_ts) & (ref.snapshot_ts <= ref.entry_ts)).all():
        raise ValueError("Invalid quote or settlement clock")
    x = panel[["lp", "diff", "hype", "live_drift"]].to_numpy()
    weights = np.zeros((len(panel), 5))
    latest = np.zeros(len(panel), dtype=np.int64)
    fit = weighted_fit if "mass" in ref else study.ml.dyn.legacy_fit
    cache = {}
    for t, ix in panel.groupby("entry_ts").indices.items():
        n = int((ref.label_ts < t).sum())
        if n not in cache:
            cache[n] = fit(ref, t)
        theta, last = cache[n]
        if last >= t:
            raise ValueError("Unsettled calibration label")
        weights[ix], latest[ix] = theta, last
    z = weights[:, 0] + (weights[:, 1:] * x).sum(axis=1)
    p = np.clip([study.ml.dyn.p6.sigmoid(v) for v in z], .005, .995)
    return panel.assign(p_s3=p, s3_train_ts=latest, max_train_ts=np.maximum(latest, panel.film_train_ts)), weights


def losses(panel):
    """Average strikes per scan, then scans per film. Each film receives one vote."""
    return study.ml.film_losses(panel, panel.p_s3, panel.film_mean).groupby(level=0).mean()


def changes(before, after):
    """A ticker traded on a different day counts as a different entry."""
    def read(trades):
        frame = pd.DataFrame(trades).set_index(KEY)
        if not frame.index.is_unique:
            raise ValueError("Duplicate trade")
        return frame
    old, new = read(before), read(after)
    both = old.index.intersection(new.index)
    lost = old.index.difference(new.index)
    added = new.index.difference(old.index)
    shared = (new.loc[both, "pnl"] - old.loc[both, "pnl"]).sum()
    result = dict(shared=len(both), dropped=len(lost), added=len(added),
                  shared_qty_old=int(old.loc[both, "qty"].sum()),
                  shared_qty_new=int(new.loc[both, "qty"].sum()),
                  shared_delta=round(float(shared), 2),
                  dropped_profit=round(float(old.loc[lost, "pnl"].sum()), 2),
                  added_profit=round(float(new.loc[added, "pnl"].sum()), 2))
    total = result["added_profit"] - result["dropped_profit"] + result["shared_delta"]
    if round(total, 2) != round(new.pnl.sum() - old.pnl.sum(), 2):
        raise ValueError("Trade attribution does not reconcile")
    return result


def describe(panel, ref, weights, metrics, trades):
    counts = ref.groupby("event_id").size()
    sample = panel.assign(**dict(zip(TERMS, weights.T))).drop_duplicates(["event_id", "entry_ts"])
    summary = losses(panel)
    return dict(rows=len(ref), films=len(counts), median_strikes=float(counts.median()),
                largest_film_share=float(counts.max()/len(ref)),
                median_coefficients=sample[TERMS].median().to_dict(),
                brier=float(summary.brier.mean()), log_loss=float(summary.log_loss.mean()),
                net_pnl=metrics["net_pnl"], entries=len(trades), films_traded=metrics["films"],
                contracts=metrics["contracts"], fees=round(metrics["entry_fees"] + metrics["exit_fees"], 2))


def run():
    raw = duckdb.read_parquet(str(PANEL)).df().reset_index(drop=True)
    if not raw.horizon_days.between(5, 14).all() or raw.duplicated(KEY).any():
        raise ValueError("Expect one quote per strike per T-14 to T-5 scan")
    study.ml.verify_inputs()
    refs = histories(study.ml.grid.load_rows(), raw)
    rows, books, frames = {}, {}, {}
    for key, ref in refs.items():
        panel, weights = calibrate(raw, ref)
        metrics, trades, _ = study.replay.run(panel)
        rows[key] = describe(panel, ref, weights, metrics, trades)
        books[key], frames[key] = trades, panel
    a, b = frames["old"], frames["new"]
    np.testing.assert_allclose(b.p_s3, raw.p_s3, atol=1e-10, rtol=0)
    prior = json.loads(study.OUT.read_bytes())
    if (rows["old"]["net_pnl"] != prior["bridge"]["old_cal"] or
            rows["new"]["net_pnl"] != prior["windows"]["14-5"]["original_features"]):
        raise ValueError("Calibration comparison diverged from RT-03")
    # Measure the signal over offers meeting the price, spread and review gates before model selection.
    cost = 1 - raw.yes_bid
    ok = cost.round(4).between(.35, .92) & raw.spread.between(.00001, .06) & raw.embargo_proxy_ok
    gap = (b.p_s3 - a.p_s3)[ok]
    threshold = raw.yes_bid - .07 * cost * (1-cost) - .03
    old_pass = a.p_s3 <= threshold + 1e-9
    new_pass = b.p_s3 <= threshold + 1e-9
    offers = dict(n=int(ok.sum()), delta_pp=float(gap.mean()*100), abs_delta_pp=float(gap.abs().mean()*100),
                  became_eligible=int((ok & new_pass & ~old_pass).sum()),
                  became_ineligible=int((ok & old_pass & ~new_pass).sum()))
    weeks = pd.to_datetime(raw.groupby("event_id").close_ts.min(), unit="s").dt.to_period("W")
    def pnl(trades):
        return pd.DataFrame(trades).groupby("event_id").pnl.sum().reindex(weeks.index, fill_value=0)
    delta = pnl(books["new"]) - pnl(books["old"])
    result = dict(source=prior["run_id"], panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
                  cases=rows, trade_changes=changes(books["old"], books["new"]), offers=offers,
                  brier_test=study.early.compare_weeks(losses(b).brier - losses(a).brier, weeks),
                  profit_test=study.early.compare_weeks(delta, weeks),
                  worst_three_delta=round(float(delta.nsmallest(3).sum()), 2))
    result["run_id"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(OUT, result["run_id"])


if __name__ == "__main__":
    run()
