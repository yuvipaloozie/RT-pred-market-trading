"""Evaluate Phase 6 challengers without enabling new models. Run from the repo with PYTHONPATH=src."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from rt_quant.models.phase6 import HORIZONS, Observation, fit, score


def ablate(frame):
    """Refit each calibration dropping one column. Hold the underlying ridge model fixed."""
    frame = frame.sort_values(["entry_ts", "event_id", "strike"]).reset_index(drop=True)
    if (frame.max_train_ts >= frame.entry_ts).any() or (frame.snapshot_ts > frame.entry_ts).any():
        raise ValueError("Future data in prediction table")
    if frame.ticker.duplicated().any() or not frame.outcome_yes.isin([0, 1]).all():
        raise ValueError("Invalid contract or outcome")
    for column, name in [(1, "without_prior"), (2, "without_dispersion")]:
        history = []
        for _, g in frame.groupby("event_id", sort=False):
            row = g.iloc[0]
            trained = fit(history, int(row.entry_ts))
            _, p3, x, _, design = score(trained, row.title, list(zip(g.strike, g.mid_price)))
            # A zero training column forces the corresponding penalized slope to zero.
            design[:, column] = 0.
            frame.loc[g.index, name] = p3
            history.append(Observation(int(row.label_ts), x, float(row.actual_score),
                                       design, g.outcome_yes.to_numpy()))
    return frame


def quality(frame):
    """Score identical contracts. Average within event first to avoid overweighting long ladders."""
    cols = ["mid_price", "p_m2", "p_m3", "without_prior", "without_dispersion"]
    p = frame[cols]
    if not ((p > 0) & (p < 1)).all().all():
        raise ValueError("Invalid probability")
    y = frame.outcome_yes.to_numpy()[:, None]
    brier = ((p-y)**2).groupby(frame.event_id).mean()
    logloss = -(np.log(p)*y + np.log1p(-p)*(1-y)).groupby(frame.event_id).mean()
    week = ((frame.close_ts//86400+3)//7).groupby(frame.event_id).min()
    delta = brier.sub(brier.p_m3, axis=0)
    sums = delta.groupby(week).sum()
    counts = delta.groupby(week).size().to_numpy()
    idx = np.random.default_rng(612).integers(len(sums), size=(10000, len(sums)))
    boot = sums.to_numpy()[idx].sum(axis=1)/counts[idx].sum(axis=1)[:, None]
    return dict(events=len(brier), contracts=len(p), weeks=len(sums),
                brier=brier.mean().to_dict(), log_loss=logloss.mean().to_dict(),
                brier_gain_vs_control={
                    c: dict(mean=float(delta[c].mean()), ci95=np.quantile(boot[:, i], [.025, .975]).tolist())
                    for i, c in enumerate(cols) if c != "p_m3"})


def decision(comparisons, primary):
    """Exploratory history alone cannot promote a model."""
    expected = {(control, equal) for control in ("M2", "NO") for equal in (True, False)}
    passing = {(r["control"], r["equal"]) for r in comparisons if r["ci"][0] > 0}
    reasons = []
    if not expected <= passing:
        reasons.append("Net profit lacks a positive lower bound against both controls under both sizing rules.")
    if any(primary["brier_gain_vs_control"][c]["ci95"][0] <= 0 for c in ("p_m2", "mid_price")):
        reasons.append("M3 lacks a clear Brier improvement over both M2 and market prices.")
    reasons.append("No independent prospective cohort with verified fills has passed review.")
    return dict(new_models_enabled=False, reasons=reasons)


def run():
    data = Path("data")
    report = json.loads((data/"phase6.json").read_text(encoding="utf8"))
    for name, digest in report["hashes"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Rebuild Phase 6 first. Input changed: {name}")
    tables, digests = {}, {}
    for h in HORIZONS:
        path = data/"pit_store"/f"phase6_{h}_pure.parquet"
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        tables[h] = ablate(duckdb.read_parquet(str(path)).df())
    tickers = set.intersection(*(set(t.ticker) for t in tables.values()))
    scores = {h: dict(available=quality(t), common_tickers=quality(t[t.ticker.isin(tickers)]))
              for h, t in tables.items()}
    primary = report["horizon"]
    economics = [r for r in report["comparisons"] if r["horizon"] == primary]
    result = dict(run_id=report["run_id"], horizon=primary, capital=report["capital"],
                  parquet_sha256=digests, probability_scores=scores, economic_comparisons=economics,
                  method="Equal weight per event. Positive gain means lower M3 Brier loss. "
                         "Pointwise 95% close-week bootstrap intervals, 10000 draws. Common tickers "
                         "are a retrospective sensitivity check only. Ablations refit calibration "
                         "after dropping one direct input. Ridge still uses ladder dispersion.",
                  **decision(economics, scores[primary]["available"]))
    (data/"phase6_ml_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(result["run_id"], scores[primary]["available"], result["reasons"])


if __name__ == "__main__":
    run()
