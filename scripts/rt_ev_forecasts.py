"""Offline, horizon-specific calibration adjustments for the repaired RT study.

The uncertainty term estimates the sampling error of the mean calibration
residual across films. It is a proxy, not an individual forecast interval.
It ignores parameter estimation error and dependence between films.
"""
import numpy as np
import pandas as pd


WINDOW = 30
PRIOR = 30
FIELDS = ["p_adaptive", "uncertainty", "adapt_n", "adapt_bias", "adapt_weight", "adapt_last_ts"]


def _blend(mid, s3, bias, weight):
    return np.clip((1 - weight) * (mid - bias) + weight * s3, 0., 1.)


def _estimate(history):
    """One vote per settled film, split equally over its observed strikes."""
    n = len(history)
    if not n:
        return 0., 0., 1.
    mid, s3, y = np.concatenate(history).T
    lengths = np.array([len(film) for film in history])
    mass = np.repeat(1. / lengths, lengths)
    shrink = n / (n + PRIOR)
    bias = shrink * (mass @ (mid - y)) / n
    # Minimize squared error of midpoint + w*(S3 - midpoint) on the
    # historical quotes. Shrink only after projecting to a convex weight.
    delta = s3 - mid
    denom = mass @ (delta ** 2)
    slope = mass @ (delta * (y - mid)) / denom if denom > 0 else 0.
    weight = shrink * np.clip(slope, 0., 1.)
    if n < 2:
        return bias, weight, 1.
    residual = _blend(mid, s3, bias, weight) - y
    starts = np.cumsum(lengths) - lengths
    means = np.add.reduceat(residual, starts) / lengths
    return bias, weight, means.std(ddof=1) / np.sqrt(n)


def forecast(panel):
    """Return a copy in input order with identical parameters per film ladder.

    An observation enters the history strictly after the film's final settlement.
    All earlier quotes at the same countdown day count, including rejected trades.
    The conservative account subtracts uncertainty from each side's EV externally.
    """
    if panel.empty or panel.event_id.isna().any() or panel.duplicated(["ticker", "horizon_days"]).any():
        raise ValueError("Expected a unique observed strike per horizon")
    if not (panel.horizon_days.isin(range(5, 15)) & (panel.snapshot_ts <= panel.entry_ts)
            & (panel.entry_ts < panel.label_ts) & panel.p_s3.between(0, 1)
            & panel.mid_price.between(0, 1) & panel.outcome_yes.isin([0, 1])).all():
        raise ValueError("Invalid forecast, quote or settlement")
    for key in ("film_train_ts", "s3_train_ts", "max_train_ts", "wiki_ts", "production_ts"):
        if key in panel and not (panel[key] < panel.entry_ts).all():
            raise ValueError("Unavailable input: " + key)
    if (panel.groupby("event_id").label_ts.nunique() != 1).any():
        raise ValueError("Expected event-level settlement clocks")

    values = np.empty((len(panel), len(FIELDS)))
    for _, day in panel.reset_index(drop=True).groupby("horizon_days"):
        ordered = day.sort_values(["label_ts", "event_id", "ticker"])
        groups = list(ordered.groupby("event_id", sort=False))
        labels = np.array([film.label_ts.iloc[0] for _, film in groups])
        quotes = [film[["mid_price", "p_s3", "outcome_yes"]].to_numpy(float)
                  for _, film in groups]
        for (_, film), rows in zip(groups, quotes):
            if film.entry_ts.nunique() != 1:
                raise ValueError("Inconsistent scan time within a ladder")
            end = int(labels.searchsorted(film.entry_ts.iloc[0], side="left"))
            history = quotes[max(0, end - WINDOW):end]
            bias, weight, uncertainty = _estimate(history)
            values[film.index, 0] = _blend(rows[:, 0], rows[:, 1], bias, weight)
            values[film.index, 1:] = (uncertainty, len(history), bias, weight,
                                      labels[end - 1] if end else 0)
    result = panel.copy()
    result[FIELDS] = values
    return result.astype({"adapt_n": "int64", "adapt_last_ts": "int64"})


def check_prefix(panel):
    """Drop later quotes and reverse unknown outcomes at three historical cuts."""
    reference = forecast(panel)
    checks = {}
    for q in (.25, .5, .75):
        cut = int(panel.entry_ts.quantile(q, interpolation="higher"))
        available = panel.entry_ts <= cut
        before = panel.loc[available].copy()
        unknown = before.label_ts >= cut
        before.loc[unknown, "outcome_yes"] = 1 - before.loc[unknown, "outcome_yes"]
        pd.testing.assert_frame_equal(reference.loc[available, FIELDS],
                                      forecast(before)[FIELDS], check_exact=True)
        checks[str(cut)] = len(before)
    return checks
