"""RT-01 final diagnostic. Film-weighted, first-scan NO payoffs in cents."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from .exit_engine import fee
from .rt_early_study import compare_weeks, holm

PANEL = Path("data/rt_final_panel.parquet")
OUT = Path("data/rt_final_bias.json")


def first(frame):
    """Choose the first available ladder, never the eventual best price."""
    return frame[frame.entry_ts == frame.groupby("event_id").entry_ts.transform("min")].copy()


def samples(panel):
    if panel.duplicated(["ticker", "entry_ts"]).any() or not (
        panel.entry_ts.sub(panel.snapshot_ts).between(0, 86400)
        & (panel.opened <= panel.snapshot_ts) & (panel.entry_ts < panel.close_ts)
        & (panel.entry_ts < panel.label_ts) & panel.horizon_days.between(5, 14)
        & (panel.yes_bid > 0) & (panel.yes_bid < panel.yes_ask) & (panel.yes_ask < 1)
        & panel.outcome_yes.isin([0, 1]) & panel.is_festival_premiere.eq(0)
    ).all():
        raise ValueError("Unexpected population, duplicate, price or timestamp")
    f = panel.copy()
    cents = 100 * (1 - f.yes_bid)
    f["no_cost"] = cents.round().astype(int)
    if not np.allclose(cents, f.no_cost, rtol=0, atol=1e-6):
        raise ValueError("Non-cent NO offer")
    f["mid"] = 50 * (f.yes_bid + f.yes_ask)
    f["yes_paid"] = 100 * f.outcome_yes
    f["premium"] = f.mid - f.yes_paid
    f["before_fee"] = 100 - f.no_cost - f.yes_paid
    f["net"] = f.before_fee - f.no_cost.map(lambda price: fee(100, price) / 100)
    f["single"] = f.before_fee - f.no_cost.map(lambda price: fee(1, price))
    allowed = (f.embargo_proxy_ok & f.no_cost.between(35, 92)
               & ((f.yes_ask - f.yes_bid) <= .06000001))
    return first(f), first(f[allowed])


def summarize(frame, closing):
    # A film with many strikes gets the same weight as a film with just one.
    films = frame.groupby("event_id")[["mid", "yes_paid", "premium", "before_fee", "net", "single"]].mean()
    weeks = closing.loc[films.index].dt.to_period("W")
    result = films.mean().to_dict()
    result.update(films=len(films), strikes=len(frame), weeks=weeks.nunique(),
                  profitable=int((films.net > 0).sum()),
                  without_best_three=float(films.net.sort_values().iloc[:-3].mean()) if len(films) > 3 else None)
    if weeks.nunique() >= 2:
        for metric in ("premium", "net"):
            result[metric + "_test"] = compare_weeks(films[metric], weeks)
    return result


def report(panel):
    full, eligible = samples(panel)
    closing = pd.to_datetime(panel.groupby("event_id").close_ts.min(), unit="s")
    result = dict(all_first=summarize(full, closing), eligible=summarize(eligible, closing))
    for key, frame, bands in [
        ("yes_bins", full, (full.mid // 20).astype(int) * 20),
        ("year", eligible, eligible.event_id.map(closing.dt.year)),
        ("no_bins", eligible, pd.cut(eligible.no_cost, [34,54,74,92], labels=["35–54","55–74","75–92"]))
    ]:
        rows = {str(b): summarize(g, closing) for b, g in frame.groupby(bands, observed=True)}
        adjusted = holm({k:r["net_test"]["p"] for k,r in rows.items() if "net_test" in r})
        for k, p in adjusted.items():
            rows[k]["net_test"]["holm"] = p
        result[key] = rows
    return result


def run():
    data = report(duckdb.read_parquet(str(PANEL)).df())
    data["panel_sha256"] = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    data["run_id"] = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(data["run_id"], OUT)


if __name__ == "__main__":
    run()
