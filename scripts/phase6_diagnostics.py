"""Notebook diagnostics. Each row tests an equal-event mean against zero."""
import json
from datetime import datetime
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _verticals():
    rows = []
    with Path("data/phase0_5_verticals.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            if m["result"] not in ("yes", "no"):
                continue
            v = m["vertical"]
            close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp()
            entry = close - 3600 * (6 if v == "Media/Speech Mentions" else 72)
            bar = max((c for c in m["candles"] if entry - 86400 <= c["ts"] <= entry),
                      key=lambda c: c["ts"], default=None)
            if not bar or not bar.get("bid") or not bar.get("ask"):
                continue
            bid, ask = float(bar["bid"]), float(bar["ask"])
            if 0 < bid <= ask < 1:
                mid = (ask + bid) / 2
                # One NO contract, 1 cent adverse move, fee rounded up per order.
                price = min(1., 1 - bid + .01)
                fee = np.ceil(7 * price * (1-price)) / 100
                rows.append((v, m["event_ticker"], close, int(m["result"] == "yes") - mid,
                             int(m["result"] == "no") - price - fee))
    return pd.DataFrame(rows, columns=["vertical", "event_id", "close_ts", "bias", "net"])


def _test(df):
    # Cluster by calendar week. A single random sign flips every event in a
    # week together. Bootstrap resampling retains all events in a sampled week.
    events = df.groupby("event_id").agg(effect=("effect", "mean"), date=("date", "min")).dropna()
    weeks = events.groupby(events.date.dt.to_period("W")).effect.agg(["sum", "size"])
    n = len(weeks)
    if n < 2:
        return None
    rng = np.random.default_rng(20261221)
    sums, sizes = weeks["sum"].to_numpy(), weeks["size"].to_numpy()
    idx = rng.integers(n, size=(5000, n))
    lo, hi = np.quantile(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1), [.025, .975])
    null = (rng.choice([-1, 1], size=(9999, n)) * sums).sum(axis=1)
    p = (1 + np.sum(np.abs(null) >= abs(sums.sum()) - 1e-12)) / 10000
    return len(events), n, events.effect.mean(), lo, hi, p


def diagnostic(stem):
    """Print cluster inference and leave the corresponding forest plot open."""
    stem = Path(stem).stem
    groups = {}
    if stem.startswith("phase0_5"):
        companion = stem.startswith("phase0_5b")
        title = "NO profit after a one-cent adverse move" if companion else "How far did YES prices miss?"
        units = "Cents per contract" if companion else "Outcome minus midpoint (percentage points)"
        frame = _verticals()
        frame["date"] = pd.to_datetime(frame.close_ts, unit="s")
        frame["effect"] = 100 * frame["net" if companion else "bias"]
        for v, g in frame.groupby("vertical"):
            if not companion or v in ("Earnings Mentions", "Media/Speech Mentions", "Awards (Oscars/Emmys)"):
                groups[v] = g
        print("Media uses T-6 hours. Other markets use T-72 hours. Quotes can be up to 24 hours old.")
        if companion:
            print("Each NO costs the quoted ask plus one cent and a rounded 7% × price × (1 - price) fee.")
            print("All strikes receive equal weight within each event. Actual fills remain unknown.")
    elif stem.startswith(("phase1_2", "phase2b")):
        v2 = stem.startswith("phase2b")
        path = "phase2b/sprint3_zoo_oos" if v2 else "pit_store/oos_movies"
        frame = duckdb.read_parquet(f"data/{path}.parquet").df()
        frame["date"] = pd.to_datetime(frame.release_date)
        frame["event_id"] = frame.movie_id
        if v2:
            title = "Did the second model improve on the first?"
            units = "Reduction in score error (positive favors v2)"
            groups["Absolute error"] = frame.assign(effect=(frame.v1_mean-frame.actual_score).abs()
                                                    - (frame.v2_final_mean-frame.actual_score).abs())
            groups["CRPS"] = frame.assign(effect=frame.v1_crps-frame.v2_final_crps)
        else:
            title = "Did the model beat the market on the same movies?"
            units = "Market CRPS minus model CRPS (positive favors model)"
            for key in ("ridge", "cat", "ensemble", "regime_a"):
                groups[key.replace("_", " ").title()] = frame.assign(effect=frame.crps_market-frame["crps_"+key])
        print("These archived forecasts retain their original timing and selection limitations.")
    elif stem.startswith(("phase0_rt", "phase3_")):
        pure = stem.startswith("phase3_")
        title = "Does M3 improve on M2 before trade selection?" if pure else "Did YES prices run high before settlement?"
        units = "1,000 × (M2 Brier loss - M3 Brier loss)" if pure else "Outcome minus midpoint (percentage points)"
        for h in (14, 10, 7, 5):
            cohort = "pure" if pure else "all"
            frame = duckdb.read_parquet(f"data/pit_store/phase6_{h}_{cohort}.parquet").df()
            frame["date"] = pd.to_datetime(frame.close_ts, unit="s")
            y = frame.outcome_yes
            if pure:
                frame["effect"] = 1000 * ((frame.p_m2-y)**2 - (frame.p_m3-y)**2)
            else:
                frame["effect"] = 100 * (y-frame.mid_price)
            groups[f"T-{h} days"] = frame
        print("Each horizon uses its own available films. A film counts once regardless of its strike count.")
        if pure:
            print("Positive values favor M3. Festival exclusions cannot establish historical embargo status.")
    else:
        raise ValueError(stem)

    results = []
    for name, g in groups.items():
        result = _test(g)
        if result is not None:
            results.append((name, *result))
        else:
            print(f"{name} omitted because fewer than two weeks have data.")
    print("95% week bootstrap intervals. Two-sided sign flips assume symmetric weekly effects.")
    print("Bonferroni correction covers only the rows shown. Few weeks make inference fragile.")
    fig, ax = plt.subplots(figsize=(9, 1.8 + .48 * len(results)))
    for i, (name, count, weeks, mean, lo, hi, p) in enumerate(results):
        adj = min(1., p * len(results))
        print(f"{name}   {count} events / {weeks} weeks   {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]   adjusted p={adj:.4f}")
        ax.hlines(i, lo, hi, color="#167679", lw=3)
        ax.scatter(mean, i, color="#163853", s=48, zorder=3)
    ax.axvline(0, color="#808a92", ls="--", lw=1)
    ax.set_yticks(range(len(results)), [r[0] for r in results])
    ax.set_ylim(len(results)-.4, -.6)
    ax.set_xlabel(units)
    ax.set_title(title, loc="left", pad=12)
    fig.tight_layout()

