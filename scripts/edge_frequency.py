"""Event frequency diagnostics. Scores are retrospective, never entry filters."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DATA = Path("data")
PANEL = DATA / "pit_store/dynamic_pure.parquet"
SOURCES = [DATA / "kalshi_rt_markets.json", DATA / "backfill/kalshi/missing_markets.json"]
NAMES = ("A2", "S3-NO", "S3-2")
SEED = 88391
DRAWS = 10000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def listing_dates(raw):
    # Count exchange event tickers, not contracts. Do not condition on settlement.
    tv = raw.title.str.contains(r"\bseason\s+\d+|^(?:the acolyte|duster) rotten tomatoes", case=False)
    films = raw.loc[~tv]
    dates = pd.to_datetime(films.open_time, format="mixed", utc=True)
    if dates.isna().any() or films.event_ticker.isna().any():
        raise ValueError("Missing event ID or open time")
    return dates.groupby(films.event_ticker).min()


def lagged_counts(first, opens):
    """Other events first listed in the preceding 28 complete UTC days."""
    own = opens.loc[first.index]
    if (own > first).any():
        raise ValueError("Opportunity precedes listing")
    end = first.dt.floor("D")
    start = end - pd.Timedelta(days=28)
    if start.min() < opens.min().floor("D"):
        raise ValueError("Insufficient archive lookback")
    ordered = opens.sort_values()
    n = ordered.searchsorted(end) - ordered.searchsorted(start)
    return n - ((own >= start) & (own < end)).astype(int)


def attach(first, trades):
    book = pd.DataFrame(trades)
    sums = book.groupby("event_id")[["pnl", "stake"]].sum()
    if not sums.index.isin(first.index).all():
        raise ValueError("Trade outside shared opportunity panel")
    if (book.entry_ts < book.event_id.map(first).map(pd.Timestamp.timestamp)).any():
        raise ValueError("Entry before opportunity")
    return sums.reindex(first.index, fill_value=0.0)


def stats(frame):
    pnl = float(frame.pnl.sum())
    cost = float(frame.stake.sum())
    return dict(opportunities=len(frame), films=int((frame.stake > 0).sum()),
                net_pnl=round(pnl, 2), per_opportunity=pnl/len(frame) if len(frame) else None,
                roi_pct=100*pnl/cost if cost else None, cost=round(cost, 2))


def calendar(frame, opens, start, end):
    def period(left, right):
        dates = frame["first"]
        n = int(((opens >= left) & (opens < right)).sum())
        return dict(listings=n, **stats(frame[(dates >= left) & (dates < right)]))

    annual = []
    stop = end + pd.Timedelta(days=1)
    for year in range(start.year, end.year+1):
        left = max(start, pd.Timestamp(year, 1, 1, tz="UTC"))
        right = min(stop, pd.Timestamp(year+1, 1, 1, tz="UTC"))
        annual.append(dict(year=year, **period(left, right)))
    rolling = [dict(date=str((right-pd.Timedelta(days=1)).date()),
                    **period(right-pd.Timedelta(weeks=52), right))
               for right in pd.date_range(end=stop, start=start+pd.Timedelta(weeks=52), freq="7D")]
    return annual, rolling


def contrasts(frame, start, end, block_weeks, draws=DRAWS):
    """Resample blocks of first-opportunity dates, keeping each film's legs together."""
    block = (frame["first"]-start).dt.days.to_numpy() // (block_weeks*7)
    blocks = int((end-start).days // (block_weeks*7))+1
    h = frame.high.to_numpy(float)
    y = frame.pnl.to_numpy(float)
    c = frame.stake.to_numpy(float)
    t = (frame["first"]-start).dt.days.to_numpy()/365.25
    # Each bootstrap sample fits Y = intercept + beta*busy + gamma*elapsed years.
    # Block counts multiply sufficient statistics for OLS and cost-weighted ROI.
    columns = [np.ones_like(y), h, y, y*h, c, c*h, t, t*t, t*h, t*y]
    sums = np.array([np.bincount(block, weights=v, minlength=blocks) for v in columns]).T
    rng = np.random.default_rng(SEED)
    picks = rng.multinomial(blocks, np.full(blocks, 1/blocks), size=draws)
    n, busy, pnl, profit, cost, paid, time, tt, ht, ty = np.vstack([sums.sum(0), picks@sums]).T
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = profit/busy - (pnl-profit)/(n-busy)
        roi = 100*(profit/paid - (pnl-profit)/(cost-paid))
        vh = busy-busy**2/n
        vt = tt-time**2/n
        cross = ht-time*busy/n
        busy_profit = profit/busy
        busy_roi = 100*profit/paid
        det = vh*vt-cross**2
        adj = ((profit-busy*pnl/n)*vt - (ty-time*pnl/n)*cross)/det
        adj[det < 1e-9] = np.nan

    def interval(v):
        valid = v[1:][np.isfinite(v[1:])]
        if not np.isfinite(v[0]) or len(valid) < draws*.90:
            raise ValueError("Too little overlap in listing rates")
        return np.quantile(valid, [.025, .975]).tolist()

    return dict(blocks=blocks,
                busy_per_opportunity_ci=interval(busy_profit),
                busy_roi_pct_ci=interval(busy_roi),
                delta=dict(per_opportunity=diff[0], roi_pct=roi[0],
                per_opportunity_ci=interval(diff), roi_pct_ci=interval(roi)),
                adjusted=dict(per_opportunity=adj[0], per_opportunity_ci=interval(adj)))


def build():
    early = read(DATA/"early.json")
    dynamic = read(DATA/"dynamic.json")
    if early["dynamic_run"] != dynamic["run_id"]:
        raise ValueError("Study mismatch")
    files = [*SOURCES, PANEL, DATA/"early.json", DATA/"dynamic.json", Path("scripts/edge_frequency.py")]
    hashes = {path.as_posix(): digest(path) for path in files}
    for study in (dynamic, early):
        for path, expected in study["hashes"].items():
            if path in hashes and hashes[path] != expected:
                raise ValueError("Study inputs changed: " + path)
    opens = listing_dates(pd.DataFrame(read(SOURCES[0])+read(SOURCES[1])))
    panel = duckdb.read_parquet(str(PANEL)).df()
    first = pd.to_datetime(panel.groupby("event_id").entry_ts.min(), unit="s", utc=True)
    start = first.min().floor("D")
    end = pd.to_datetime(panel.label_ts.max(), unit="s", utc=True).floor("D")
    freq = lagged_counts(first, opens)
    median = float(freq.median())
    high = freq > median
    strategies = {}
    for key in NAMES:
        source = dynamic if key == "S3-2" else early
        book = attach(first, source["trades"][key]).assign(first=first, high=high)
        baseline = next(r for r in source["results"] if r["strategy"] == key)
        summary = stats(book)
        for field in ("net_pnl", "films", "opportunities"):
            if summary[field] != baseline[field]:
                raise ValueError(f"{key} mismatch on {field}")
        annual, rolling = calendar(book, opens, start, end)
        strategies[key] = dict(total=summary, annual=annual, rolling=rolling,
                               low=stats(book[~high]), high=stats(book[high]),
                               **contrasts(book, start, end, 4),
                               sensitivity_13w=contrasts(book, start, end, 13))
    return dict(start=str(start.date()), end=str(end.date()), strategies=strategies,
                early_run=early["run_id"], dynamic_run=dynamic["run_id"], hashes=hashes,
                seed=SEED, draws=DRAWS, median_listings=median,
                listings=int(((opens >= start) & (opens < end+pd.Timedelta(days=1))).sum()),
                time_correlation=float(freq.corr((first-start).dt.days)),
                method="One listing per observed film event ticker at first open, including unresolved markets. "
                "Annual and trailing 52-week cohorts assign eventual profit to the first available T-14 to T-5 scan. "
                "Listings use opening dates. Busy means above the sample median count of other events first opened "
                "over the preceding 28 complete UTC days. Skips earn zero. ROI divides net profit by cost including fees. "
                "Differences compare busy minus quiet. Adjusted dollars control for a linear calendar trend. "
                "95% percentile intervals resample four-week blocks, with 13-week sensitivity.",
                limitations="Retrospective cohorts include outcomes settled after the window. Annual endpoints are partial. "
                "Archive coverage, film mix and order size changed over time. The median split uses the full sample. "
                "Intervals hold strategies and trade sizes fixed. Overlapping windows are descriptive. "
                "Positive returns in busier periods cannot establish causality or prove unchanged edge.")


if __name__ == "__main__":
    report = build()
    (DATA/"edge_frequency.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(report["start"], report["end"], report["median_listings"], report["time_correlation"])
    for name, data in report["strategies"].items():
        print(name, data["low"], data["high"], data["delta"], data["adjusted"], data["sensitivity_13w"]["adjusted"])

