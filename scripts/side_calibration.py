"""PIT forecast reliability by side and EV hurdle, separate from account fills."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path("data")
THRESHOLDS = [0, 1, 2, 3, 5, 8, 10]
BINS = ["<50%", "50\u201364%", "65\u201379%", "80%+"]
SIDES = ("YES", "NO")


def eligible(panel, side):
    """Unrounded unit fees before position sizing. Retain both raw and rounded EV."""
    if side not in SIDES:
        raise ValueError(side)
    bid, ask = panel.yes_bid, panel.yes_ask
    valid = (
        panel.horizon_days.between(5, 14) & panel.embargo_proxy_ok.eq(True)
        & bid.gt(0) & ask.lt(1) & (ask-bid).between(0, .06000001) & bid.lt(ask)
        & (panel.entry_ts-panel.snapshot_ts).between(0, 86400)
        & np.isfinite(panel.strike) & panel.p_s3.between(0, 1)
    )
    for name in ("film_train_ts", "s3_train_ts", "max_train_ts"):
        if not panel[name].lt(panel.entry_ts).all():
            raise ValueError(f"Late {name}")
    if not (panel.entry_ts.lt(panel.label_ts) & panel.entry_ts.lt(panel.close_ts)
            & panel.outcome_yes.isin([0, 1])).all():
        raise ValueError("Invalid timeline or unresolved contracts")
    price = ask if side == "YES" else 1-bid
    cents = (100*price).round()
    valid &= cents.between(35, 92) & (100*price-cents).abs().le(1e-6)
    prob = panel.p_s3 if side == "YES" else 1-panel.p_s3
    midpoint = (bid+ask)/2
    costs = price+.07*price*(1-price)
    rows = panel[["event_id", "strike", "entry_ts", "ticker"]].assign(
        pred=prob.map(lambda x: round(float(x), 4)),
        raw_ev=100*(prob-costs), cost=costs,
        market=midpoint if side == "YES" else 1-midpoint,
        win=panel.outcome_yes if side == "YES" else 1-panel.outcome_yes,
    )
    return rows[valid].sort_values("entry_ts")


def first_crossing(rows, threshold):
    """A given strike contributes at most once per side at each hurdle."""
    hurdle = threshold-1e-7
    ok = (rows.raw_ev >= hurdle) & (100*(rows.pred-rows.cost) >= hurdle)
    return rows[ok].drop_duplicates(["event_id", "strike"])


def score(rows, side, threshold):
    """Resample films, retaining all strikes within a film. Units are strike weighted."""
    n, films = len(rows), rows.event_id.nunique()
    out = dict(side=side, ev_cents=threshold, films=films, n=n,
               gap_ci95=None, real_ci95=None, brier_delta_ci95=None)
    if not n:
        return dict(out, pred_pct=None, actual_pct=None, market_pct=None, brier=None,
                    market_brier=None, est_cents=None, real_cents=None, gap_pp=None)
    pred, actual, market = rows.pred, rows.win, rows.market
    model_error, market_error = (actual-pred)**2, (actual-market)**2
    out.update(pred_pct=100*pred.mean(), actual_pct=100*actual.mean(),
               market_pct=100*market.mean(), brier=model_error.mean(),
               market_brier=market_error.mean(), est_cents=100*(pred-rows.cost).mean(),
               real_cents=100*(actual-rows.cost).mean(), gap_pp=100*(actual-pred).mean())
    if films >= 2:
        clusters = pd.DataFrame(dict(n=1, gap=100*(actual-pred), real=100*(actual-rows.cost),
                                     delta=model_error-market_error)).groupby(rows.event_id).sum()
        draws = np.random.default_rng(2851).integers(films, size=(10000, films))
        totals = clusters.to_numpy()[draws].sum(axis=1)
        bounds = np.quantile(totals[:, 1:]/totals[:, :1], [.025, .975], axis=0)
        out.update(gap_ci95=bounds[:, 0].tolist(), real_ci95=bounds[:, 1].tolist(),
                   brier_delta_ci95=bounds[:, 2].tolist())
    return out


def diagnose(panel):
    calibration, confidence = [], []
    for side in SIDES:
        candidates = eligible(panel, side)
        for hurdle in THRESHOLDS:
            first = first_crossing(candidates, hurdle)
            calibration.append(score(first, side, hurdle))
            groups = np.digitize(first.pred, [.5, .65, .8])
            for i, label in enumerate(BINS):
                confidence.append(dict(score(first[groups == i], side, hurdle), bin=label))
    return dict(calibration=calibration, confidence_by_ev=confidence,
                confidence=[row for row in confidence if row["ev_cents"] == 3])


def specs():
    yield "A2", None, None
    for value in THRESHOLDS:
        yield "S3-NO", None, value
        for yes in THRESHOLDS:
            yield "S3-2", yes, value


def replay_table(engine, rows, panel):
    mark = engine.valuation(rows)
    mid = ((panel.yes_bid+panel.yes_ask)/2).set_axis(
        pd.MultiIndex.from_frame(panel[["ticker", "entry_ts"]]))
    output = []
    for strategy, yes, no in specs():
        summary, trades = engine.replay(rows, strategy, yes_ev=(3 if yes is None else yes)/100,
                                         no_ev=(3 if no is None else no)/100)
        risk = mark(trades)
        pnl = summary["net_pnl"]
        result = dict(strategy=strategy, yes_cents=yes, no_cents=no, films=summary["films"],
                      legs=len(trades), net_pnl=pnl, return_pct=pnl/100,
                      max_dd_pct=summary["max_dd_pct"], mid_sharpe=risk["sharpe"],
                      mid_dd_pct=risk["max_dd_pct"], selected={})
        ledger = pd.DataFrame(trades)
        for side, threshold in zip(SIDES, (yes, no)):
            subset = ledger[ledger.side == side].copy()
            result[side.lower()+"_legs"] = len(subset)
            result[side.lower()+"_pnl"] = round(subset.pnl.sum(), 2)
            if threshold is not None:
                prices = mid.reindex(pd.MultiIndex.from_frame(subset[["ticker", "entry_ts"]]))
                subset["market"] = prices.to_numpy() if side == "YES" else 1-prices.to_numpy()
                subset["cost"] = subset.stake/subset.qty
                subset["pred"] = subset.prob
                result["selected"][side] = score(subset, side, threshold)
        output.append(result)
    return output


def publish():
    if __package__:
        from . import sizing_grid as engine
    else:
        import sizing_grid as engine
    import duckdb
    path = DATA/"pit_store/dynamic_pure.parquet"
    early = json.loads((DATA/"early.json").read_bytes())
    dynamic = json.loads((DATA/"dynamic.json").read_bytes())
    if (hashlib.sha256(path.read_bytes()).hexdigest() != early["hashes"][path.as_posix()]
            or early["dynamic_run"] != dynamic["run_id"]):
        raise ValueError("Stale forecast data")
    panel = duckdb.read_parquet(str(path)).df()
    report = diagnose(panel)
    report.update(capital=10000, early_run=early["run_id"], dynamic_run=dynamic["run_id"],
                  thresholds=THRESHOLDS, replays=replay_table(engine, engine.load_rows(), panel))
    for item in report["replays"]:
        if item["yes_cents"] in (3, None) and item["no_cents"] in (3, None):
            name = item["strategy"]
            source = dynamic if name == "S3-2" else early
            assert round(sum(t["pnl"] for t in source["trades"][name]), 2) == item["net_pnl"]
    raw = json.dumps(report, sort_keys=True, allow_nan=False)
    report["run_id"] = hashlib.sha256(raw.encode()).hexdigest()[:16]
    (DATA/"side_calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                              encoding="utf8")
    print("Calibration", report["run_id"])


if __name__ == "__main__":
    publish()
