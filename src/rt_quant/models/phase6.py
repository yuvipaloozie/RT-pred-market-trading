"""As-of Phase 6 model shared between replay and scanner.

Use the latest completed candle at entry, never a previous trade, synthetic
spread or final volume. Daily bars imply up to 24h quote age, not a firm fill.
The exchange's latest settlement timestamp across strikes gates both levels
of training. Historical festival status is only an eligibility proxy, not
evidence of zero reviews. Final labels are used solely as response variables.
No timestamped fundamental metadata is available for every film, so the
challenger replaces the legacy stack with a small ridge score prior on
observable ladder and title features. Each calibration row is itself OOS.
No persistent model cache is used.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from rt_quant.backtest import logit, sigmoid
from rt_quant.ingestion.polymarket_jb import normalize_movie_title
from rt_quant.models.distributional_gbdt import fit_market_anchored_logit
from rt_quant.models.prior import market_ladder_to_beta

HORIZONS = (14, 10, 7, 5)
VERSION = "phase6_asof_ridge"


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _candles(root):
    seen = set()
    for name in ("kalshi_rt_candles.jsonl", "phase6_extra_candles.jsonl"):
        path = root / name
        if not path.exists() and name.startswith("phase6"):
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if name.startswith("phase6") and row["ticker"] in seen:
                        continue
                    seen.add(row["ticker"])
                    yield row


def load_quotes(store_dir):
    store = Path(store_dir)
    with duckdb.connect() as con:
        flags = dict(con.execute(
            "SELECT movie_id, is_festival_premiere FROM read_parquet(?)",
            [str(store / "movies.parquet")],
        ).fetchall())
    with (store.parent / "kalshi_rt_markets.json").open(encoding="utf-8-sig") as f:
        raw = json.load(f)
    resolved = {m["ticker"]: m for m in raw if m.get("settlement_ts")
                and m.get("result") in ("yes", "no")}
    settled = {}
    for m in resolved.values():
        e = m["event_ticker"]
        settled[e] = max(settled.get(e, 0), math.ceil(_ts(m["settlement_ts"])))
    rows = []
    for r in _candles(store.parent):
        if re.search(r"\bseason\s+\d+|^(the acolyte|duster) rotten tomatoes",r["title"],re.I):
            continue
        m = resolved.get(r["ticker"])
        if not m or not r["candles"] or m.get("expiration_value") in ("", None) or r.get("strike_type") != "greater":
            continue
        e = r["event_ticker"]
        mid = "kalshi:" + e
        close = int(_ts(r["close_time"]))
        score = float(m["expiration_value"])
        strike = float(r["floor_strike"])
        y = int(m["result"] == "yes")
        if y != int(score > strike) or e != m["event_ticker"]:
            raise ValueError(f"Invalid outcome {r['ticker']}")
        for h in HORIZONS:
            entry = close - 86400*h
            c = max((c for c in r["candles"] if entry-86400 <= c["ts"] <= entry),
                    key=lambda c: c["ts"], default=None)
            if not c or c.get("bid") in ("", None) or c.get("ask") in ("", None):
                continue
            bid, ask = float(c["bid"]), float(c["ask"])
            if not (0 < bid <= ask < 1) or settled[e] <= entry:
                continue
            rows.append(dict(venue="kalshi", event_id=e, movie_id=mid,
                title=normalize_movie_title(r["title"]), ticker=r["ticker"],
                strike=strike, horizon_days=h, snapshot_ts=int(c["ts"]), close_ts=close,
                mid_price=round((bid+ask)/2, 4), yes_bid=bid, yes_ask=ask,
                spread=round(ask-bid, 6), volume=float(c.get("vol") or 0),
                outcome_yes=y, actual_score=score, entry_ts=entry, label_ts=settled[e],
                is_festival_premiere=flags.get(mid)))
    frame = pd.DataFrame(rows)
    if frame.duplicated(["ticker", "horizon_days"]).any():
        raise ValueError("Duplicate contract snapshot")
    frame["entry_ts"] = frame.groupby(["event_id","horizon_days"]).entry_ts.transform("min")
    return frame[frame.snapshot_ts <= frame.entry_ts]


@dataclass
class Observation:
    label_ts: int
    x: np.ndarray
    score: float
    calibration: np.ndarray
    outcomes: np.ndarray


def fit(history, entry):
    """Fit from strictly prior settlements only, including prior OOS covariates."""
    past = [r for r in history if r.label_ts < entry]
    weights = np.zeros(6)
    m2 = np.array([0., 1.])
    m3 = np.array([0., 1., 0., 0.])
    n = 0
    if past:
        x = np.vstack([r.x for r in past])
        # Shrink the intercept toward 60 and standardized slopes toward zero.
        weights = np.linalg.solve(x.T @ x + np.diag([2,8,8,8,8,8]),
                                  x.T @ (np.array([r.score for r in past]) - 60))
        design = np.vstack([r.calibration for r in past])
        y = np.concatenate([r.outcomes for r in past])
        n = len(y)
        if n >= 25 and np.unique(y).size == 2:
            m2 = fit_market_anchored_logit(design[:, :1], y, lam_feats=14.)
            m3 = fit_market_anchored_logit(design, y, lam_feats=14.)
            for theta in (m2, m3):
                theta[1] = np.clip(theta[1], .85, 1.90)
    return weights, m2, m3, n, len(past), max((r.label_ts for r in past), default=0)


def score(fitted, title, ladder):
    weights, m2, m3 = fitted[:3]
    market = market_ladder_to_beta(ladder)
    words = normalize_movie_title(title).lower().split()
    sequel = any(re.fullmatch(r"[2-9]|ii|iii|iv|part", w) for w in words)
    x = np.array([1., (market.mean_score-60)/25, (market.std_score-15)/10,
                  math.log1p(len(ladder))-2, min(len(words), 8)/4, float(sequel)])
    prior = float(np.clip(60 + x @ weights, 1, 99))
    lp = [logit(float(np.clip(p, .01, .99))) for _, p in ladder]
    design = np.column_stack([lp, np.full(len(lp), (prior-market.mean_score)/25),
                              np.full(len(lp), x[2])])
    def prob(theta):
        z = theta[0] + design[:, :len(theta)-1] @ theta[1:]
        return np.clip([sigmoid(float(v)) for v in z], .005, .995)
    return prob(m2), prob(m3), x, prior, design


def walk(frame, h_days, pure_only=False, as_of=None):
    rows = frame.loc[frame.horizon_days == h_days]
    if pure_only:
        rows = rows[rows.is_festival_premiere == 0]
    if as_of is not None:
        rows = rows[rows.label_ts < as_of]
    rows = rows.sort_values(["entry_ts", "event_id", "strike"])
    history, results = [], []
    for _, g in rows.groupby("event_id", sort=False):
        first = g.iloc[0]
        if g.entry_ts.nunique() != 1 or g.actual_score.nunique() != 1:
            raise ValueError(f"Inconsistent event {first.event_id}")
        model = fit(history, int(first.entry_ts))
        p2, p3, x, prior, design = score(model, first.title, list(zip(g.strike, g.mid_price)))
        history.append(Observation(int(first.label_ts), x, float(first.actual_score),
                                   design, g.outcome_yes.to_numpy()))
        if as_of is None:
            results.append(g.assign(p_m2=p2, p_m3=p3, forecast_mean=prior,
                                    training_events=model[4], max_train_ts=model[5]))
    if as_of is not None:
        return fit(history, as_of)
    return pd.concat(results, ignore_index=True)


def predictions(store_dir, h_days, pure_only=False):
    return walk(load_quotes(store_dir), h_days, pure_only)


def export(store=Path("data/pit_store")):
    frame = load_quotes(store)
    with duckdb.connect() as con:
        for h in HORIZONS:
            for pure in (False, True):
                results = walk(frame, h, pure)
                name = f"phase6_{h}_{'pure' if pure else 'all'}.parquet"
                con.from_df(results).write_parquet(str(store/name))
                print(name, len(results), results.event_id.nunique())


if __name__ == "__main__":
    export()


