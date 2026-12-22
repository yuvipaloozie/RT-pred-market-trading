"""Conditional diagnostics for the four locked signal schedules, without refitting."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import json

import duckdb
import numpy as np
import pandas as pd

if __package__:
    from .dynamic_replay import _candidate
    from .veto_study import holm
else:
    from dynamic_replay import _candidate
    from veto_study import holm


N = 4999
SEED = 60121
CAPITAL = 1_000_000  # cents
NAMES = ("A2", "Price", "S3-NO", "T21")
PANEL = Path("data/pit_store/dynamic_pure.parquet")
STUDY = Path("data/early.json")


def permutations(first):
    """A donor contributes one raw score for every strike and strategy on the recipient."""
    rng = np.random.default_rng(SEED)
    year = pd.to_datetime(first.close_ts, unit="s", utc=True).dt.year
    bins = first.groupby([year, first.mkt_mean//10]).indices
    scores = np.tile(first.actual_score.to_numpy(float), (N+1, 1))
    for ids in bins.values():
        scores[1:,ids] = rng.permuted(scores[1:,ids], axis=1)
    return scores, [len(i) for i in bins.values()]


def schedule(book, panel, ids):
    by_event = defaultdict(list)
    for t in book:
        by_event[t["event_id"]].append(t)
    orders = []
    for event, legs in by_event.items():
        weights = []
        for t in legs:
            r = panel[event,t["ticker"],t["entry_ts"]]
            candidate = _candidate(r, t["strategy"] != "S3-NO")
            assert candidate and candidate[3]=="NO" and t["side"]=="NO"
            assert candidate[-1] == round(t["price"]*100)
            weights.append(candidate[1])
        for t,w in zip(legs, weights):
            orders.append((t["entry_ts"],event,ids[event],w,sum(weights),t))
    return sorted(orders, key=lambda r:(r[0],r[1]))


def replay(orders, scores, exclude=frozenset()):
    """Resize the original entry schedule. Never use revised P&L before settlement."""
    cash = np.full(len(scores), CAPITAL, dtype=np.int64)
    equity = cash.copy()
    pending = []

    def settle(before):
        while pending and pending[0][0]<before:
            _, payoff, stake = pending.pop(0)
            cash[:] += payoff
            equity[:] += payoff-stake

    for (entry,event), legs in groupby(orders, key=lambda x:x[:2]):
        if event in exclude:
            continue
        settle(entry)
        available = cash.copy()
        for _,_,idx,weight,total,t in legs:
            risk = np.minimum(available, equity*min(3000,total)//100000)
            budget = risk*weight//total
            price = round(100*t["price"])
            # Exact integer form of fee ceil(7*qty*price*(100-price)/10000).
            qty = np.minimum(100000, (budget*10000)//(price*10000+7*price*(100-price)))
            fee = (7*qty*price*(100-price)+9999)//10000
            stake = qty*price+fee
            if not exclude and (qty[0]!=t["qty"] or stake[0]!=round(t["stake"]*100)):
                raise ValueError("Sizing disagrees with the frozen book")
            cash -= stake
            if (cash<0).any():
                raise ValueError("Cash exceeded")
            payoff = 100*qty*(scores[:,idx]<=t["strike"])
            pending.append((t["label_ts"],payoff,stake))
            pending.sort(key=lambda x:x[0])
    settle(float("inf"))
    if not np.array_equal(cash,equity):
        raise ValueError("Unreconciled capital")
    return equity-CAPITAL


def drawdowns(book, weeks):
    """Resample settlement-week returns. The original week-end highs reset per path."""
    pnl = defaultdict(int)
    for t in book:
        pnl[(t["label_ts"]//86400+3)//7] += round(100*t["pnl"])
    equity = np.r_[CAPITAL,CAPITAL+np.cumsum([pnl[w] for w in weeks])]
    returns = equity[1:]/equity[:-1]
    rng = np.random.default_rng(SEED+1)
    starts = rng.integers(len(weeks),size=(10000,(len(weeks)+3)//4))
    cols = ((starts[:,:,None]+np.arange(4))%len(weeks)).reshape(10000,-1)[:,:len(weeks)]
    paths = np.column_stack([np.ones(10000),np.cumprod(returns[cols],axis=1)])
    dd = (1-paths/np.maximum.accumulate(paths,axis=1)).max(axis=1)
    return dict(dd95_pct=float(100*np.quantile(dd,.95)),dd20_probability=float((dd>=.20).mean()),
                observed_weekly_dd_pct=float(100*(1-equity/np.maximum.accumulate(equity)).max()))


def compare(net):
    null = net[1:]
    q = np.quantile(null,[.05,.50,.95])/100
    return dict(p_raw=float((1+(null>=net[0]).sum())/(1+len(null))),
                p05=float(q[0]),median=float(q[1]),p95=float(q[2]),observed=float(net[0]/100))


def run():
    data = json.loads(STUDY.read_text(encoding="utf8"))
    panel = duckdb.read_parquet(str(PANEL)).df()
    if data["hashes"][PANEL.as_posix()] != hashlib.sha256(PANEL.read_bytes()).hexdigest():
        raise ValueError("Panel mismatch")
    first = panel.sort_values(["entry_ts","event_id"]).drop_duplicates("event_id")
    ids = {event:i for i,event in enumerate(first.event_id)}
    lookup = {(r.event_id,r.ticker,r.entry_ts):r for r in panel.itertuples()}
    scores,bins = permutations(first)
    week = (first.label_ts//86400+3)//7
    weeks = np.arange(week.min(),week.max()+1)
    results, contrasts, simulations = [], [], {}
    for strategy in NAMES:
        book = data["trades"][strategy]
        orders = schedule(book,lookup,ids)
        pnl, titles = defaultdict(int), {}
        for t in book:
            pnl[t["event_id"]] += round(100*t["pnl"])
            titles[t["event_id"]] = t["title"]
        winners = sorted((e for e in pnl if pnl[e]>0), key=lambda e:-pnl[e])
        sim = simulations[strategy] = replay(orders,scores)
        if sim[0]!=sum(pnl.values()):
            raise ValueError("Baseline mismatch")
        result = dict(strategy=strategy, net_pnl=float(sim[0]/100),shuffle=compare(sim),
            top5=[dict(event_id=e,title=titles[e],pnl=pnl[e]/100) for e in winners[:5]],
            top5_gross_share=sum(pnl[e] for e in winners[:5])/sum(pnl[e] for e in winners),
            **drawdowns(book,weeks))
        for k in (1,3,5):
            result[f"drop{k}"] = float(replay(orders,scores[:1],set(winners[:k]))[0]/100)
        results.append(result)
        for control in NAMES[:NAMES.index(strategy)]:
            contrasts.append(dict(strategy=strategy,control=control,**compare(sim-simulations[control])))
    holm([r["shuffle"] for r in results],"p_raw","p_adj")
    holm(contrasts,"p_raw","p_adj")
    out = dict(early_run=data["run_id"],seed=SEED,draws=N,results=results,comparisons=contrasts,
               strata=len(bins),singletons=bins.count(1),movable_films=len(first)-bins.count(1),
               weeks=len(weeks),risk_draws=10000,block_weeks=4,
               method="Hold the original signals, entry times, strikes and prices fixed. Shuffle realized RT scores "
               "across movies within close year and ten-point first-ladder mean bands. One donor score per film "
               "applies to all its strikes and strategies. Recompute fees, contracts and locked cash chronologically. "
               "One-sided plus-one probabilities compare observed net dollars with the placebo. Holm correction "
               "applies separately to four portfolios and six ordered differences.",
               limitations="Conditional diagnostic only. Films may not be exchangeable within bins. Signals were "
               "trained on historical outcomes and are not refit under the null. Winner deletion removes films "
               "selected in hindsight and resizes remaining positions. Drawdown resamples four consecutive "
               "settlement-week returns in circular blocks including quiet weeks. It omits intraweek losses, "
               "open-position marks and future regime shifts.")
    out["hashes"] = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [STUDY,PANEL,Path("scripts/four_shuffle.py"),Path("scripts/dynamic_replay.py"),Path("scripts/veto_study.py")]}
    out["run_id"] = hashlib.sha256(json.dumps(out["hashes"],sort_keys=True).encode()).hexdigest()[:16]
    Path("data/four_shuffle.json").write_text(json.dumps(out,indent=2,allow_nan=False), encoding="utf8")
    print(out["run_id"],out["movable_films"],out["weeks"])
    for r in results:
        print(r["strategy"],r["drop5"],r["dd95_pct"],r["shuffle"])


if __name__ == "__main__":
    run()

