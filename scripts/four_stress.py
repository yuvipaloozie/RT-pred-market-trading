"""Supplemental comparisons for the frozen early study. No refitting or live orders."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import duckdb
import numpy as np

from rt_quant.backtest.phase6 import order
if __package__:
    from . import dynamic_replay as engine
    from . import overlay_replay as overlay
    from .early_study import digest, read
    from .veto_study import holm
else:
    import dynamic_replay as engine
    import overlay_replay as overlay
    from early_study import digest, read
    from veto_study import holm


NAMES = ("A2","Price","S3-NO","T21")
DATA = Path("data")
PANEL = DATA/"pit_store/dynamic_pure.parquet"
PRED = DATA/"pit_store/early_predictions.parquet"
DRAWS = 10000
SEED = 82146


def simulate(panel, forecasts, name, *, slip=0, depth=100000, spread=6, window=(14,5), edge=3):
    """Restrict the opportunity set before ranking. Keep all prior labels in the fitted models."""
    filtered = panel[panel.horizon_days.between(window[1],window[0]) &
                     ((panel.yes_ask-panel.yes_bid)*100 <= spread+1e-7)]
    if name == "S3-NO":
        return overlay.replay(filtered,name,depth=depth,slip=slip)
    if name != "A2":
        # The archive stores forecasts only on the two nearest original NO
        # candidates. A stricter spread rejects legs without adding new ones.
        p = forecasts.no_ask
        ok = (forecasts.n_train<20) | ((1-forecasts[name]-p-.07*p*(1-p))*100 >= edge-1e-7)
        keys = ["ticker","entry_ts"]
        filtered = filtered.merge(forecasts.loc[ok, keys],on=keys,validate="one_to_one")
    return engine.replay(filtered,"A2",depth=depth,slip=slip)


def film_pnl(book):
    amounts = defaultdict(int)
    for t in book:
        amounts[t["event_id"]] += round(100*t["pnl"])
    return amounts


def paired_blocks(closes, books, draws=DRAWS):
    """Paired differences on realized ledgers. Keep each film's legs together."""
    groups = defaultdict(list)
    for event, close in closes.items():
        groups[(int(close)//86400+3)//28].append(event)
    groups = [groups[key] for key in sorted(groups)]
    sizes = np.array([len(events) for events in groups])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(groups),size=(draws,len(groups)))
    count = sizes[idx].sum(axis=1)
    flips = rng.choice([-1,1],size=(draws,len(groups)))
    tests = []
    for control, variant in combinations(books,2):
        a,b = film_pnl(books[control]),film_pnl(books[variant])
        diff = np.array([sum(b[e]-a[e] for e in events) for events in groups],dtype=np.int64)
        sample = diff[idx].sum(axis=1)/count/100
        exceed = int((abs(flips@diff) >= abs(diff.sum())).sum())
        tests.append(dict(strategy=variant,control=control,films=len(closes),blocks=len(groups),
            mean=float(diff.sum()/len(closes)/100),ci=np.quantile(sample,[.025,.975]).tolist(),
            p=(exceed+1)/(draws+1)))
    holm(tests,"p","p_holm")
    return tests


def random_strikes(panel, book, draws=DRAWS):
    """Conditional placebo. Preserve film, time, leg count and actual dollars at risk.

    Randomize among valid NO quotes, without replacement. The alternative
    spends no more than the actual leg, with fresh whole quantity and fee.
    These are conditional dollar comparisons, never compounded paths.
    """
    pool, chosen = defaultdict(list), defaultdict(list)
    for r in panel.itertuples(index=False):
        c = engine._candidate(r, True)
        if c:
            pool[r.event_id,r.entry_ts].append((r.ticker,c[-1],1-int(r.outcome_yes)))
    for t in book:
        chosen[t["event_id"],t["entry_ts"]].append(t)
    rng = np.random.default_rng(SEED)
    total = np.zeros(draws,dtype=np.int64)
    varying = 0
    for key,legs in sorted(chosen.items()):
        choices = sorted(pool[key])
        n = len(choices)
        if not 1 <= len(legs) <= n or not {t["ticker"] for t in legs} <= {r[0] for r in choices}:
            raise ValueError("Missing eligible alternatives")
        # A permutation is uniform even when the two leg budgets differ.
        indices = rng.random((draws,n)).argsort(axis=1)[:,:len(legs)]
        options = []
        for j,t in enumerate(legs):
            budget = round(t["stake"]*100)
            values = []
            for ticker,price,win in choices:
                qty,fee = order(budget,price,100000)
                values.append(qty*(100*win-price)-fee)
                if ticker==t["ticker"] and values[-1]!=round(100*t["pnl"]):
                    raise ValueError("Placebo failed to reconstruct selected trade")
            options.append(values)
            total += np.array(values)[indices[:,j]]
        varying += int(n>len(legs) or (n==2 and len(legs)==2 and
                       options[0][0]+options[1][1]!=options[0][1]+options[1][0]))
    observed = sum(film_pnl(book).values())
    return dict(films=len(chosen),choice_or_size_alternative=varying,actual=observed/100,
        random_mean=float(total.mean()/100),difference=float((observed-total.mean())/100),
        random_range95=np.quantile(total/100,[.025,.975]).tolist(),
        share_random_at_least_actual=float((total>=observed).mean()))


def run():
    reference = read(DATA/"early.json")
    for path in (PANEL,PRED):
        if digest(path)!=reference["hashes"][path.as_posix()]:
            raise ValueError("Frozen input changed: "+str(path))
    panel = duckdb.read_parquet(str(PANEL)).df().sort_values(["entry_ts","event_id","strike"])
    pred = duckdb.read_parquet(str(PRED)).df()
    if (pred.last_label>=pred.entry_ts).any() or pred.duplicated(["ticker","entry_ts"]).any():
        raise ValueError("Late or duplicate forecasts")
    old = {s:reference["trades"][s] for s in NAMES}
    matched = set.intersection(*(set(film_pnl(b)) for b in old.values()))
    cold = {t["event_id"] for s in ("Price","T21") for t in old[s] if t["n_train"]<20}
    dates = panel.groupby("event_id").close_ts.min().to_dict()
    scenarios = {"base":{}, **{f"slip_{i}c":dict(slip=i) for i in (1,2,3,5)},
        "depth_100":dict(depth=100), "depth_250":dict(depth=250),
        "depth_100_slip_2c":dict(depth=100,slip=2),
        "depth_100_slip_5c":dict(depth=100,slip=5),
        "spread_4c":dict(spread=4),"spread_2c":dict(spread=2),
        "window_10_5":dict(window=(10,5)), "window_14_7":dict(window=(14,7)),
        "edge_1c":dict(edge=1), "edge_5c":dict(edge=5)}
    output = dict(early_run=reference["run_id"], seed=SEED, draws=DRAWS,
        hashes={p.as_posix():digest(p) for p in (PANEL,PRED,DATA/"early.json",
            Path("scripts/four_stress.py"),Path("scripts/dynamic_replay.py"),Path("scripts/overlay_replay.py"),
            Path("scripts/veto_study.py"),Path("src/rt_quant/backtest/phase6.py"))},
        opportunities=len(dates), shared_films=len(matched), cold_films=len(cold),
        scenarios={},paired={},placebos={},
        method="Frozen predictions. Common films are an ex-post selection diagnostic. "
               "Paired 28-day blocks retain all legs and abstentions, resampling realized dollars without refit. "
               "Holm correction within each six-pair family. The strike placebo fixes entry dates and actual leg budgets.")
    for name, settings in scenarios.items():
        for cohort, subset in [("all",set(dates)),("matched",matched),("excluding_warmup",set(dates)-cold)]:
            if cohort=="matched" and name not in ("base","slip_2c","depth_100","depth_100_slip_2c"):
                continue
            if cohort=="excluding_warmup" and name!="base":
                continue
            frame = panel[panel.event_id.isin(subset)]
            key = f"{cohort}/{name}"
            books = {}
            stats = output["scenarios"][key] = {}
            for s in NAMES:
                if "edge" in settings and s not in ("Price","T21"):
                    continue
                r,book = simulate(frame,pred,s,**settings)
                books[s] = book
                stats[s] = {k:r[k] for k in ("films","n_trades","net_pnl","max_dd_pct","contracts","peak_locked")}
                stats[s]["fees"] = round(sum(t["fee"] for t in book),2)
                if key=="all/base":
                    def fingerprint(ledger):
                        return [(t["event_id"],t["entry_ts"],t["ticker"],t["qty"],t["fee"],t["pnl"],t["equity"]) for t in ledger]
                    if fingerprint(old[s])!=fingerprint(book):
                        raise ValueError("Does not reproduce "+s)
                    output["placebos"][s] = random_strikes(frame,book)
            if name in ("base","slip_2c"):
                output["paired"][key] = paired_blocks({e:dates[e] for e in sorted(subset)},books)
            print(key, [(s,r["films"],r["net_pnl"]) for s,r in stats.items()],flush=True)
    (DATA/"four_stress.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
