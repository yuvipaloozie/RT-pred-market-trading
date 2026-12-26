"""Paired early-exit experiments with the original entries and a hold control."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .tearsheets import DATA, NAMES, digest, read
    from .four_stress import SEED, DRAWS, holm
else:
    from tearsheets import DATA, NAMES, digest, read
    from four_stress import SEED, DRAWS, holm


RULES = {
    "hold": ("hold", 0, "Hold to settlement"),
    **{f"stop{v}": ("stop", v, f"Stop −{v}¢") for v in (10, 15, 20, 25, 30, 35)},
    **{f"relative{v}": ("relative", v, f"Stop −{v}%") for v in (25, 40, 50, 60)},
    **{f"profit{v}": ("profit", v, f"Take profit +{v}¢") for v in (15, 25, 35)},
    **{f"high{v}": ("high", v, f"Sell at {v}¢") for v in (85, 90, 95)},
    **{f"trail{v}": ("trail", v, f"Trail by {v}¢") for v in (10, 15, 20)},
    **{f"time{v}": ("time", v, f"Sell at T−{v}d") for v in (3, 2, 1)},
    "ev": ("ev", 0, "Entry fair value"),
    "refresh": ("refresh", 0, "Updated fair value"),
    "partial20": ("partial", 20, "Sell half at +20¢"),
    "film30": ("film", 30, "Film stop −30¢"),
}

SCENARIOS = {
    "base": ({}, "Recycled"),
    "frozen": (dict(recycle=False), "Original sizes"),
    **{f"slip{v}": (dict(slip=v), f"{v}¢ worse") for v in (1, 2, 5)},
    "depth100": (dict(depth=100), "100 per strike"),
    "thin": (dict(depth=100, slip=2), "100 per strike + 2¢ worse"),
    "delay": (dict(delay=3), "Third bid"),
}


def film_profits(book):
    net = defaultdict(int)
    for trade in book:
        net[trade["event_id"]] += round(trade["pnl"] * 100)
    return dict(net)


def cohort_dates(books):
    first = {}
    for book in books.values():
        for t in book:
            e, ts = t["event_id"], int(t["entry_ts"])
            first[e] = min(ts, first.get(e, ts))
    median = sorted(first.values())[len(first)//2]
    return first, median//86400 * 86400


def paired(hold, other, dates, cutoff, draws=DRAWS):
    """Paired cents by film. Resample historical differences without replaying the path."""
    reference, current = film_profits(hold), film_profits(other)
    if current.keys() != reference.keys():
        raise ValueError("Exit changed the entry cohort")
    deltas = {e: current[e] - reference[e] for e in current}
    blocks = defaultdict(list)
    for e, cents in deltas.items():
        blocks[(dates[e]//86400+3)//28].append(cents)
    groups = [blocks[k] for k in sorted(blocks)]
    sizes = np.array([len(g) for g in groups])
    net = np.array([sum(g) for g in groups], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(groups), size=(draws, len(groups)))
    sample = net[idx].sum(axis=1)/sizes[idx].sum(axis=1)/100
    flipped = rng.choice([-1, 1], size=idx.shape) @ net
    exceed = int((abs(flipped) >= abs(net.sum())).sum())
    early = [d for e, d in deltas.items() if dates[e] < cutoff]
    total = sum(deltas.values())
    top3 = sorted((d for d in deltas.values() if d > 0), reverse=True)[:3]
    return dict(films=len(current), blocks=len(groups), mean_delta=total/len(current)/100,
                ci95=np.quantile(sample, [.025, .975]).tolist(), p=(1+exceed)/(draws+1),
                early_films=len(early), late_films=len(current)-len(early),
                early_delta=sum(early)/100, late_delta=(total-sum(early))/100,
                drop_top3_delta=(total-sum(top3))/100)


def placebo(bids, frozen, rule, draws=DRAWS):
    """Timing-only placebo conditional on sold legs. Sample a common bid percentile per film."""
    rng = np.random.default_rng(SEED)
    ranks = {}
    sampled = np.zeros(draws, dtype=np.int64)
    actual = 0
    for t in frozen:
        q = t["exit_qty"]
        if not q:
            continue
        prices = [p for ts,p in bids[t["ticker"],t["side"]]
                  if t["entry_ts"] < ts < min(t["close_ts"],t["label_ts"]) and p > 0]
        if rule not in ("time", "film"):
            prices = prices[1:]  # leave at least one bid to observe the trigger
        if not prices:
            raise ValueError("Sold without an eligible bid")
        price = np.array(prices, dtype=np.int64)
        fees = (7*q*price*(100-price)+9999)//10000
        outcome = q*(price-100*t["win"]) - fees
        realised = round(100*(q*(t["exit_price"]-t["win"])-t["exit_fee"]))
        if realised not in outcome:
            raise ValueError(f"Timing placebo cannot recover {t['ticker']}")
        actual += realised
        event = t["event_id"]
        if event not in ranks:
            ranks[event] = rng.random(draws)
        sampled += outcome[(ranks[event]*len(outcome)).astype(int)]
    return dict(placebo_mean=float(sampled.mean()/100),
                placebo_ci95=np.quantile(sampled/100, [.025, .975]).tolist(),
                placebo_p=(1+int((sampled >= actual).sum()))/(draws+1),
                placebo_actual=actual/100)


def snapshot(name, rule, scenario, metrics, trades, hold):
    keys = ("net_pnl","ending_equity","sharpe","max_dd_pct","capital_days","contracts",
            "exit_fees","entry_fees","triggered","exit_qty","peak_exposure_pct","films","n_trades")
    item = {k: metrics[k] for k in keys}
    base = sum(film_profits(hold).values())
    final = sum(film_profits(trades).values())
    if final != round(metrics["net_pnl"]*100):
        raise ValueError("Exit ledger did not reconcile")
    def signature(book):
        return sorted((t["ticker"], t["entry_ts"], t["side"], t["price"]) for t in book)
    if signature(hold) != signature(trades):
        raise ValueError(f"Entry mismatch {name} {rule} {scenario}")
    item.update(strategy=name, rule=rule, scenario=scenario,
                return_pct=final/10000, delta=(final-base)/100, mean_days=metrics["avg_days"],
                exit_legs=metrics["exited"], winners_sold=sum(int(t["win"]) for t in trades if t["exit_qty"]))
    return item

def run():
    if __package__:
        from . import exit_engine as engine
    else:
        import exit_engine as engine
    data = engine.load()
    daily = read(DATA/"daily_marks.json")
    dates, cutoff = cohort_dates(data.books)
    rows, diagnostics = [], []
    for name in NAMES:
        hold = data.books[name]
        mid = daily["strategies"][name]["metrics"]["mid"]
        for rid, (rule, threshold, _) in RULES.items():
            for sid, (kwargs, _) in SCENARIOS.items():
                metrics, trades = engine.replay(data, name, rule, threshold, **kwargs)
                row = snapshot(name, rid, sid, metrics, trades, hold)
                rows.append(row)
                if rid == "hold":
                    if row["delta"] or any(abs(row[k]-mid[k])>1e-6 for k in ("sharpe","max_dd_pct")):
                        raise ValueError(f"Hold mismatch {name}")
                elif sid == "base":
                    test = dict(strategy=name, rule=rid, **paired(hold, trades, dates, cutoff))
                    diagnostics.append(test)
                elif sid == "frozen":
                    test.update(placebo(data.bids, trades, rule))
                    if test["placebo_actual"] != row["delta"]:
                        raise ValueError("Frozen leg attribution differs from account")
            print(name, rid, rows[-len(SCENARIOS)]["net_pnl"], flush=True)
    holm(diagnostics, "p", "p_holm")
    holm(diagnostics, "placebo_p", "placebo_p_holm")
    paths = [DATA/f"{n}.json" for n in ("early","dynamic","daily_marks")]
    paths += [Path("scripts")/f"{n}.py" for n in ("exit_study","exit_engine","daily_marks","dynamic_inputs",
              "four_stress","veto_study","dynamic_replay","overlay_replay","sizing_grid")]
    paths += [Path("src/rt_quant/backtest/phase6.py"), DATA/"pit_store/dynamic_pure.parquet"]
    hashes = {p.as_posix(): digest(p) for p in paths}
    panel = "data/pit_store/dynamic_pure.parquet"
    if hashes[panel] != daily["hashes"][panel]:
        raise ValueError("Changed entry forecasts")
    for source in daily["hashes"]:
        if source.endswith(".jsonl"):
            hashes[source] = digest(Path(source))
            if hashes[source] != daily["hashes"][source]:
                raise ValueError(f"Changed quote history {source}")
    report = dict(capital=10000, early_run=daily["early_run"], dynamic_run=daily["dynamic_run"],
                  marks_run=daily["run_id"], hashes=hashes, seed=SEED, draws=DRAWS,
                  rules=[dict(id=k,label=v[-1]) for k,v in RULES.items()],
                  scenarios=[dict(id=k,label=v[-1]) for k,v in SCENARIOS.items()],
                  split_date=datetime.fromtimestamp(cutoff, timezone.utc).date().isoformat(),
                  rows=rows, diagnostics=diagnostics,
                  method="Paired realized changes versus hold by film in dollars. Use the earliest entry "
                         "across books for the 28-day blocks and the median date split. Resample blocks "
                         "for mean change per traded film. Sign flips are two-sided. Drop the three largest "
                         "positive film contributions without resizing. Random timing keeps original sizes, "
                         "sold legs and quantities, sampling a uniform eligible positive bid percentile "
                         "shared by film. Random timing compares frozen dollars versus hold using an "
                         "upper-tail test. Holm adjusts separately across all rule-account pairs per test. "
                         "All periods were used in research. No untouched test set.")
    report["run_id"] = hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    (DATA/"exit_study.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(report["run_id"], len(rows), "replays")


if __name__ == "__main__":
    run()

