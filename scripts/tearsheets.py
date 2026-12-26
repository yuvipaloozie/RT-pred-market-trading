"""Reconcile frozen trades, attribute YES entries, and publish three matched studies."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if __package__:
    from . import dynamic_replay, overlay_replay, four_stress
else:
    import dynamic_replay, overlay_replay, four_stress

DATA = Path("data")
NAMES = ("A2", "S3-NO", "S3-2")
SEED = 42105


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    raw = path.read_bytes()
    if path.suffix in (".py", ".json"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def film_interval(frame):
    """Resample nonempty 28-day close blocks. Preserve both legs of each film."""
    blocks = frame.groupby((frame.close_ts // 86400 + 3) // 28).pnl.agg(["sum", "size"])
    ids = np.random.default_rng(SEED).integers(len(blocks), size=(10000, len(blocks)))
    means = blocks["sum"].to_numpy()[ids].sum(1) / blocks["size"].to_numpy()[ids].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


def event_stats(legs, opportunities):
    if not ((legs.snapshot_ts <= legs.entry_ts) & (legs.entry_ts < legs.label_ts)).all():
        raise ValueError("Invalid trade clock")
    np.testing.assert_allclose(legs.qty * legs.price + legs.fee, legs.stake, rtol=0, atol=1e-8)
    np.testing.assert_allclose(legs.qty * legs.win - legs.stake, legs.pnl, rtol=0, atol=1e-8)
    film = legs.groupby("event_id").agg(pnl=("pnl","sum"), stake=("stake","sum"),
        entry_ts=("entry_ts","min"), close_ts=("close_ts","max"), label_ts=("label_ts","max"))
    film = film.sort_values("label_ts")
    profit = film.pnl
    wins, losses = profit[profit>0], profit[profit<0]
    # Return on the account immediately before each film settled.
    equity = 10000 + profit.groupby(film.label_ts).sum().cumsum().shift(fill_value=0)
    returns = profit / film.label_ts.map(equity)
    cost, net = round(float(film.stake.sum()),2), round(float(profit.sum()),2)
    return dict(films=len(film), opportunities=opportunities, legs=len(legs), contracts=int(legs.qty.sum()),
        wins=len(wins), win_pct=100*len(wins)/len(film), net_pnl=net, return_pct=net/100,
        cost=cost, fees=round(float(legs.fee.sum()),2), roi_pct=100*net/cost,
        profit_factor=float(wins.sum()/-losses.sum()), mean_film=float(profit.mean()),
        mean_win=float(wins.mean()), mean_loss=float(losses.mean()), net_cents=100*net/int(legs.qty.sum()),
        mean_days=float((film.label_ts-film.entry_ts).mean()/86400), per100=100*float(profit.mean()),
        ci95=film_interval(film), event_sharpe=float(returns.mean()/returns.std()),
        per_opportunity=net/opportunities, median_film=float(profit.median()),
        best_film=float(profit.max()), worst_film=float(profit.min()))


def choices(legs):
    return {film: sorted(zip(g.entry_ts,g.ticker,g.side)) for film,g in legs.groupby("event_id")}


def side_comparison(panel, books):
    names = ("S3-NO", "S3-2")
    left,right = [pd.DataFrame(books[k]) for k in names]
    a,b = choices(left), choices(right)
    closes = panel.groupby("event_id").close_ts.min().to_dict()
    diff = four_stress.paired_blocks(closes,{k:books[k] for k in names})[0]
    answer = dict(delta_vs_no=round(float(right.pnl.sum()-left.pnl.sum()),2),
        changed_films=sum(a.get(e)!=b.get(e) for e in closes), ci95=diff["ci"],
        delta_per_opportunity=diff["mean"], blocks=diff["blocks"], paired_p=diff["p"])
    for side, group in right.groupby("side"):
        qty = int(group.qty.sum())
        est = group.prob * group.qty - group.stake
        if (est/group.qty < .03-1e-9).any():
            raise ValueError("Selected leg fails fee-adjusted edge")
        stats = dict(legs=len(group), films=int(group.event_id.nunique()), wins=int(group.win.sum()),
            pnl=round(float(group.pnl.sum()),2), cost=round(float(group.stake.sum()),2),
            est_cents=100*float(est.sum())/qty, real_cents=100*float(group.pnl.sum())/qty)
        answer.update({side.lower()+"_"+k:v for k,v in stats.items()})
    answer["yes_details"] = right[right.side=="YES"][
        ["title","strike","entry_ts","price","prob","qty","fee","pnl","win"]].to_dict("records")
    return answer


def compute():
    early, dynamic = (read(DATA/name) for name in ("early.json","dynamic.json"))
    path = DATA/"pit_store/dynamic_pure.parquet"
    if early["dynamic_run"]!=dynamic["run_id"] or digest(path)!=early["hashes"][path.as_posix()]:
        raise ValueError("Different forecast vintages")
    panel = duckdb.read_parquet(str(path)).df()
    books, stats = {}, {}
    for k in NAMES:
        source = dynamic if k=="S3-2" else early
        reference = source["trades"][k]
        simulate = overlay_replay.replay if k=="S3-NO" else dynamic_replay.replay
        summary, trades = simulate(panel, k, capital=10000)
        keys = ["event_id","ticker","entry_ts","label_ts","side","qty","price","fee","pnl","equity"]
        pd.testing.assert_frame_equal(pd.DataFrame(reference)[keys],pd.DataFrame(trades)[keys],check_exact=True)
        books[k] = trades
        stats[k] = event_stats(pd.DataFrame(trades),panel.event_id.nunique())
        if stats[k]["net_pnl"] != summary["net_pnl"]:
            raise ValueError("Ledger does not balance")
    return dict(events=stats, comparison=side_comparison(panel,books),
                early_run=early["run_id"],dynamic_run=dynamic["run_id"])


def publish():
    report = compute()
    paths = [DATA/name for name in ("early.json","dynamic.json","daily_marks.json","edge_frequency.json")]
    for name in ("daily_marks","edge_frequency","tearsheets","dynamic_replay","overlay_replay","four_stress"):
        paths.append(Path("scripts")/(name+".py"))
    for path in paths[2:4]:
        source = read(path)
        for field in ("early_run","dynamic_run"):
            if source.get(field)!=report[field]:
                raise ValueError(f"Refresh {path} for {field}")
    report["hashes"] = {p.as_posix():digest(p) for p in paths}
    report["run_id"] = hashlib.sha256(json.dumps(report["hashes"],sort_keys=True).encode()).hexdigest()[:16]
    (DATA/"tearsheets.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Tearsheets",report["run_id"])


if __name__=="__main__":
    publish()
