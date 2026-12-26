"""Reconstruct UTC balances from orders and payouts. Optional CSV export for review."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import daily_marks, exit_engine, exit_study, read_exits
else:
    import daily_marks, exit_engine, exit_study, read_exits


def reconstruct(book, original, bars, dates):
    days = pd.to_datetime(dates, utc=True)
    start = int(days[0].timestamp())//86400
    ledger = np.zeros((len(days), 4))
    expected = {t["ticker"]:t for t in original}
    for t in book:
        tick = t["ticker"]
        prior = expected.pop(tick)
        for key in ("side", "entry_ts", "price", "label_ts", "strike", "event_id", "win"):
            if t[key]!=prior[key]:
                raise ValueError(f"Changed entry {tick} {key}")
        a,b = [t[key]//86400-start for key in ("entry_ts","label_ts")]
        sale = t["exit_ts"]
        n = t["qty"]
        q = t["exit_qty"]
        if not (0 <= q <= n and 0 <= a <= b < len(days) and bool(sale)==bool(q)):
            raise ValueError(f"Exit quantity or dates for {tick}")
        proceeds = 0
        if q:
            if not (t["entry_ts"] < t["trigger_ts"] <= sale < min(t["close_ts"],t["label_ts"])):
                raise ValueError(f"Invalid sale timing {tick}")
            bid,ask = bars[tick][1][sale]
            price = bid if t["side"]=="YES" else 1-ask
            if abs(price-t["exit_price"])>1e-7 or price<=0:
                raise ValueError(f"Sale away from bid {tick}")
            proceeds = round(price*q-t["exit_fee"],2)
            ledger[sale//86400-start,1] += proceeds
        payout = (n-q)*t["win"]
        cost = round(t["price"]*n+t["fee"],2)
        if abs(payout+proceeds-cost-t["pnl"])>.001:
            raise ValueError(f"Double count or missing cash flow {tick}")
        ledger[a,0] += cost
        ledger[b,2] += payout
        for j in range(a,b):
            end = (j+start+1)*86400-1
            leaves = n-q if sale and sale<=end else n
            if leaves:
                ledger[j,3] += leaves*daily_marks.mark(bars[tick],end,t)[0]
    if expected:
        raise ValueError("Missing trades")
    df = pd.DataFrame(ledger,columns=["purchases","sales","payouts","open_mid"])
    df["date"] = dates
    df["cash"] = (10000+(df.sales+df.payouts-df.purchases).cumsum()).round(2)
    df["nav"] = (df.cash+df.open_mid).round(6)
    if df.cash.min()<0 or df.open_mid.iloc[-1]!=0:
        raise ValueError("Unfunded or incomplete account")
    return df.round(6)


def export(path):
    data = exit_engine.load()
    report = read_exits.load(".")
    base = {(x["strategy"],x["rule"]):x for x in report["rows"] if x["scenario"]=="base"}
    import json
    marks = json.loads(Path("data/daily_marks.json").read_bytes())
    bars = {}
    for p in daily_marks.dyn.SUPPLEMENT[1:]:
        with p.open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                bars[r["ticker"]] = r
    needed = {t["ticker"] for k in exit_study.NAMES for t in data.books[k]}
    bars = {r["ticker"]:daily_marks.ladder(r["candles"]) for r in daily_marks.dyn.combined_bars(bars)
            if r["ticker"] in needed}
    ledgers, daily = [], []
    for (name,rule), row in base.items():
        kind, threshold, _ = exit_study.RULES[rule]
        paths, trades = exit_engine.replay(data,name,kind,threshold,recycle=True,paths=True)
        df = reconstruct(trades,data.books[name],bars,marks["dates"])
        for field in ("nav","cash"):
            np.testing.assert_allclose(df[field],paths[field],rtol=0,atol=1e-6)
        if rule=="hold":
            np.testing.assert_allclose(df.nav,marks["strategies"][name]["nav"],rtol=0,atol=1e-6)
        m = daily_marks.metrics(df.nav.to_numpy(),df.cash.to_numpy(),marks["dates"])
        if abs(df.nav.iloc[-1]-10000-row["net_pnl"])>.001:
            raise ValueError((name,rule,"net"))
        for key in ("max_dd_pct","sharpe"):
            if abs(m[key]-row[key])>.0001:
                raise ValueError((name,rule,key,m[key],row[key]))
        ledgers.append(pd.DataFrame(trades).assign(strategy=name,rule=rule))
        daily.append(df.assign(strategy=name,rule=rule))
    with ZipFile(path,"w",ZIP_DEFLATED) as z:
        for k in ("rows","diagnostics","rules","scenarios"):
            z.writestr(k+".csv",pd.DataFrame(report[k]).to_csv(index=False))
        for name,frames in (("base_trades",ledgers),("base_daily",daily)):
            z.writestr(name+".csv",pd.concat(frames,ignore_index=True).to_csv(index=False))
    print(report["run_id"],len(base),"base account paths independently reconciled",path)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    export(parser.parse_args().path)
