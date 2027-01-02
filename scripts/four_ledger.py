"""Offline, long-NO paper ledger. No exchange credentials or order endpoints.

The scanner supplies screened signals and finalized exchange results. Assume
enough size at each quote. Depth is retained for subsequent diagnostics.
All persisted balances derive from integer-cent fills and immutable results.
"""
from collections import defaultdict
from contextlib import closing
from decimal import Decimal, ROUND_FLOOR
import json
from pathlib import Path
import sqlite3

DB = Path(__file__).resolve().parents[1]/"data/four_paper.sqlite3"
STRATEGIES = ("A2", "Price", "S3-NO", "T21")
CAPITAL = 1_000_000  # cents per independent account
DAY = 86400
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS scans(
         seq INTEGER PRIMARY KEY, scan_id TEXT UNIQUE NOT NULL, ts INTEGER NOT NULL,
         metadata TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS decisions(
         scan_id TEXT REFERENCES scans(scan_id), strategy TEXT, event_id TEXT,
         payload TEXT NOT NULL, PRIMARY KEY(scan_id,strategy,event_id))""",
    """CREATE TABLE IF NOT EXISTS fills(
         scan_id TEXT, strategy TEXT, event_id TEXT, ticker TEXT, entry_ts INTEGER,
         qty INTEGER CHECK(qty>0), price INTEGER CHECK(price BETWEEN 35 AND 92),
         fee INTEGER CHECK(fee>=0), details TEXT NOT NULL,
         PRIMARY KEY(strategy,ticker), UNIQUE(strategy,event_id,ticker),
         FOREIGN KEY(scan_id,strategy,event_id) REFERENCES decisions(scan_id,strategy,event_id))""",
    """CREATE TABLE IF NOT EXISTS results(
         ticker TEXT PRIMARY KEY, result TEXT CHECK(result IN ('yes','no')),
         settlement_ts INTEGER NOT NULL, observed_ts INTEGER NOT NULL)""",
)


def _dump(value):
    return json.dumps(value,allow_nan=False,separators=(",",":"))


def _num(value):
    x = Decimal(str(value))
    if not x.is_finite():
        raise ValueError("Nonfinite ledger input")
    return x


def _ts(value):
    t = _num(value)
    if t <= 0 or t != int(t):
        raise ValueError("Expected positive integer UTC seconds")
    return int(t)


def _account(strategy, trades, decisions):
    settled = [t for t in trades if t["status"]=="settled"]
    locked = sum(t["_stake"] for t in trades if t["status"]=="open")
    films = {t["event_id"] for t in trades}
    opened = {t["event_id"] for t in trades if t["status"]=="open"}
    pnl, changes = defaultdict(int), defaultdict(int)
    for t in settled:
        pnl[t["event_id"]] += t["_pnl"]
        changes[t["settlement_ts"]] += t["_pnl"]
    equity = peak = CAPITAL
    drawdown = 0.
    for _,delta in sorted(changes.items()):
        equity += delta
        peak = max(peak,equity)
        drawdown = max(drawdown,100*(peak-equity)/peak)
    wins = sum(t["win"] for t in settled)
    abstentions = {d["event_id"] for d in decisions if d["status"]=="skipped"}-films
    return dict(strategy=strategy,capital=CAPITAL/100,equity=equity/100,cash=(equity-locked)/100,
        locked=locked/100,net_pnl=(equity-CAPITAL)/100,return_pct=100*(equity-CAPITAL)/CAPITAL,
        max_dd_pct=drawdown,films=len(films),open_films=len(opened),settled_films=len(films-opened),
        film_wins=sum(pnl[e]>0 for e in films-opened),n_trades=len(trades),open_trades=len(trades)-len(settled),
        settled_trades=len(settled),wins=wins,losses=len(settled)-wins,
        contracts=sum(t["qty"] for t in trades),fees=sum(t["_fee"] for t in trades)/100,
        abstentions=len(abstentions))


def _snapshot(con):
    trades, decisions, latest, scans = [], [], None, 0
    if con is not None:
        scans = con.execute("SELECT count(*) FROM scans").fetchone()[0]
        decisions = [json.loads(row[0]) for row in con.execute(
            "SELECT payload FROM decisions JOIN scans USING(scan_id) ORDER BY seq DESC, decisions.rowid")]
        last = con.execute("SELECT scan_id,ts,metadata FROM scans ORDER BY seq DESC LIMIT 1").fetchone()
        if last:
            latest = dict(meta=json.loads(last[2]),scan_id=last[0],ts=last[1],
                          decisions=[d for d in decisions if d["scan_id"]==last[0]])
        for rec,qty,price,fee,result,ts in con.execute("""
                SELECT details,qty,price,fee,result,settlement_ts
                FROM fills LEFT JOIN results USING(ticker)
                ORDER BY entry_ts DESC, fills.rowid"""):
            stake = qty*price+fee
            win = int(result=="no") if result else None
            payout = qty*100*win if result else None
            pnl = payout-stake if result else None
            trades.append(dict(json.loads(rec),price=price/100,qty=qty,stake=stake/100,fee=fee/100,
                status="settled" if result else "open",result=result,settlement_ts=ts,
                payout=payout/100 if result else None,pnl=pnl/100 if result else None,win=win,
                _fee=fee,_stake=stake,_pnl=pnl))
    accounts = {s:_account(s,[t for t in trades if t["strategy"]==s],
                           [d for d in decisions if d["strategy"]==s]) for s in STRATEGIES}
    for t in trades:
        for k in ("_fee","_stake","_pnl"):
            del t[k]
    return dict(accounts=accounts,trades=trades,decisions=decisions,last_scan=latest,scans=scans)


def snapshot(db=DB):
    """Read one consistent snapshot. A dashboard read never creates a ledger."""
    path = Path(db)
    if not path.exists():
        return _snapshot(None)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=20)) as con:
        con.execute("BEGIN")
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='scans'").fetchone():
            return _snapshot(None)
        return _snapshot(con)


def open_positions(db=DB):
    return [t for t in snapshot(db)["trades"] if t["status"]=="open"]


def _settle(con, settlements, now):
    for item in settlements:
        ticker = item["ticker"]
        if item.get("status","finalized")!="finalized" or item.get("result") not in ("yes","no"):
            continue
        ts = _ts(item["settlement_ts"])
        if ts > now:
            raise ValueError("Future settlement")
        old = con.execute("SELECT result,settlement_ts FROM results WHERE ticker=?", (ticker,)).fetchone()
        if old and old != (item["result"],ts):
            raise ValueError("Conflicting settlement")
        if con.execute("SELECT 1 FROM fills WHERE ticker=? AND entry_ts>=?",(ticker,ts)).fetchone():
            raise ValueError("Settlement must follow entry")
        con.execute("INSERT OR IGNORE INTO results VALUES(?,?,?,?)",(ticker,item["result"],ts,now))


def _fill(con,d,leg,equity,available,now):
    ticker = leg["ticker"]
    if leg.get("side","NO")!="NO" or not ticker:
        raise ValueError("Expected a NO leg with a ticker")
    quote_ts = _ts(leg["quote_ts"])
    if quote_ts > now:
        raise ValueError("Future quote")
    if con.execute("SELECT 1 FROM results WHERE ticker=?",(ticker,)).fetchone():
        raise ValueError("Cannot trade a settled contract")
    price = 100*_num(leg["price"])
    if not 35 <= price <= 92 or price != int(price):
        return None,"invalid_quote"
    price = int(price)
    fraction = _num(leg["fraction"])
    budget = min(available,int((equity*fraction+Decimal("1e-9")).to_integral_value(rounding=ROUND_FLOOR)))
    # The exchange rounds the fee upwards once per order. Find the largest
    # whole quantity that fits, including that fee.
    unit = 10000*price+7*price*(100-price)
    qty = budget*10000//unit
    if qty <= 0:
        return None,"no_cash"
    fee = (7*qty*price*(100-price)+9999)//10000
    if d["strategy"] in ("S3-NO", "S3-NO-6"):
        prob = _num(leg["prob"])
        if not 0 <= prob <= 1 or prob*100*qty < (price+3)*qty+fee:
            return None,"fee_edge"
    details = dict(strategy=d["strategy"],event_id=d["event_id"],title=d["title"],
        close_ts=d["close_ts"],scan_id=d["scan_id"],entry_ts=now,quote_ts=quote_ts,
        ticker=ticker,strike=leg["strike"],side="NO",depth=leg.get("depth"),
        prob=leg.get("prob"),edge=leg.get("edge"),fraction=float(fraction))
    return (d["scan_id"],d["strategy"],d["event_id"],ticker,now,qty,price,fee,_dump(details)),"filled"


def record_scan(scan_id, now_ts, decisions, settlements=(), db=DB, metadata=None):
    """Commit one scan atomically. A repeated scan ID returns current state unchanged."""
    now = _ts(now_ts)
    if not isinstance(scan_id,str) or not scan_id:
        raise ValueError("Missing scan ID")
    Path(db).parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(db,timeout=20)) as con, con:
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("BEGIN IMMEDIATE")
        for statement in SCHEMA:
            con.execute(statement)
        if con.execute("SELECT 1 FROM scans WHERE scan_id=?",(scan_id,)).fetchone():
            return _snapshot(con)
        if con.execute("SELECT 1 FROM scans WHERE ts>?",(now,)).fetchone():
            raise ValueError("Out-of-order scan")
        _settle(con,settlements,now)
        con.execute("INSERT INTO scans(scan_id,ts,metadata) VALUES(?,?,?)",(scan_id,now,_dump(metadata or {})))
        for item in decisions:
            d = dict(item,scan_id=scan_id,entry_ts=now,status="skipped")
            meta = d.setdefault("meta",{})
            s, event = d["strategy"],d["event_id"]
            if s not in STRATEGIES or not event:
                raise ValueError("Invalid strategy or film")
            close = _ts(d["close_ts"])
            legs = d.setdefault("legs",[])
            fills = []
            if con.execute("SELECT 1 FROM fills WHERE strategy=? AND event_id=?",(s,event)).fetchone():
                d.update(status="duplicate",reason="already_entered")
            elif not legs:
                d["reason"] = d.get("reason") or "no_signal"
            elif not 5*DAY <= close-now <= 14*DAY:
                d["reason"] = "outside_window"
            elif not meta.get("rt_checked",True) or meta.get("reviews",0)!=0:
                d["reason"] = "review_gate"
            else:
                weights = [_num(t["fraction"]) for t in legs]
                if (len(legs)>2 or len({t["strike"] for t in legs})!=len(legs)
                    or min(weights)<=0 or sum(weights)>Decimal(".030000000000001")):
                    raise ValueError("Invalid film allocation")
                # Do not count payouts at the same instant as the decision.
                gain, locked = con.execute("""
                    SELECT COALESCE(SUM(CASE WHEN settlement_ts < ?
                        THEN qty*100*(result='no')-qty*price-fee ELSE 0 END),0),
                        COALESCE(SUM(CASE WHEN settlement_ts < ? THEN 0 ELSE qty*price+fee END),0)
                    FROM fills LEFT JOIN results USING(ticker) WHERE strategy=?""",(now,now,s)).fetchone()
                equity = CAPITAL+gain
                available = min(equity-locked,equity*3//100)
                reasons = []
                for leg in legs:
                    fill,reason = _fill(con,d,leg,equity,available,now)
                    reasons.append(reason)
                    if fill:
                        available -= fill[5]*fill[6]+fill[7]
                        fills.append(fill)
                d["leg_reasons"] = reasons
                d["reason"] = reasons[0]
                if fills:
                    d.update(status="filled",reason="filled" if len(fills)==len(legs) else "partial_fill")
            d["ledger_reason"] = d["reason"]
            if item.get("reason"):
                d["reason"] = item["reason"]
            con.execute("INSERT INTO decisions VALUES(?,?,?,?)",(scan_id,s,event,_dump(d)))
            con.executemany("INSERT INTO fills VALUES(?,?,?,?,?,?,?,?,?)",fills)
        return _snapshot(con)
