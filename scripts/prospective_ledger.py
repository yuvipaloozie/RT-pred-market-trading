"""Prospective paper accounts. All orders are simulated, in integer cents.

Entry signals come from the scanner. A protected leg observes a 60% decline
from its purchase price, then sells once on a later fresh positive bid. Open
balances are marked at the bid, while order budgets use realized equity.
"""
from collections import defaultdict
from contextlib import closing, contextmanager
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

if __package__:
    from .four_ledger import CAPITAL, DAY, SCHEMA, _dump, _fill, _num, _settle, _ts
else:
    from four_ledger import CAPITAL, DAY, SCHEMA, _dump, _fill, _num, _settle, _ts

DB = Path(__file__).resolve().parents[1] / "data/prospective_paper.sqlite3"
APP_ID = 0x52545031  # RTP1. Refuse to mix in any earlier paper cohort.
POLICY = (
    ("A2", CAPITAL, None, None),
    ("A2-Protected", CAPITAL, 60, None),
    ("S3-NO", CAPITAL, 60, 50),
    ("S3-NO-6", CAPITAL, 60, 50),
)
STRATEGIES = tuple(row[0] for row in POLICY)
# Maximum per leg and per film, in the replay's 1/100,000 units.
S3_CAPS = {"S3-NO": 3000, "S3-NO-6": 6000}
TABLES = SCHEMA + (
    """CREATE TABLE IF NOT EXISTS accounts(
         strategy TEXT PRIMARY KEY, capital_cents INTEGER NOT NULL, stop_pct INTEGER, kelly_pct INTEGER)""",
    """CREATE TABLE IF NOT EXISTS bids(
         ticker TEXT, scan_id TEXT REFERENCES scans(scan_id), quote_ts INTEGER NOT NULL,
         price INTEGER CHECK(price BETWEEN 0 AND 100), PRIMARY KEY(ticker,quote_ts))""",
    """CREATE TABLE IF NOT EXISTS triggers(
         strategy TEXT, ticker TEXT, scan_id TEXT REFERENCES scans(scan_id),
         trigger_ts INTEGER, price INTEGER, PRIMARY KEY(strategy,ticker),
         FOREIGN KEY(strategy,ticker) REFERENCES fills(strategy,ticker))""",
    """CREATE TABLE IF NOT EXISTS sales(
         strategy TEXT, ticker TEXT, scan_id TEXT REFERENCES scans(scan_id),
         exit_ts INTEGER, price INTEGER, fee INTEGER, PRIMARY KEY(strategy,ticker),
         FOREIGN KEY(strategy,ticker) REFERENCES triggers(strategy,ticker))""",
    """CREATE TABLE IF NOT EXISTS history(
         scan_id TEXT REFERENCES scans(scan_id), strategy TEXT, equity INTEGER,
         cash INTEGER, PRIMARY KEY(scan_id,strategy))""",
)


def _positions(con, latest):
    if not latest:
        return []
    trades = []
    for row in con.execute("""
        SELECT f.details, f.qty, f.price, f.fee, r.result, r.settlement_ts,
               b.scan_id, b.quote_ts, b.price, h.trigger_ts, h.price, x.exit_ts, x.price, x.fee
        FROM fills f LEFT JOIN results r USING(ticker)
        LEFT JOIN triggers h ON h.strategy=f.strategy AND h.ticker=f.ticker
        LEFT JOIN sales x ON x.strategy=f.strategy AND x.ticker=f.ticker
        LEFT JOIN bids b ON b.ticker=f.ticker AND b.quote_ts=(
           SELECT MAX(quote_ts) FROM bids WHERE ticker=f.ticker)
        ORDER BY f.entry_ts DESC, f.rowid"""):
        rec, qty, price, fee, result, settled, scan, ts, bid, trigger, level, exit_ts, sale, cost = row
        details = json.loads(rec)
        stake = qty*price + fee
        if exit_ts:
            status, payout = "stopped", sale*qty-cost
        elif result:
            status, payout = "settled", 100*qty*int(result=="no")
        else:
            status, payout = "open", None
        # A missing first quote leaves the order at its entry price, net of entry fees.
        marked = price if bid is None else bid
        pnl = payout-stake if payout is not None else None
        trades.append(dict(details, qty=qty, price=price/100, fee=fee/100, stake=stake/100,
            status=status, result=result, settlement_ts=settled,
            trigger_ts=trigger, trigger_price=level/100 if trigger else None, exit_ts=exit_ts,
            exit_price=sale/100 if exit_ts else None, exit_fee=(cost or 0)/100,
            mark=marked/100 if status=="open" else None, mark_ts=ts if status=="open" else None,
            mark_stale=status=="open" and scan!=latest,
            unrealized_pnl=(marked*qty-stake)/100 if status=="open" else 0,
            payout=payout/100 if payout is not None else None,
            pnl=pnl/100 if pnl is not None else None, win=int(pnl>0) if pnl is not None else None))
    return trades


def _cash(trades, before=None):
    """A decision cannot spend a payout or sale at the same instant."""
    equity, locked = CAPITAL, 0
    for t in trades:
        ts = t["exit_ts"] or t["settlement_ts"]
        if ts and (before is None or ts < before):
            equity += round(100*t["pnl"])
        else:
            locked += round(100*t["stake"])
    return equity, equity-locked


def _account(strategy, trades, decisions, history):
    opened = [t for t in trades if t["status"]=="open"]
    films = {t["event_id"] for t in trades}
    active = {t["event_id"] for t in opened}
    pnl = defaultdict(int)
    for t in trades:
        if t["status"]!="open":
            pnl[t["event_id"]] += round(100*t["pnl"])
    realized, cash = _cash(trades)
    equity = cash + sum(round(100*t["mark"])*t["qty"] for t in opened)
    peak, dd = CAPITAL, 0.
    for point in history:
        value = round(point["equity"]*100)
        peak = max(value, peak)
        dd = max(dd,100*(peak-value)/peak)
    wins = sum(t["win"] or 0 for t in trades)
    closed = len(trades)-len(opened)
    skipped = {d["event_id"] for d in decisions if d["status"]=="skipped"}-films
    if cash<0 or realized-CAPITAL!=sum(pnl.values()):
        raise ValueError("Unreconciled account")
    return dict(strategy=strategy, capital=CAPITAL/100, equity=equity/100, cash=cash/100,
        locked=(realized-cash)/100, net_pnl=(equity-CAPITAL)/100,
        realized_pnl=(realized-CAPITAL)/100, unrealized_pnl=(equity-realized)/100,
        return_pct=100*(equity-CAPITAL)/CAPITAL, max_dd_pct=dd, films=len(films),
        open_films=len(active), settled_films=len(films-active),
        film_wins=sum(pnl[e]>0 for e in films-active), n_trades=len(trades),
        open_trades=len(opened), settled_trades=closed, wins=wins, losses=closed-wins,
        stopped_trades=sum(t["status"]=="stopped" for t in trades),
        pending_stops=sum(bool(t["trigger_ts"]) for t in opened),
        stale_marks=sum(t["mark_stale"] for t in opened),
        contracts=sum(t["qty"] for t in trades),
        fees=sum(round(100*(t["fee"]+t["exit_fee"])) for t in trades)/100,
        abstentions=len(skipped), history=history)


def _snapshot(con=None):
    decisions, histories, trades = [], defaultdict(list), []
    latest, started, count = None, None, 0
    if con:
        started,count = con.execute("SELECT MIN(ts),COUNT(*) FROM scans").fetchone()
        decisions = [json.loads(x[0]) for x in con.execute(
            "SELECT payload FROM decisions JOIN scans USING(scan_id) ORDER BY seq DESC, decisions.rowid")]
        last = con.execute("SELECT scan_id,ts,metadata FROM scans ORDER BY seq DESC LIMIT 1").fetchone()
        if last:
            latest = dict(scan_id=last[0],ts=last[1],meta=json.loads(last[2]),
                          decisions=[d for d in decisions if d["scan_id"]==last[0]])
            trades = _positions(con,last[0])
        for scan, ts, k, equity, cash in con.execute("""
            SELECT scan_id,ts,strategy,equity,cash FROM history JOIN scans USING(scan_id) ORDER BY seq"""):
            histories[k].append(dict(scan_id=scan, ts=ts, equity=equity/100, cash=cash/100,
                                     net_pnl=(equity-CAPITAL)/100))
    accounts = {k:_account(k,[t for t in trades if t["strategy"]==k],
                             [d for d in decisions if d["strategy"]==k],histories[k]) for k in STRATEGIES}
    return dict(accounts=accounts,trades=trades,decisions=decisions,last_scan=latest,
                scans=count,started_ts=started)


def _owned(con):
    return con.execute("PRAGMA application_id").fetchone()[0] == APP_ID


def snapshot(db=DB):
    path = Path(db)
    if not path.exists():
        return _snapshot()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=20)) as con:
        con.execute("BEGIN")
        if not _owned(con):
            if not con.execute("SELECT 1 FROM sqlite_master").fetchone():
                return _snapshot()
            raise ValueError("Wrong paper database")
        return _snapshot(con)


def open_positions(db=DB):
    return [t for t in snapshot(db)["trades"] if t["status"]=="open"]


def _entries(con, scan_id, now, decisions):
    # Existing sales settle into cash only on a later decision. Reserve each
    # accepted order immediately, including when two films arrive together.
    trades = _positions(con,scan_id)
    balances = {k:_cash([t for t in trades if t["strategy"]==k],now) for k in STRATEGIES}
    for item in decisions:
        d = dict(item,scan_id=scan_id,entry_ts=now,status="skipped")
        s, event = d["strategy"],d["event_id"]
        if s not in STRATEGIES or not event:
            raise ValueError("Unknown paper account or film")
        meta = d.setdefault("meta",{})
        close = _ts(d["close_ts"])
        legs, fills = d.setdefault("legs",[]), []
        if con.execute("SELECT 1 FROM fills WHERE strategy=? AND event_id=?",(s,event)).fetchone():
            d.update(status="duplicate",reason="already_entered")
        elif not legs:
            d["reason"] = d.get("reason") or "no_signal"
        elif not 5*DAY <= close-now <= 14*DAY:
            d["reason"] = "outside_window"
        elif not meta.get("rt_checked") or meta.get("reviews")!=0 or meta.get("festival"):
            d["reason"] = "review_gate"
        elif any(now-_ts(t["quote_ts"])>DAY for t in legs):
            d["reason"] = "stale_quote"
        else:
            cap = S3_CAPS.get(s, 3000)
            weights = [_num(t["fraction"]) for t in legs]
            if (len(legs)>2 or len({t["strike"] for t in legs})!=len(legs)
                    or min(weights)<=0 or sum(weights)>Decimal(cap)/100000+Decimal("1e-15")):
                raise ValueError("Invalid film allocation")
            equity,cash = balances[s]
            available = min(cash,equity*cap//100000)
            limits = [available]*len(legs)
            if all("weight" in leg for leg in legs):
                # Match the replay's two integer floors: first the film, then the split.
                raw = [leg["weight"] for leg in legs]
                if any(type(w) is not int or not 0<w<=cap for w in raw):
                    raise ValueError("Invalid allocation weight")
                total = sum(raw)
                budget = min(cash,equity*min(total,cap)//100000)
                limits = [budget*w//total for w in raw]
            reasons = []
            for leg,limit in zip(legs,limits):
                fill,reason = _fill(con,d,leg,equity,min(limit,available),now)
                reasons.append(reason)
                if fill:
                    cost = fill[5]*fill[6]+fill[7]
                    available -= cost
                    cash -= cost
                    fills.append(fill)
            balances[s] = equity,cash
            d.update(leg_reasons=reasons,reason=reasons[0])
            if fills:
                d.update(status="filled",reason="filled" if len(fills)==len(legs) else "partial_fill")
        d["ledger_reason"] = d["reason"]
        if item.get("reason"):
            d["reason"] = item["reason"]
        con.execute("INSERT INTO decisions VALUES(?,?,?,?)",(scan_id,s,event,_dump(d)))
        con.executemany("INSERT INTO fills VALUES(?,?,?,?,?,?,?,?,?)",fills)


def _observe(con, scan_id, now, quotes):
    current = defaultdict(list)
    for t in _positions(con,scan_id):
        if t["status"]=="open":
            current[t["ticker"]].append(t)
    seen = set()
    for q in quotes:
        ticker = q["ticker"]
        if ticker not in current or not q.get("active",True) or q.get("no_bid") is None:
            continue
        if ticker in seen:
            raise ValueError("Two bids for one contract in the same scan")
        seen.add(ticker)
        ts, bid = _ts(q["quote_ts"]), 100*_num(q["no_bid"])
        if ts>now or bid!=int(bid) or not 0<=bid<=100:
            raise ValueError("Invalid paper bid")
        bid = int(bid)
        if now-ts>DAY or (q.get("close_ts") and now>=_ts(q["close_ts"])):
            continue
        latest = con.execute("SELECT MAX(quote_ts) FROM bids WHERE ticker=?",(ticker,)).fetchone()[0]
        if latest and ts<=latest:
            continue
        eligible = [t for t in current[ticker] if now<t["close_ts"] and ts>=t["quote_ts"]]
        if not eligible:
            continue
        con.execute("INSERT INTO bids VALUES(?,?,?,?)",(ticker,scan_id,ts,bid))
        for t in eligible:
            k = t["strategy"]
            if k=="A2" or not bid or ts<=t["entry_ts"]:
                continue
            if t["trigger_ts"]:
                if ts>t["trigger_ts"]:
                    fee = (7*t["qty"]*bid*(100-bid)+9999)//10000
                    con.execute("INSERT INTO sales VALUES(?,?,?,?,?,?)",(k,ticker,scan_id,ts,bid,fee))
            elif 5*bid<=2*round(100*t["price"]):
                con.execute("INSERT INTO triggers VALUES(?,?,?,?,?)",(k,ticker,scan_id,ts,bid))


@contextmanager
def _transaction(db):
    Path(db).parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(db,timeout=20)) as con, con:
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("BEGIN IMMEDIATE")
        if not _owned(con):
            if con.execute("SELECT 1 FROM sqlite_master").fetchone():
                raise ValueError("Wrong paper database")
            con.execute(f"PRAGMA application_id={APP_ID}")
        for statement in TABLES:
            con.execute(statement)
        con.executemany("INSERT OR IGNORE INTO accounts VALUES(?,?,?,?)", POLICY)
        if set(con.execute("SELECT * FROM accounts"))!=set(POLICY):
            raise ValueError("Paper cohort settings changed")
        yield con


def initialize(db=DB):
    """Add missing accounts without inventing quotes, scans or history."""
    with _transaction(db) as con:
        return _snapshot(con)


def record_scan(scan_id, now_ts, decisions, settlements=(), db=DB, metadata=None, quotes=()):
    """Atomically record one scan. Missing or zero bids never execute a sale."""
    now = _ts(now_ts)
    if not isinstance(scan_id,str) or not scan_id:
        raise ValueError("Missing scan ID")
    with _transaction(db) as con:
        if con.execute("SELECT 1 FROM scans WHERE scan_id=?",(scan_id,)).fetchone():
            return _snapshot(con)
        if con.execute("SELECT 1 FROM scans WHERE ts>?",(now,)).fetchone():
            raise ValueError("Out-of-order scan")
        _settle(con,settlements,now)
        con.execute("INSERT INTO scans(scan_id,ts,metadata) VALUES(?,?,?)",(scan_id,now,_dump(metadata or {})))
        _entries(con,scan_id,now,decisions)
        _observe(con,scan_id,now,quotes)
        trades = _positions(con,scan_id)
        for k in STRATEGIES:
            account = _account(k,[t for t in trades if t["strategy"]==k],[],[])
            con.execute("INSERT INTO history VALUES(?,?,?,?)",
                        (scan_id,k,round(account["equity"]*100),round(account["cash"]*100)))
        return _snapshot(con)
