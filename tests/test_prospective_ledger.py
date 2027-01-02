"""Paper-only controls and protected accounts. No public requests or live ledger."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import sqlite3

from scripts import four_ledger, prospective_ledger
from scripts.prospective_ledger import DAY, STRATEGIES, initialize, open_positions, record_scan, snapshot

T = 1800000000


def decision(strategy, film="A", at=T, **overrides):
    leg = dict(ticker=film+"-70", strike=70, price=.50, side="NO", fraction=.03, prob=.7, quote_ts=at)
    return dict(dict(event_id=film, title=film, strategy=strategy, close_ts=at+7*DAY,
                     meta=dict(rt_checked=True,reviews=0),legs=[leg]),**overrides)


def quotes(ts, bid, ticker="A-70", **overrides):
    return [dict(dict(ticker=ticker,quote_ts=ts,no_bid=bid),**overrides)]


def settlement(outcome, ts=T+7*DAY):
    return [dict(ticker="A-70",result=outcome,settlement_ts=ts,status="finalized")]


@pytest.fixture
def scan(tmp_path):
    def run(i, rows=(), bids=(), results=(), ts=None):
        return record_scan(str(i), T+i if ts is None else ts, rows, results,
                           tmp_path/"test.db", quotes=bids)
    return run


def start(scan):
    return scan(0,[decision(k) for k in STRATEGIES],quotes(T,.47))


def test_fresh_accounts_and_bid_marks(scan, tmp_path):
    path = tmp_path/"test.db"
    state = snapshot(path)
    assert not path.exists()
    assert state["started_ts"] is None
    assert len(state["accounts"])==4
    assert {a["cash"] for a in state["accounts"].values()}=={10000}
    s = start(scan)
    assert s == snapshot(path)
    assert s["started_ts"] == T
    assert len(open_positions(path))==4
    for a in s["accounts"].values():
        assert (a["cash"],a["locked"],a["equity"]) == (9700.36,299.64,9972.49)
        assert a["realized_pnl"] == 0
        assert a["unrealized_pnl"] == -27.51
        assert a["stale_marks"]==0
        assert len(a["history"])==1
    assert scan(0, bids=quotes(T,.1))==s
    stale = scan(1)
    assert all(a["stale_marks"]==1 and a["equity"]==9972.49 for a in stale["accounts"].values())


def test_next_fresh_positive_bid_rounded_fees_and_no_double_count(scan):
    start(scan)
    above = scan(1,bids=quotes(T+1,.21))
    assert not any(t["trigger_ts"] for t in above["trades"])
    triggered = scan(2,bids=quotes(T+2,.20))
    assert [a["pending_stops"] for a in triggered["accounts"].values()]==[0,1,1,1]
    for i,bid in enumerate([quotes(T+2,.19),quotes(T+4,0),quotes(T+5,.19,active=False)],3):
        pending = scan(i,bids=bid)
        assert all(t["status"]=="open" for t in pending["trades"])
    sold = scan(6,bids=quotes(T+6,.17))
    assert sold["accounts"]["A2"]["open_trades"]==1
    fee = (7*579*17*83+9999)//10000
    for t in sold["trades"]:
        if t["strategy"]=="A2":
            assert t["trigger_ts"] is None
            continue
        assert (t["status"],t["exit_ts"],t["exit_price"]) == ("stopped",T+6,.17)
        assert t["exit_fee"] == fee/100
        assert t["pnl"] == (579*17-fee-29964)/100
        a = sold["accounts"][t["strategy"]]
        assert a["cash"]==a["equity"]==round(10000+t["pnl"],2)
        assert a["realized_pnl"]==a["net_pnl"]==t["pnl"]
        assert a["locked"]==0
        assert a["stopped_trades"]==1
    dup = scan(7,[decision(k) for k in STRATEGIES])
    assert all(d["status"]=="duplicate" for d in dup["last_scan"]["decisions"])
    done = scan(8,results=settlement("no"),ts=T+7*DAY)
    assert done["accounts"]["A2"]["cash"]==10279.36
    for k in STRATEGIES[1:]:
        assert done["accounts"][k]["equity"]==sold["accounts"][k]["equity"]
    assert not any(t["status"]=="open" for t in done["trades"])


def test_no_sale_at_close_or_settlement(scan):
    start(scan)
    scan(1,bids=quotes(T+1,.05))
    close=T+7*DAY
    pending = scan(2,bids=quotes(close,.19),ts=close)
    assert pending["accounts"]["A2-Protected"]["pending_stops"]==1
    closed = scan(3,bids=quotes(close,.19),results=settlement("yes"),ts=close+1)
    assert all(t["status"]=="settled" and t["exit_ts"] is None for t in closed["trades"])
    assert all(a["net_pnl"]==-299.64 for a in closed["accounts"].values())


def test_recycle_only_after_exit_and_no_topselling(scan):
    start(scan)
    high = scan(1,bids=quotes(T+1,.99))
    assert all(t["status"]=="open" for t in high["trades"])
    scan(2,bids=quotes(T+2,.19))
    sale = scan(3,[decision(k,"B",T+3) for k in STRATEGIES],bids=quotes(T+3,.1))
    assert {t["qty"] for t in sale["trades"] if t["event_id"]=="B"}=={579}
    more = scan(4,[decision(k,"C",T+4) for k in STRATEGIES])
    quantities = {t["strategy"]:t["qty"] for t in more["trades"] if t["event_id"]=="C"}
    assert quantities["A2"]==579
    assert quantities["A2-Protected"]==quantities["S3-NO"]<579


def test_stop_exits_only_one_strike(scan):
    item=decision("S3-NO")
    leg=item["legs"][0]
    leg.update(fraction=.015)
    item["legs"].append(dict(leg,ticker="A-80",strike=80))
    first=scan(0,[item])
    assert first["accounts"]["S3-NO"]["locked"]<=300
    scan(1,bids=quotes(T+1,.2)+quotes(T+1,.75,"A-80"))
    sold=scan(2,bids=quotes(T+2,.3)+quotes(T+2,.9,"A-80"))
    assert {t["ticker"]:t["status"] for t in sold["trades"]}=={"A-70":"stopped","A-80":"open"}
    assert sold["accounts"]["S3-NO"]["settled_films"]==0


def test_safety_and_atomicity(scan,tmp_path):
    valid = start(scan)
    with pytest.raises(ValueError):
        scan(1,[decision("A2","B")],quotes(T+2,.17))
    assert snapshot(tmp_path/"test.db")==valid
    with pytest.raises(ValueError):
        scan(-1)
    bad = decision("A2","B")
    bad["legs"][0]["fraction"]=.04
    with pytest.raises(ValueError):
        scan(2,[bad])
    no_ml = decision("S3-NO","C")
    no_ml["legs"][0]["prob"]=.547
    out=scan(3,[decision("A2","B",meta={}),no_ml,dict(no_ml,strategy="S3-NO-6")])
    assert [t["ledger_reason"] for t in out["last_scan"]["decisions"]]==["review_gate","fee_edge","fee_edge"]


def test_concurrent_retries_and_legacy_isolation(tmp_path,scan):
    db = tmp_path/"legacy.db"
    four_ledger.record_scan("old",T,[decision("A2")],db=db)
    with pytest.raises(ValueError):
        record_scan("new",T,[],db=db)
    assert four_ledger.snapshot(db)["scans"]==1
    with ThreadPoolExecutor(3) as pool:
        states=list(pool.map(lambda _:start(scan),range(3)))
    assert states[0]==states[1]==states[2]
    assert states[0]["scans"]==1


def test_initialize_without_a_fake_scan(tmp_path,scan):
    db=tmp_path/"test.db"
    empty=snapshot(db)
    assert initialize(db)==empty
    assert initialize(db)==snapshot(db)==empty
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT sum(capital_cents) FROM accounts").fetchone()==(4_000_000,)
    state=start(scan)
    assert initialize(db)==state
    assert state["scans"]==1


def test_integer_budget_split(scan):
    item=decision("S3-NO")
    leg=item["legs"][0]
    leg.update(fraction=.01,weight=1000)
    item["legs"].append(dict(leg,ticker="A-80",strike=80,fraction=.02,weight=2000))
    first=scan(0,[item])
    assert [t["qty"] for t in first["trades"]]==[193,386]


def test_add_account_without_backfill(tmp_path,scan,monkeypatch):
    db=tmp_path/"test.db"
    original=("A2","A2-Protected","S3-NO")
    with monkeypatch.context() as m:
        m.setattr(prospective_ledger,"STRATEGIES",original)
        m.setattr(prospective_ledger,"POLICY",prospective_ledger.POLICY[:3])
        old=scan(0,[decision(s) for s in original],quotes(T,.47))
    state=initialize(db)
    assert state==initialize(db)
    new=state["accounts"].pop("S3-NO-6")
    assert state==old
    assert new["cash"]==new["equity"]==10000
    assert new["history"]==[]
    assert scan(0,[decision("S3-NO-6")])["accounts"]["S3-NO-6"]==new
    fresh=scan(1,[decision(s,at=T+1) for s in STRATEGIES])
    assert [d["status"] for d in fresh["last_scan"]["decisions"]]==["duplicate"]*3+["filled"]
    assert [h["ts"] for h in fresh["accounts"]["S3-NO-6"]["history"]]==[T+1]


def test_six_percent_film_limit(scan):
    item=decision("S3-NO-6")
    leg=item["legs"][0]
    leg.update(fraction=.03,weight=6000)
    item["legs"].append(dict(leg,ticker="A-80",strike=80))
    for s in STRATEGIES[:-1]:
        with pytest.raises(ValueError,match="film allocation"):
            scan(0,[dict(item,strategy=s)])
    leg["fraction"]=.031
    with pytest.raises(ValueError,match="film allocation"):
        scan(0,[item])
    leg["fraction"]=.03
    state=scan(0,[item])
    assert 599 < state["accounts"]["S3-NO-6"]["locked"] <= 600
