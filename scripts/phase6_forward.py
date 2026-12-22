"""Daily, paper-only Phase 6 observation. Run 'scan' once daily or 'report' offline.

One independent account per sleeve. The paired endpoint uses only the three
one-strike sleeves. Never reads, migrates or settles the legacy paper database.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rt_quant.backtest.phase6 import paired
from rt_quant.execution.paper_ledger import (
    PaperLedger, S3_INITIAL_BANKROLL, SLEEVE_SHADOW_1STRIKE, SLEEVE_PORT_A, SLEEVE_PORT_B,
)
from rt_quant.execution.scanner import run_live_scan

DATA = ROOT / "data"
DB = DATA / "phase6_forward.duckdb"
SLEEVES = {"M3": SLEEVE_SHADOW_1STRIKE, "M2": SLEEVE_PORT_B, "NO": SLEEVE_PORT_A}
MINIMUM = 50


def now():
    return datetime.now(timezone.utc)


def protocol():
    source = ROOT / "src" / "rt_quant"
    files = [Path(__file__), DATA / "kalshi_rt_markets.json", DATA / "kalshi_rt_candles.jsonl",
             DATA / "pit_store" / "movies.parquet"]
    if (DATA / "phase6_extra_candles.jsonl").exists():
        files.append(DATA / "phase6_extra_candles.jsonl")
    for folder in ("backtest", "execution", "models", "ingestion"):
        files.extend((source / folder).glob("*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(hashes=hashes, sleeves=SLEEVES, account=S3_INITIAL_BANKROLL,
                frequency="One scan per UTC date, T-14 through T-5, first fill per event and sleeve",
                gate="Live RT checked, no reviews. No authenticated festival metadata or YouTube.",
                endpoint="M3 minus NO and M2 dollars per eligible closed event, including abstentions",
                inference="Resample Monday UTC close weeks. Descriptive only, no automatic promotion.",
                minimum_events=MINIMUM, minimum_weeks=10)


def register(con, config, stamp):
    con.execute("""
        CREATE TABLE IF NOT EXISTS forward_protocol (
            cohort_id VARCHAR PRIMARY KEY, registered_at VARCHAR, config VARCHAR, run_id VARCHAR
        );
        CREATE TABLE IF NOT EXISTS forward_runs (
            utc_date VARCHAR PRIMARY KEY, started_at VARCHAR, status VARCHAR,
            scan_id VARCHAR, failure VARCHAR
        )
    """)
    payload = json.dumps(config, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    prior = con.execute("SELECT cohort_id FROM forward_protocol").fetchone()
    if prior:
        return prior[0] == digest
    if con.execute("SELECT count(*) FROM paper_orders").fetchone()[0]:
        raise RuntimeError("Cannot register a forward cohort with existing orders")
    summary = DATA / "phase6.json"
    run_id = json.loads(summary.read_text(encoding="utf8")).get("run_id") if summary.exists() else None
    con.execute("INSERT INTO forward_protocol VALUES (?, ?, ?, ?)", [digest, stamp, payload, run_id])
    return True


def summarize(con, as_of):
    cohort, registered, raw, run_id = con.execute("SELECT * FROM forward_protocol").fetchone()
    config = json.loads(raw)
    last, status, failure = con.execute(
        "SELECT started_at,status,failure FROM forward_runs ORDER BY started_at DESC LIMIT 1"
    ).fetchone()
    # One observation per movie event, even for many strikes, days, or zero orders.
    events = con.execute("""
        SELECT event_ticker,max(close_ts) FROM live_market_snapshots JOIN forward_runs USING(scan_id)
        WHERE forward_runs.status='success' AND embargo_status='PRE_EMBARGO_WINDOW'
        GROUP BY event_ticker
    """).fetchall()
    orders = con.execute("""
        SELECT event_ticker,sleeve_id,o.status,pnl_taker_usd FROM paper_orders o
        JOIN forward_runs r USING(scan_id)
        WHERE r.status='success' AND o.cohort='phase6' AND o.status!='VOID'
    """).fetchall()
    waiting = {e for e,s,state,_ in orders if s in SLEEVES.values() and state=="OPEN"}
    done = [SimpleNamespace(event_id=e, close_ts=ts) for e,ts in events
            if ts and ts < as_of.timestamp() and e not in waiting]
    ids = {x.event_id for x in done}
    trades = {name: [dict(event_id=e, pnl=pnl) for e,s,_,pnl in orders if e in ids and s==sid]
              for name,sid in SLEEVES.items()}
    comparisons = {}
    for control in ("NO", "M2"):
        result = paired(done, trades["M3"], trades[control]) if done else None
        if result and result["weeks"] < 2:
            result["ci"] = None
        comparisons[control] = result
    weeks = comparisons["NO"]["weeks"] if done else 0
    return dict(cohort_id=cohort, run_id=run_id, registered_at=registered, last_attempt_at=last,
                status=status, failure=failure, opportunities=len(events), completed=len(done),
                minimum_events=config["minimum_events"], minimum_weeks=config["minimum_weeks"],
                weeks=weeks, sample_ready=len(done)>=config["minimum_events"] and weeks>=config["minimum_weeks"],
                paired=comparisons, sleeve_pnl={k:round(sum(t["pnl"] for t in v),2) for k,v in trades.items()},
                events_filled={k:len(v) for k,v in trades.items()},
                attempts=dict(con.execute("SELECT reason,count(*) FROM paper_attempts GROUP BY reason").fetchall()),
                book_rejections=dict(con.execute("SELECT rejection,count(*) FROM execution_books "
                                     "WHERE rejection IS NOT NULL GROUP BY rejection").fetchall()))


def publish(con):
    result = summarize(con, now())
    tmp = DB.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(DB.with_suffix(".json"))
    return result


def run(action):
    if action == "report" and not DB.exists():
        raise RuntimeError("No forward cohort registered yet")
    with PaperLedger(DB) as ledger:
        con = ledger.con
        if action == "report":
            return publish(con)
        stamp = now().isoformat()
        day = stamp[:10]
        matches = register(con, protocol(), stamp)
        if con.execute("SELECT 1 FROM forward_runs WHERE utc_date=?", [day]).fetchone():
            return publish(con)
        con.execute("INSERT INTO forward_runs VALUES (?,?,'running',NULL,NULL)", [day,stamp])
        publish(con)
        try:
            if not matches:
                raise RuntimeError("Protocol drift. Keep this cohort isolated and review changes.")
            if con.execute("SELECT 1 FROM paper_orders ANTI JOIN forward_runs USING(scan_id) LIMIT 1").fetchone():
                raise RuntimeError("Unlinked orders after an interrupted scan require reconciliation")
            scan = run_live_scan(ledger_path=DB, store_dir=DATA/"pit_store", skip_youtube=True,
                                 with_orderbooks=True, enrich_meta=False)
            status = "success" if scan["n_events"] and scan["n_markets"] else "empty"
            con.execute("UPDATE forward_runs SET status=?, scan_id=? WHERE utc_date=?",
                        [status, scan["scan_id"], day])
        except Exception as exc:
            # Do not persist provider error bodies, authentication details or URLs.
            con.execute("UPDATE forward_runs SET status='failed', failure=? WHERE utc_date=?",
                        [type(exc).__name__ if matches else "protocol_drift", day])
            publish(con)
            raise
        return publish(con)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan","report"))
    print(json.dumps(run(parser.parse_args().action), indent=2))
