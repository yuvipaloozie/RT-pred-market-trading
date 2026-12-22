"""Audit Kalshi coverage by final event settlement, including films with no signal."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import duckdb

ROOT = Path("data/backfill")
BEFORE = ROOT/"before"
MISSING = ROOT/"kalshi/missing_markets.json"
SOURCES = [BEFORE/"dynamic.json", BEFORE/"dynamic_pure.parquet", MISSING,
           Path("scripts/dynamic_coverage.py"), Path("scripts/backfill_kalshi.py")]


def read(source):
    return json.loads(source.read_text(encoding="utf-8-sig"))


def month(ts):
    return datetime.fromtimestamp(ts,timezone.utc).strftime("%Y-%m")


def audit(frame, trades):
    before = read(BEFORE/"dynamic.json")
    prior = duckdb.read_parquet(str(BEFORE/"dynamic_pure.parquet")).df()
    inputs = read(Path("data/dynamic_inputs.json"))
    records = read(Path("data/kalshi_rt_markets.json")) + read(MISSING)
    dates, contracts = {}, defaultdict(set)
    for m in records:
        if not m.get("settlement_ts") or m.get("result") not in ("yes","no"):
            continue
        e = m["event_ticker"]
        contracts[e].add(m["ticker"])
        dates[e] = max(dates.get(e,""),m["settlement_ts"][:7])
    new = set(frame.event_id)
    old = set(prior.event_id)
    if not old <= new:
        raise ValueError("Backfill dropped existing films")
    used = {t["event_id"] for t in trades}
    quoted = set(inputs["quoted_events"])
    months = []
    for i in range(1,10):
        key = f"2026-{i:02}"
        events = {e for e,d in dates.items() if d==key}
        if new & events != set(frame.loc[frame.label_ts.map(month)==key,"event_id"]):
            raise ValueError("Settlement month mismatch")
        months.append(dict(month=key,markets=sum(len(contracts[e]) for e in events),
                           events=len(events),before=len(old & events),after=len(new & events),
                           quoted=len(quoted & events),entered=len(used & events)))
    gap = {e for e,d in dates.items() if "2026-01" <= d <= "2026-09"}
    rejected = sorted(gap-quoted)
    screened = sorted((gap & quoted)-new)
    return dict(basis="UTC settlement month",months=months,before_run=before["run_id"],
                before_films=len(old),after_films=len(new),before_results=before["results"],
                no_usable_scan=rejected,festival_screen=screened,
                new_films=sorted(new-old),new_outside_gap=sorted(new-old-gap),
                note=f"Kalshi’s historical feed was missing from the KXRT export. "
                     f"{len(rejected)} settled events lacked a usable score or in-window quote. "
                     f"The festival screen excluded {len(screened)} more. "
                     "The full replay includes the October archive through the feed cutoff.")
