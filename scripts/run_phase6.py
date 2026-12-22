"""Rebuild from the frozen venue export. No network calls or paper ledger writes."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rt_quant.backtest.phase6 import paired, replay
from rt_quant.models.phase6 import load_quotes, walk


def run():
    data = Path("data")
    sources = [data/"kalshi_rt_markets.json", data/"kalshi_rt_candles.jsonl",
               data/"pit_store/movies.parquet", Path("scripts/run_phase6.py"),
               Path("src/rt_quant/models/phase6.py"), Path("src/rt_quant/backtest/phase6.py"),
               Path("src/rt_quant/models/distributional_gbdt.py"), Path("src/rt_quant/models/prior.py"),
               Path("src/rt_quant/ingestion/polymarket_jb.py"), Path("src/rt_quant/backtest/metrics.py")]
    extra = data/"phase6_extra_candles.jsonl"
    if extra.exists():
        sources.append(extra)
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    rid = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    out = dict(run_id=rid, hashes=hashes, generated_at=datetime.now(timezone.utc).isoformat(),
               capital=2500, horizon=7, results=[], stress=[], comparisons=[], all_listed=[],
               assumption="One strike per film. Assume up to 100 contracts at the quoted price. Historical depth and review counts are unavailable. Nonfestival status approximates the embargo gate.")
    quotes = load_quotes(data/"pit_store")
    ledgers = {}
    out['matched'] = []
    out['two_strike'] = []
    out['uncapped_depth'] = []
    out['equal_risk'] = []
    out['quote_age'] = ((quotes.entry_ts-quotes.snapshot_ts)/3600).describe().to_dict()
    common = set.intersection(*(set(g.event_id) for _,g in
        quotes[quotes.is_festival_premiere == 0].groupby("horizon_days")))
    for h in [14, 10, 7, 5]:
        for pure in (False, True):
            frame = walk(quotes, h, pure)
            assert (frame.max_train_ts < frame.entry_ts).all()
            assert (frame.snapshot_ts <= frame.entry_ts).all()
            rows = list(frame.itertuples())
            frame.to_parquet(data/"pit_store"/f"phase6_{h}_{'pure' if pure else 'all'}.parquet",index=False)
            if not pure:
                for capital in [2500, 10000]:
                    result, _ = replay(rows, 'M3', capital)
                    out['all_listed'].append(dict(result, horizon=h))
                    out['uncapped_depth'].append(dict(replay(rows,'M3',capital,depth=100000)[0],horizon=h))
                continue
            for capital in [1000, 2500, 10000]:
                two, tickets = replay(rows, 'M3', capital, strikes=2)
                out['two_strike'].append(dict(two, horizon=h))
                ledgers[f"{capital}-{h}-M3-ladder"] = tickets
                for strategy in ['NO','M2','M3']:
                    result, trades = replay(rows, strategy, capital)
                    out['results'].append(dict(result, horizon=h))
                    ledgers[f"{capital}-{h}-{strategy}"] = trades
            for equal in [False, True]:
                books = {}
                for s in ['NO','M2','M3']:
                    stats, books[s] = replay(rows,s,equal=equal)
                    if equal:
                        out['equal_risk'].append(dict(stats,horizon=h))
                        subset = [r for r in rows if r.event_id in common]
                        out['matched'].append(dict(replay(subset,s,equal=True)[0],horizon=h))
                for other in ['NO','M2']:
                    out['comparisons'].append(dict(horizon=h,control=other,equal=equal,
                        **paired(rows, books['M3'],books[other])))
            for depth in [0,25,50,100,250]:
                for slip in [0,1,3,5]:
                    for s in ['NO','M2','M3']:
                        out['stress'].append(dict(replay(rows,s,depth=depth,slip=slip)[0], horizon=h))
    out['trades'] = ledgers['2500-7-M3']
    archive = data/'phase6'/rid
    archive.mkdir(parents=True,exist_ok=True)
    (archive/'ledgers.json').write_text(json.dumps(ledgers,allow_nan=False),encoding='utf8')
    report = json.dumps(out, indent=2, allow_nan=False)
    (archive/'summary.json').write_text(report, encoding='utf8')
    tmp = data/'phase6.tmp'
    tmp.write_text(report, encoding='utf8')
    tmp.replace(data/'phase6.json')
    for r in out['results']:
        if r['capital']==2500:
            print(r['horizon'],r['strategy'],r['n_trades'],r['ending_equity'])


if __name__ == "__main__":
    run()
