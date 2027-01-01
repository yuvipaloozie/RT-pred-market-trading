"""Check transaction timestamps and units on one fixed sampled ticker per cohort."""
from collect import get, stamp, run
from study import inventory, FOCUS, OUT
import pandas as pd

def check(r):
    start = stamp(r.open_time)
    end = ((start+3599)//3600+1)*3600
    records = {}
    params = dict(ticker=r.ticker,min_ts=end-3600,max_ts=end,limit=1000)
    seen = set()
    while True:
        page = get(f'trades/{r.ticker}_{len(seen)}','historical/trades',**params)
        for t in page['trades']:
            assert t['ticker']==r.ticker
            ts = pd.Timestamp(t['created_time']).timestamp()
            if end-3600<=ts<end:
                records[t['trade_id']] = float(t.get('count_fp',t.get('count')))
        cursor = page.get('cursor')
        if not cursor: break
        assert cursor not in seen
        seen.add(cursor)
        params['cursor'] = cursor
    return dict(cohort=r.cohort,ticker=r.ticker,prints=len(records),quantity=sum(records.values()))

if __name__=='__main__':
    d,_,_ = inventory()
    selected = d[d.sampled & d.cohort.isin(FOCUS)].sort_values('ticker').drop_duplicates('cohort')
    pd.DataFrame([check(r) for r in selected.itertuples()]).to_csv(OUT/'prints.csv',index=False)

