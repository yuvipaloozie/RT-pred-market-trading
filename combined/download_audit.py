"""Validate every planned cache response against the fixed inventory, including exclusions."""
from urllib.parse import urlparse,parse_qs,unquote
import hashlib,json
import pandas as pd
from combined.acquire import c,sample
from combined.data import P

def verify_downloads(limit=2332):
    planned=sorted(sample(c.markets()),key=lambda m:hashlib.sha256((m['ticker']+'order').encode()).digest())
    assert len(planned)==2332==len(set(m['ticker'] for m in planned))
    rows=[]
    missing=[]
    for m in planned[:limit]:
        ticker=m['ticker']
        f=c.RAW/'bars'/(ticker+'.json.gz')
        if not f.exists():
            missing.append(ticker)
            continue
        rec=c.read(f)
        url=urlparse(rec['url'])
        assert unquote(url.path).endswith('/markets/'+ticker+'/candlesticks'),ticker
        start=c.stamp(m['open_time'])
        assert parse_qs(url.query)==dict(start_ts=[str(start)],end_ts=[str(start+25*3600)],period_interval=['60']),ticker
        assert rec['data'].get('ticker',ticker)==ticker
        bars=rec['data']['candlesticks']
        times=[int(b['end_period_ts']) for b in bars]
        assert len(times)==len(set(times)),ticker
        assert all(t%3600==0 and start<=t<=start+25*3600 for t in times),ticker
        rows.append(dict(ticker=ticker,event=m['event_ticker'],feed=m['feed'],fetched=rec['at'],candles=len(times),
                         digest=hashlib.sha256(f.read_bytes()).hexdigest()))
    if missing:raise ValueError(f'{len(missing)} of {limit} files missing, starting with {missing[:3]}')
    df=pd.DataFrame(rows)
    df.to_csv(P/'downloads.csv',index=False)
    return df
if __name__=='__main__':
    frame=verify_downloads()
    print(frame.groupby('feed').candles.agg(['size','sum','min','max']))
