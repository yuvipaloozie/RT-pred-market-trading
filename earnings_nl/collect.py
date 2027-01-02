"""Public hourly history for calls with a dated exchange milestone."""
from pathlib import Path
from combined.timing import timing,c,pd
ROOT=Path(__file__).resolve().parent
P=ROOT/'processed'
P.mkdir(exist_ok=True)
EB=ROOT.parent/'earnings_v2/processed'
H=[168,96,72,48,24,12,6,3,2,1]

def universe():
    f=pd.read_csv(EB/'predictions.csv',keep_default_na=False)
    for k in ['opened','known','fit_through','published','asof','first_result','through','last_label','closed']:
        f[k]=pd.to_datetime(f[k],utc=True,format='mixed')
    times=timing()
    if any((ROOT/'raw/timing').glob('*.gz')):
        original=c.RAW
        try:
            c.RAW=ROOT/'raw'
            extra=timing()
        finally:c.RAW=original
        times=pd.concat([times,extra[~extra.event.isin(times.event)]])
    return f.merge(times[['event','scheduled','updated']],on='event',how='left',validate='m:1')

def eligible(f,h):
    t=f.scheduled-pd.Timedelta(hours=h)
    return (f.opened<t)&(f.updated<t)

if __name__=='__main__':
    # Windows dual-stack resolution can fail even when IPv4 DNS works.
    import socket
    class Connection(c.http.client.HTTPSConnection):
        def __init__(self,host,**kw):
            super().__init__(host,**kw)
            self._create_connection=lambda addr,timeout,source: socket.create_connection(
                (socket.gethostbyname(addr[0]),addr[1]),timeout,source)
    from types import SimpleNamespace
    c.http=SimpleNamespace(client=SimpleNamespace(HTTPSConnection=Connection,HTTPException=c.http.client.HTTPException))
    import sys
    if 'schedules' in sys.argv:
        series=sorted(set(pd.read_csv(EB/'predictions.csv').event.str.split('-').str[0]))
        missing=[s for s in series if not (c.RAW/'timing'/(s+'.json.gz')).exists()]
        c.RAW=ROOT/'raw'
        print(len(missing),flush=True)
        c.run(lambda s:c.get('timing/'+s,'events',series_ticker=s,limit=200,with_milestones='true'),missing)
        sys.exit(0)
    f=universe()
    m=c.markets()
    c.RAW=ROOT/'raw'
    def get(r):
        t=r['ticker']
        start=int(r['scheduled'].timestamp())
        s=m[t]['series']
        for prefix in (['historical/markets/','series/'+s+'/markets/'] if m[t]['feed']=='archive' else ['series/'+s+'/markets/','historical/markets/']):
            try:
                d=c.get('hour/'+t,prefix+c.quote(t,safe='')+'/candlesticks',start_ts=start-172*3600,end_ts=start,period_interval=60)
                assert d.get('ticker',t)==t
                if not d['candlesticks']:print('empty',t,flush=True)
                return
            except ValueError:
                if prefix.startswith('series') == (m[t]['feed']=='archive'):raise
    rows=f[eligible(f,1)].sort_values('scheduled').to_dict('records')
    if 'retry' in sys.argv:
        log=(ROOT/'expanded.log').read_text(encoding='utf8')
        rows=[r for r in rows if repr(r['ticker']) in log and not (c.RAW/'hour'/(r['ticker']+'.json.gz')).exists()]
    print(len(rows),flush=True)
    c.run(get,rows)
