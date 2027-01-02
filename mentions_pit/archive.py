"""Merge independently timestamped first-day and later response windows in bounded memory."""
from mentions_pit.collect import *
from urllib.parse import urlsplit,parse_qs
from collections import defaultdict
import hashlib,duckdb
COLS=['ticker','bar']+[s+'_'+f for s in ['bid','ask','trade'] for f in ('open','high','low','close')]+['volume','open_interest']
def values(b,field):
    x=b.get(field) or {}
    return tuple(x.get(k+'_dollars',x.get(k)) for k in ('open','high','low','close'))
def payload(ob,t,start,stop):
    args=parse_qs(urlsplit(ob['url']).query)
    assert args['period_interval']==['60'] and ob['data'].get('ticker',t)==t
    assert int(args['start_ts'][0])<=start and int(args['end_ts'][0])>=stop
    return [b for b in ob['data']['candlesticks'] if start<=b['end_period_ts']<=stop]
def flush(con,rows):
    if not rows:return
    df=pd.DataFrame.from_records(rows,columns=COLS)
    con.execute("insert into bars select ticker, to_timestamp(bar),"+','.join('cast('+k+' as double)*100' for k in COLS[2:-2])+',cast(volume as double),cast(open_interest as double) from df')
    rows.clear()
def build(preview=False):
    u=contracts()
    legacy=q.cache()
    first=q.db()
    tail=connection()
    found=set(tail.execute('select ticker,lo,hi from tails'))
    requests=defaultdict(list)
    for t,s,feed,lo,hi in queue(u):requests[t].append((lo,hi))
    absent=[t for t in u.ticker if any((t,l,h) not in found for l,h in requests[t])]
    if absent and not preview:raise RuntimeError(('missing response windows',len(absent),absent[:10]))
    dest=P/('preview' if preview else 'lifecycle')
    pending=dest.with_suffix('.working')
    if pending.exists():raise FileExistsError(pending)
    con=duckdb.connect(str(pending))
    con.execute("set threads=3; set memory_limit='1500MB'; set TimeZone='UTC'")
    con.execute("create table bars(ticker varchar,bar timestamptz,"+','.join(k+' double' for k in COLS[2:])+')')
    coverage=[]
    files=[]
    buf=[]
    for i,r in enumerate(u.itertuples()):
        t=r.ticker
        start=int(r.opened.timestamp())
        stop=int(min(r.closed,END).timestamp())
        raw=legacy[t].read_bytes() if t in legacy else first.execute('select payload from bars where ticker=?',(t,)).fetchone()[0]
        items=[(start,start+90000,raw)]
        for lo,hi in requests[t]:
            if (t,lo,hi) in found:items.append((lo,hi,tail.execute('select body from tails where ticker=? and lo=? and hi=?',(t,lo,hi)).fetchone()[0]))
        stamps=set()
        for left,right,b in items:
            rec=json.loads(gzip.decompress(b))
            history=payload(rec,t,left,right)
            files.append((t,left,right,rec['at'],rec['url'],len(history),hashlib.sha256(b).hexdigest()))
            for bar in history:
                ts=bar['end_period_ts']
                if not r.opened.timestamp()<ts<=stop:continue
                assert ts not in stamps,(t,ts)
                stamps.add(ts)
                buf.append((t,ts,*values(bar,'yes_bid'),*values(bar,'yes_ask'),*values(bar,'price'),
                            bar.get('volume_fp',bar.get('volume')),bar.get('open_interest_fp',bar.get('open_interest'))))
        expected=max(0,stop//3600-start//3600)
        coverage.append((t,len(requests[t])+1,len(items),expected,len(stamps),sum(s%3600==0 for s in stamps),min(stamps,default=None),max(stamps,default=None)))
        if len(buf)>=90000:flush(con,buf)
        if i%10000==0:print(i,datetime.now(timezone.utc),flush=True)
    flush(con,buf)
    first.close();tail.close()
    coverage=pd.DataFrame(coverage,columns='ticker windows received possible hours on_grid earliest latest'.split())
    files=pd.DataFrame(files,columns='ticker from_ts to_ts captured url hours sha256'.split())
    con.execute('create table coverage as select * from coverage')
    con.execute('create table sources as select * from files')
    assert con.execute('select count(*) from bars').fetchone()[0]==coverage.hours.sum()
    con.execute('checkpoint')
    con.close()
    print(coverage.sum(numeric_only=True).to_string(),flush=True)
    pending.replace(dest.with_suffix('.duckdb'))
    coverage.to_csv(P/(dest.name+'_coverage.csv.gz'),index=False)
    files.to_csv(P/(dest.name+'_sources.csv.gz'),index=False)
if __name__=='__main__':build('preview' in sys.argv)
