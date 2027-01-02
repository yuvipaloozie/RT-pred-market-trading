"""Read-only Kalshi endpoints. Preserve OT inventory and acquisition vintages."""
from optimism import quotes as q
from optimism.panel import P as OT
from pathlib import Path
import pandas as pd, numpy as np
import gzip,sqlite3,time,json,sys,threading,http.client
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from urllib.parse import quote,urlencode
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
P=ROOT/'processed'
for d in [P,RAW]:d.mkdir(exist_ok=True)
END=pd.Timestamp('2027-01-02',tz='UTC')
def base():
    u=pd.read_csv(OT/'inventory.csv.gz',keep_default_na=False,na_values=[''],dtype={'token':str,'hash':str})
    u=u[u.speech].copy()
    for k in ['opened','closed','known','start','fetched']:u[k]=pd.to_datetime(u[k],format='mixed',utc=True)
    return u
def paginate(task):
    series,folder=task
    path={'schedule':'events','archive':'historical/markets','live':'markets'}[folder]
    args=dict(series_ticker=series,limit=200 if folder=='schedule' else 1000)
    if folder=='schedule':args['with_milestones']='true'
    seen=set()
    while True:
        data=q.c.get(f'{folder}/{series}_{len(seen)}',path,**args)
        cur=data.get('cursor')
        if not cur:break
        assert cur not in seen
        seen.add(cur)
        args['cursor']=cur
    print(folder,series,len(seen)+1,flush=True)
def metadata():
    u=base()
    q.c.RAW=RAW
    tasks=[(s,'schedule') for s in sorted(u.series.unique())]
    tasks+=[(s,f) for s in sorted(u.loc[u.known.isna()|(u.closed>u.fetched),'series'].unique()) for f in ['live','archive']]
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(paginate,tasks):pass
def connection():
    con=sqlite3.connect(RAW/'tails.sqlite',timeout=60)
    con.execute('create table if not exists tails(ticker text, lo integer, hi integer, body blob, primary key(ticker,lo,hi))')
    return con
def queue(u):
    # OT requested through floor(open)+25 hours, inclusive. Never truncate at settlement before close.
    for r in u.sort_values(['slot','hash']).itertuples():
        lo=int(r.opened.timestamp())+90001
        hi=int(min(END,r.closed).timestamp())
        for left in range(lo,hi+1,4500*3600):
            yield r.ticker,r.series,r.feed,left,min(left+4500*3600-1,hi)
def fetch(row):
    t,s,feed,lo,hi=row
    paths=['historical/markets/','series/'+s+'/markets/']
    if feed=='live':paths.reverse()
    args=urlencode(dict(start_ts=lo,end_ts=hi,period_interval=60))
    empty=None
    for prefix in paths:
        url='/trade-api/v2/'+prefix+quote(t,safe='')+'/candlesticks?'+args
        for i in range(6):
            try:
                with q.lock:
                    time.sleep(max(0,q.when-time.monotonic()))
                    q.when=time.monotonic()+q.delay
                    q.delay=max(.33,q.delay-.004)
                if not getattr(q.local,'conn',None):q.local.conn=http.client.HTTPSConnection(q.c.HOST,timeout=25)
                q.local.conn.request('GET',url,headers={'Accept-Encoding':'gzip'})
                resp=q.local.conn.getresponse()
                b=resp.read()
                if resp.getheader('Content-Encoding')=='gzip':b=gzip.decompress(b)
                if resp.status==429:
                    with q.lock:q.delay=min(1,q.delay+.09);q.when=time.monotonic()+2
                if resp.status!=200:raise ValueError((resp.status,b[:110]))
                obj=json.loads(b)
                assert obj.get('ticker',t)==t and isinstance(obj['candlesticks'],list)
                stamp=datetime.now(timezone.utc).isoformat()
                result=t,lo,hi,gzip.compress(json.dumps(dict(at=stamp,url=url,data=obj),separators=(',',':')).encode(),compresslevel=2)
                if obj['candlesticks'] or prefix==paths[-1] or feed=='archive':return result
                empty=result
                break
            except Exception as err:
                q.local.conn=None
                if '404,' in str(err) or '400,' in str(err) or i==5:
                    if prefix==paths[-1]:print('error',t,lo,hi,err,flush=True)
                    break
                time.sleep(2**i)
    return empty
def quotes(u):
    con=connection()
    done=set(con.execute('select ticker,lo,hi from tails'))
    todo=[r for r in queue(u) if (r[0],r[3],r[4]) not in done]
    print('requests',len(todo),datetime.now(timezone.utc),flush=True)
    with ThreadPoolExecutor(10) as pool:
        for i,r in enumerate(pool.map(fetch,todo),1):
            if r is not None:con.execute('insert or ignore into tails values(?,?,?,?)',r)
            if i%20==0:con.commit()
            if i%200==0:print(i,datetime.now(timezone.utc),flush=True)
    con.commit()
    con.close()
def refreshed():
    u=base()
    rows={}
    for folder in ['archive','live']:
        for f in sorted((RAW/folder).glob('*.gz')):
            ob=q.c.read(f)
            for r in ob['data']['markets']:
                rows[r['ticker']]=[r['event_ticker'],r['open_time'],r['close_time'],r.get('settlement_ts'),r.get('result'),folder,ob['at']]
    d=pd.DataFrame.from_dict(rows,orient='index',columns=['event','opened','closed','known','result','feed','fetched'])
    for k in ['opened','closed','known','fetched']:d[k]=pd.to_datetime(d[k],format='mixed',utc=True)
    u=u.set_index('ticker')
    ix=u.index.intersection(d.index)
    assert u.loc[ix,'event'].eq(d.loc[ix,'event']).all()
    changed=ix[u.loc[ix,'opened'].ne(d.loc[ix,'opened'])]
    u['open_revised']=u.index.isin(changed)
    u['rechecked']=u.index.isin(ix)
    # Freeze OT openings and skip ambiguous listings in any decision panel.
    ix=ix[(u.loc[ix,'known'].isna()|d.loc[ix,'known'].notna()) & (u.loc[ix,'fetched']<=d.loc[ix,'fetched'])]
    for k in ['closed','known','result','feed','fetched']:u.loc[ix,k]=d.loc[ix,k]
    u['y']=u.result.map({'yes':1.,'no':0.}).where(u.known<END)
    u=u.reset_index()
    print('refresh',len(ix),'revised opens',len(changed),'unresolved',u.known.isna().sum(),flush=True)
    u.to_csv(P/'contracts.csv.gz',index=False)
    return u
def contracts():
    u=pd.read_csv(P/'contracts.csv.gz',keep_default_na=False,na_values=[''],dtype={'token':str,'hash':str})
    for k in ['opened','closed','known','start','fetched']:u[k]=pd.to_datetime(u[k],format='mixed',utc=True)
    return u
if __name__=='__main__':
    if 'times' in sys.argv:metadata()
    elif 'resume' in sys.argv:quotes(contracts())
    else:quotes(refreshed())
