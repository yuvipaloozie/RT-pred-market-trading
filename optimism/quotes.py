"""Resumable quote census. Schedule on identifier and open time only."""
from optimism.acquire import *
import gzip,json,sqlite3,time,http.client,threading
from urllib.parse import quote,urlencode,parse_qs,urlsplit
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from collections import defaultdict
DB=ROOT/'raw/quotes.sqlite'
def cache():
    return {p.name[:-8]:p for d in ['combined/raw/bars','mentions/raw/bars','combined/raw/comparison/open'] for p in (ROOT.parent/d).glob('*.json.gz')}
def db():
    con=sqlite3.connect(DB,timeout=45)
    con.execute("create table if not exists bars(ticker text primary key, payload blob)")
    return con
def rank(t):
    return hashlib.sha256(('OT1/'+t).encode()).hexdigest()
def ready():
    for s in sorted(catalog()):
        rows={}
        for feed in ('archive','live'):
            for i in range(1000):
                p=sources(s)/feed/f'{s}_{i}.json.gz'
                if not p.exists():break
                page=c.read(p)['data']
                for m in page['markets']:
                    rows[m['ticker']]=(m['ticker'],s,feed,m['event_ticker'],datetime.fromisoformat(m['open_time']).timestamp())
                if not page.get('cursor'):break
        yield from rows.values()
def queue(done):
    groups=defaultdict(list)
    for r in ready():
        if r[1].startswith("KXMVE") or r[4]>=1798416000:continue
        groups[r[3],r[4]].append(r)
    todo=[(i,rank(r[0]),r) for g in groups.values() for i,r in enumerate(sorted(g,key=lambda r:(r[0].endswith('-NQE'),rank(r[0])))) if r[0] not in done]
    return [r for i,_,r in sorted(todo)]
local=threading.local()
lock=threading.Lock()
when=0.
delay=.33
def fetch(r):
    global when,delay
    t,s,feed,event,start=r
    start=int(start)
    base='historical/markets/' if feed=='archive' else 'series/'+s+'/markets/'
    url='/trade-api/v2/'+base+quote(t,safe='')+'/candlesticks?'+urlencode(dict(start_ts=start,end_ts=start+25*3600,period_interval=60))
    for i in range(5):
        try:
            with lock:
                time.sleep(max(0,when-time.monotonic()))
                when=time.monotonic()+delay
                delay=max(.33,delay-.003)
            if not getattr(local,'conn',None):local.conn=http.client.HTTPSConnection(c.HOST,timeout=16)
            local.conn.request('GET',url,headers={'Accept-Encoding':'gzip'})
            response=local.conn.getresponse()
            b=response.read()
            if response.getheader('Content-Encoding')=='gzip':b=gzip.decompress(b)
            if response.status==429:
                if i:print('rate limit',delay,flush=True)
                with lock:delay=min(1,delay+.1);when=time.monotonic()+2
            if response.status!=200:raise ValueError((response.status,b[:90]))
            data=json.loads(b)
            assert data.get('ticker',t)==t and isinstance(data['candlesticks'],list)
            return t,gzip.compress(json.dumps(dict(url=url,at=datetime.now(timezone.utc).isoformat(),data=data)).encode(),compresslevel=2)
        except Exception as e:
            local.conn=None
            if i==4 or '404,' in str(e) or '400,' in str(e):
                print(t,str(e),flush=True);return t,None
            time.sleep(2**i)
def collect():
    con=db()
    done=set(cache())|{t for t, in con.execute('select ticker from bars')}
    n=0
    while True:
        todo=queue(done)
        print('pending',len(todo),'cached',len(done),flush=True)
        if not todo:break
        complete=(ROOT/'inventory.done').exists()
        with ThreadPoolExecutor(12) as pool:
            for t,pay in pool.map(fetch,todo if complete else todo[:600]):
                done.add(t)
                if pay:con.execute('insert or ignore into bars values(?,?)',(t,pay))
                n+=1
                if n%20==0:con.commit()
                if n%100==0:print(n,datetime.now(timezone.utc),flush=True)
        con.commit()
        if complete:break
if __name__=='__main__':collect()
