"""Public GETs only. Run in a fresh raw directory for a new vintage."""
import gzip, json, time, threading, sys, http.client
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, quote

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'raw'
HOST = 'external-api.kalshi.com'
series = ['KX'+s+'MENTION' for s in (
    'KIMMEL LATENIGHT COLBERT MAHER SNL ROGAN COOPER DILLON ZIWE MRBEAST BB GOLDEN '
    'BACHELORETTE SURVIVOR DWTS LOVEISL SOUTHPARK AWARD CMA GLASER ENT CULTURE VIEW '
    'OSCAR DOGSHOW SWIFT KARDASHIAN DRAKE SNOOP GREENDAY ALTHOFF ALLIN TBPN HART '
    'PEARLMAN CENA MINAJ MELANIA GUTFELD').split()] + ['KXGILLISESPYS']
local = threading.local()
lock = threading.Lock()
next_call = 0

def read(file):
    with gzip.open(file,'rt',encoding='utf8') as f:
        return json.load(f)

def get(name,path,**params):
    global next_call
    file = RAW/(name+'.json.gz')
    url = '/trade-api/v2/'+path+'?'+urlencode(params)
    if file.exists():
        record = read(file)
        assert record['url']==url
        return record['data']
    file.parent.mkdir(parents=True,exist_ok=True)
    for i in range(5):
        with lock:
            time.sleep(max(0,next_call-time.monotonic()))
            next_call = time.monotonic()+.36
        try:
            if not getattr(local,'conn',None):
                local.conn = http.client.HTTPSConnection(HOST,timeout=18)
            local.conn.request('GET',url)
            r = local.conn.getresponse()
            b = r.read()
            if r.status!=200:
                raise ValueError((r.status,b[:120]))
            data = json.loads(b)
            with gzip.open(file.with_suffix('.tmp'),'wt',encoding='utf8') as f:
                json.dump(dict(url=url,at=datetime.now(timezone.utc).isoformat(),data=data),f)
            file.with_suffix('.tmp').replace(file)
            return data
        except (ValueError,OSError,http.client.HTTPException) as e:
            local.conn = None
            if i==4 or '400,' in str(e): raise
            time.sleep(2**i)

def inventory(s):
    for folder,path in [('live','markets'),('archive','historical/markets'),('events','events')]:
        params = dict(series_ticker=s,limit=200 if folder=='events' else 1000)
        seen = set()
        while True:
            data = get(f'{folder}/{s}_{len(seen)}',path,**params)
            cursor = data.get('cursor')
            if not cursor: break
            assert cursor not in seen
            seen.add(cursor)
            params['cursor'] = cursor
    print(s,flush=True)

def markets():
    result = {}
    for folder in ('archive','live'):
        for f in sorted((RAW/folder).glob('*.gz')):
            for m in read(f)['data']['markets']:
                if m['ticker'] in result:
                    assert result[m['ticker']]['result']==m['result']
                result[m['ticker']] = dict(m,feed=folder,series=f.name.split('_')[0])
    return result

def stamp(t):
    return int(datetime.fromisoformat(t).timestamp())

def bars(m):
    t = m['ticker']
    start = stamp(m['open_time'])
    path = 'historical/markets/' if m['feed']=='archive' else 'series/'+m['series']+'/markets/'
    data = get('bars/'+t,path+quote(t,safe='')+'/candlesticks',start_ts=start,
               end_ts=start+25*3600,period_interval=60)
    assert data.get('ticker',t)==t

def run(fn,items):
    failures = []
    def attempt(x):
        try: fn(x)
        except Exception as e:
            failures.append((x if isinstance(x,str) else x['ticker'],str(e)))
            print(failures[-1],flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(attempt,items))
    if failures: raise RuntimeError(len(failures))

def sample(ms):
    from hashlib import sha256
    groups = {}
    for m in ms.values():
        if m['series'] in series[:24]+[series[25],series[26]] and m['result'] in ('yes','no'):
            groups.setdefault(m['event_ticker'],[]).append(m)
    for group in groups.values():
        group.sort(key=lambda x:sha256(x['ticker'].encode()).digest())
    return [g[i] for i in range(4) for g in groups.values() if i<len(g)]

if __name__=='__main__':
    if 'bars' in sys.argv:
        run(bars,sample(markets()))
    else:
        get('cutoff','historical/cutoff')
        get('catalog','series')
        run(inventory,series)

