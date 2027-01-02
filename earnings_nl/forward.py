"""Forward-only, local observation log. No trading and no historical timestamp override."""
import hashlib,json,sys
import pandas as pd
from earnings_nl.replay import ROOT,P,H,fit
from earnings_nl.language import Archive,train
from threadpoolctl import threadpool_limits
DIR=ROOT/'forward'
REQUIRED={'ticker','event','group','term','rule','scheduled','opened','bid','ask','book_at',
          'last_trade','trade_at','V2','v2_asof','v2_fit_end','v2_provenance','h'}

def utc(s):
    t=pd.Timestamp(s)
    if t.tz is None:raise ValueError('Timezone required')
    return t.tz_convert('UTC')

def validate(r,receipt):
    if set(r)!=REQUIRED:raise ValueError('Unexpected or missing fields')
    if r['h'] not in H or not all(str(r[k]).strip() for k in ['term','ticker','event','group','rule','v2_provenance']):
        raise ValueError('Invalid identity, rule, model lineage or horizon')
    target=utc(r['scheduled'])-pd.Timedelta(hours=r['h'])
    if not (utc(r['opened'])<=utc(r['book_at'])<=receipt<target<=receipt+pd.Timedelta(minutes=5)):
        raise ValueError('Receive the open book during the five minutes strictly before the decision')
    if receipt-utc(r['book_at'])>pd.Timedelta(minutes=2):raise ValueError('Stale observation')
    if not (utc(r['v2_fit_end'])<utc(r['v2_asof'])<=receipt and 0<r['V2']<1):
        raise ValueError('Invalid V2 vintage')
    if not 0<r['bid']<r['ask']<100:raise ValueError('Invalid book')
    price=(r['ask']+r['bid'])/2
    if r['ask']-r['bid']>25:
        if not (utc(r['opened'])<=utc(r['trade_at'])<=receipt and 0<r['last_trade']<100):
            raise ValueError('Missing prior trade')
        price=r['last_trade']
    return target,price/100

def save(key,suffix,obj):
    DIR.mkdir(exist_ok=True)
    with (DIR/(key+'.'+suffix+'.json')).open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)

def run(path):
    # Freeze estimates before receiving a new book. Training cannot see future labels.
    ar=Archive()
    d=ar.samples()
    inventory=pd.read_csv(P/'inventory.csv')
    inventory['known']=pd.to_datetime(inventory.known,utc=True,format='mixed')
    inventory=inventory[(inventory.clock=='Open')&(inventory.h==6)&inventory.mid.notna()].copy()
    inventory['Market']=inventory.mid.where(inventory.spread<=25,inventory.last_trade)/100
    inventory['width']=inventory.spread/100
    inventory=inventory[inventory.Market.between(0,1)]
    manifest=(P/'manifest.json').read_bytes()
    for name,digest in json.loads(manifest).items():
        if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    raw=path.read_bytes()
    received=pd.Timestamp.now(tz='UTC')
    record=json.loads(raw)
    target,market=validate(record,received)
    key=hashlib.sha256(json.dumps([record['ticker'],record['h']]).encode()).hexdigest()
    save(key,'input',dict(received=str(received),target=str(target),record=record,
        manifest=hashlib.sha256(manifest).hexdigest(),input_hash=hashlib.sha256(raw).hexdigest()))
    if record['event'] in set(inventory.event):raise ValueError('Event already in history')
    row=pd.DataFrame([record])
    if record['term'] not in ar.index:raise ValueError('Phrase missing from pinned archive')
    pred=train(d,ar.market(row))
    te=pred.assign(Market=market,width=(record['ask']-record['bid'])/100,
        V2=record['V2'],event=record['event'],asof=received)
    tr=inventory[inventory.known<received]
    if tr.event.nunique()<30:raise ValueError('Insufficient history')
    out=fit(tr,te).iloc[0]
    now=pd.Timestamp.now(tz='UTC')
    if now>=target:raise ValueError('Missed decision, retain receipt only')
    save(key,'forecast',dict(created=str(now),target=str(target),training='Open +6h transfer',
        probabilities={k:float(out[k]) for k in ['Lex','Count','V2','Market','Price','Segment','Blend','Combined']}))
    print(key)

if __name__=='__main__':
    from pathlib import Path
    with threadpool_limits(limits=2):run(Path(sys.argv[1]))
