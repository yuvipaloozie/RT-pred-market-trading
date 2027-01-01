"""Inventory and bar replay. All times UTC. No volume or endpoint price screens."""
from pathlib import Path
import hashlib,re,json
import pandas as pd
import numpy as np
from combined.acquire import c,ROOT,CAT,sample

P=ROOT/'processed'
P.mkdir(exist_ok=True)
EM=ROOT.parent/'mentions'
CUT={'Earnings':'2026-10','Entertainment':'2026-06'}
DOM=list(CUT)

def inventory():
    ss=[s['ticker'] for s in c.read(CAT)['data']['series'] if s['ticker'].startswith('KXEARNINGSMENTION')]
    for folder in ('archive','live'):
        assert all((c.RAW/folder/(s+'_0.json.gz')).is_file() for s in ss)
    ms=c.markets()
    earnings=pd.DataFrame(ms.values())
    earnings_call=earnings.title.str.contains('earning',case=False)
    earnings['sampled']=earnings.ticker.isin([m['ticker'] for m in sample(ms)])
    earnings['domain']='Earnings'
    earnings['event']=earnings.event_ticker
    earnings['group']=earnings.series.str.removeprefix('KXEARNINGSMENTION').replace({'ADOBE':'ADBE','ALIBABA':'BABA','DOLLARGENERAL':'DG','COINBASE':'COIN','DOCUSIGN':'DOCU','LUCID':'LCID','TSMC':'TSM','ARITZIA':'ATZ'})
    earnings['eligible']=earnings_call & earnings.result.isin(['yes','no']) & ~earnings.yes_sub_title.str.contains(
        r'event does not qualify|\(\d+\+ times\)',case=False,na=True)
    shows=pd.read_csv(EM/'processed/contracts.csv',keep_default_na=False)
    shows['domain']='Entertainment'
    shows['group']=shows.cohort
    shows['event']=shows.broadcast
    shows['sampled']=shows.eligible
    keys='domain group event ticker event_ticker result yes_sub_title open_time close_time settlement_ts sampled eligible feed rules_primary rules_secondary'.split()
    raw=pd.concat([earnings[keys],shows[keys]],ignore_index=True)
    raw['binary']=raw.result.isin(['yes','no'])
    d=raw[raw.eligible].copy()
    assert d.ticker.is_unique and d.event.ne('').all()
    d['y']=d.result.eq('yes').astype(int)
    d['term']=d.yes_sub_title.str.lower().str.strip().str.replace(r'\s+',' ',regex=True)
    d['term']=d.term.str.replace(r'\s*/\s*',' / ',regex=True)
    d['multiple']=d.term.str.contains(' / ').astype(int)
    d['words']=d.term.str.split(' / ').str[0].str.split().str.len().clip(1,5)
    for key,orig in [('opened','open_time'),('closed','close_time'),('settled','settlement_ts')]:
        d[key]=pd.to_datetime(d[orig],utc=True,format='mixed')
    assert d.settled.notna().all() and (d.settled>=d.opened).all()
    d['first']=d.groupby('event').opened.transform('min')
    d['first_result']=d.groupby('event').settled.transform('min')
    d['known']=d.groupby('event').settled.transform('max')
    d['month']=d['first'].dt.strftime('%Y-%m')
    d['week']=(d['first']-pd.to_timedelta(d['first'].dt.weekday,unit='D')).dt.strftime('%Y-%m-%d')
    d['late']=d.month>=d.domain.map(CUT)
    return raw,d.sort_values(['first','ticker']).reset_index(drop=True)

def quote(bars,t,close):
    if t>=close:return {'reason':'Closed'}
    b=bars.get(int(t.timestamp()))
    if b is None:return {'reason':'Missing bar'}
    bid,ask=[round(100*float((b.get(k) or {}).get('close_dollars') or (b.get(k) or {}).get('close') or 'nan'),6) for k in ('yes_bid','yes_ask')]
    if not 0<bid<ask<100:return {'reason':'Invalid book'}
    return dict(reason='Quoted',bid=bid,ask=ask,mid=(bid+ask)/2,spread=ask-bid,flow=float(b.get('volume_fp',b.get('volume'))))

def snapshots(d,partial=False):
    rows=[]
    for r in d[d.sampled].itertuples():
        p=(c.RAW if r.domain=='Earnings' else EM/'raw')/'bars'/(r.ticker+'.json.gz')
        if partial and not p.exists():continue
        obj=c.read(p)
        assert obj['data'].get('ticker',r.ticker)==r.ticker
        bars={b['end_period_ts']:b for b in obj['data']['candlesticks']}
        anchor=r.opened.ceil('h')
        for h in (1,6,24):
            time=anchor+pd.Timedelta(hours=h)
            row=quote(bars,time,min(r.closed,r.first_result))
            prev=quote(bars,anchor+pd.Timedelta(hours=1),r.closed)
            nxt=quote(bars,time+pd.Timedelta(hours=1),min(r.closed,r.first_result))
            rows.append(dict(ticker=r.ticker,h=h,time=time,early=prev.get('mid'),
                             next_bid=nxt.get('bid'),next_ask=nxt.get('ask'),**row))
    x=pd.DataFrame(rows).merge(d,on='ticker',validate='many_to_one')
    assert not x.duplicated(['ticker','h']).any()
    assert (x.loc[x.mid.notna(),'time']<x.loc[x.mid.notna(),'settled']).all()
    return x

def prepare(partial=False,limit=2332):
    raw,d=inventory()
    planned=raw[raw.sampled & raw.domain.eq('Earnings')].ticker
    assert len(planned)==2332
    ranked=sorted(planned,key=lambda t:hashlib.sha256((t+'order').encode()).digest())
    for frame in (raw,d):
        frame['planned']=frame.sampled
        frame['sampled']&=frame.domain.eq('Entertainment')|frame.ticker.isin(ranked[:limit])
    x=snapshots(d,partial)
    print(raw.groupby('domain')[['binary','eligible','sampled']].sum())
    print(x.groupby(['domain','h','reason']).size())
    for name,data in [('universe',raw),('history',d),('quotes',x)]:
        data.to_csv(P/(name+'.csv'),index=False)
    return d,x

if __name__=='__main__':prepare()




