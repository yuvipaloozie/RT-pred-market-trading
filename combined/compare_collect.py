"""Retrospective EDA replication. Diagnostic prices cannot enter the MN fit."""
from combined.acquire import ROOT,c
from urllib.parse import quote
import json,sys
from pathlib import Path

SOURCE=ROOT.parent/'data/phase0_5_verticals.jsonl'

def original():
    with SOURCE.open(encoding='utf-8-sig') as stream:
        return {m['ticker']:m for s in stream if s.strip() and (m:=json.loads(s))['vertical']=='Earnings Mentions'}

def siblings():
    events={m['event_ticker'] for m in original().values()}
    return [m for m in c.markets().values() if m['event_ticker'] in events and m['result'] in ('yes','no')]

def near_close(m):
    t=m['ticker']
    end=c.stamp(m['close_time'])
    start=max(c.stamp(m['open_time']),end-45*86400)
    step=60 if end-start<=5*86400 else 1440
    path='historical/markets/' if m['feed']=='archive' else 'series/'+m['series']+'/markets/'
    data=c.get('comparison/daily/'+t,path+quote(t,safe='')+'/candlesticks',
               period_interval=step,start_ts=start,end_ts=end)
    assert data.get('ticker',t)==t

def early(m):
    t=m['ticker']
    if (c.RAW/'bars'/(t+'.json.gz')).exists():return
    start=c.stamp(m['open_time'])
    path='historical/markets/' if m['feed']=='archive' else 'series/'+m['series']+'/markets/'
    data=c.get('comparison/open/'+t,path+quote(t,safe='')+'/candlesticks',
               start_ts=start,end_ts=start+25*3600,period_interval=60)
    assert data.get('ticker',t)==t

if __name__=='__main__':
    ms=siblings()
    print(len(ms),flush=True)
    c.run(near_close if sys.argv[1]=='daily' else early,ms)
