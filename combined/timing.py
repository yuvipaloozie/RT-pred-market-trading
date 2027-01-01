"""Exchange milestones, only as an ex-post timing audit."""
from combined.acquire import c
import pandas as pd
import time

def timing():
    rows=[]
    for p in sorted((c.RAW/'timing').glob('*.gz')):
        obj=c.read(p)['data']
        assert not obj.get('cursor')
        for r in obj.get('milestones',[]):
            if 'earning' not in r['title'].lower():continue
            for event in r.get('primary_event_tickers',[]):
                if event.startswith('KXEARNINGSMENTION'):
                    rows.append(dict(event=event,scheduled=r['start_date'],updated=r.get('last_updated_ts'),
                                     source=r['title'],category=r['type']))
    df=pd.DataFrame(rows).drop_duplicates()
    for key in ['scheduled','updated']:
        df[key]=pd.to_datetime(df[key],utc=True,format='mixed')
    return df.sort_values('scheduled').drop_duplicates('event')

if __name__=='__main__':
    for s in sorted(set(m['series'] for m in c.markets().values() if m['result'] in ('yes','no'))):
        if (c.RAW/'timing'/(s+'.json.gz')).exists():continue
        time.sleep(2)
        try:
            c.get('timing/'+s,'events',series_ticker=s,limit=200,with_milestones='true')
        except Exception as e:print(s,e,flush=True)
    print(timing().category.value_counts())
