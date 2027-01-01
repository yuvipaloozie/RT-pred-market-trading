"""Download the complete prefix inventory independently of final volume."""
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('earn_collect',Path(__file__).resolve().parents[1]/'mentions/collect.py')
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

import sys, hashlib
ROOT=Path(__file__).resolve().parent
CAT=c.RAW/'catalog.json.gz'
c.RAW=ROOT/'raw'
def inventory(s):
    for folder,path in [('live','markets'),('archive','historical/markets')]:
        params=dict(series_ticker=s,limit=1000)
        seen=set()
        while True:
            data=c.get(f'{folder}/{s}_{len(seen)}',path,**params)
            cursor=data.get('cursor')
            if not cursor: break
            assert cursor not in seen
            seen.add(cursor)
            params['cursor']=cursor
    print(s,flush=True)
def sample(ms,k=4):
    from collections import defaultdict
    groups=defaultdict(list)
    for m in ms.values():
        if m['result'] in ('yes','no'):
            groups[m['event_ticker']].append(m)
    return [m for g in sorted(groups) for m in sorted(groups[g],key=lambda m:hashlib.sha256(m['ticker'].encode()).digest())[:k]]
if __name__=='__main__':
    ss=sorted(s['ticker'] for s in c.read(CAT)['data']['series'] if s['ticker'].startswith('KXEARNINGSMENTION'))
    if 'bars' in sys.argv:
        ms=sample(c.markets(),int(sys.argv[2]))
        print(len(ms),flush=True)
        ms.sort(key=lambda m:hashlib.sha256((m['ticker']+'order').encode()).digest())
        c.run(c.bars,ms)
    else:
        c.run(inventory,ss)
