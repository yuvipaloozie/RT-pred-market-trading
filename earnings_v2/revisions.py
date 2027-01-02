"""Store revision IDs and UTC timestamps only. No text, editors, present-day counters or redirects."""
from pathlib import Path
from datetime import datetime,timezone
import json,time,urllib.request as http,urllib.parse as url
from combined.attention import MAP
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'raw'
START='2025-07-01T00:00:00Z'
END='2026-12-01T00:00:00Z'
def collect(title):
    path=CACHE/(title+'.json')
    if path.exists():return
    params=dict(action='query',prop='revisions',titles=title,rvprop='ids|timestamp',rvstart=START,rvend=END,
                rvdir='newer',rvlimit=500,format='json',formatversion=2)
    rows=[]
    while True:
        addr='https://en.wikipedia.org/w/api.php?'+url.urlencode(params)
        for attempt in range(4):
            time.sleep(7+attempt*12)
            try:
                with http.urlopen(http.Request(addr,headers={'User-Agent':'EarningsResearch/0.1 (historical economic language research; python urllib)'}),timeout=20) as r:
                    obj=json.load(r)
                page=obj['query']['pages'][0]
                if 'missing' in page:raise ValueError(title)
                rows.extend([[x['revid'],x['timestamp']] for x in page.get('revisions',[])])
                break
            except (KeyError,OSError,ValueError) as e:
                if attempt==3:raise
        if 'continue' not in obj:break
        params.update(obj['continue'])
    assert len(rows)==len(set(i for i,t in rows))
    path.write_text(json.dumps(dict(title=title,pageid=page['pageid'],start=START,end=END,
        captured=datetime.now(timezone.utc).isoformat(),rows=rows)))
    print(title,len(rows),flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    for title in sorted(set(MAP.values()),key=lambda x:(x=='Donald_Trump',x)):
        try:collect(title)
        except Exception as e:print('Unavailable',title,str(e),flush=True)
