"""Produce the common auditable inputs for all five notebooks."""
from combined.data import *
from combined.model import create
from combined.timing import timing
from combined.trading import *
import sys
def load(name):
    t=pd.read_csv(P/(name+'.csv'),keep_default_na=False,na_values=[''])
    for k in ['time','opened','closed','first','first_result','known','settled','asof_time','fit_through','last_label','latest','through','scheduled','updated']:
        if k in t:t[k]=pd.to_datetime(t[k],format='mixed',utc=True)
    return t
def inputs():
    d,x,a=map(load,('history','quotes','forecast'))
    main=a[a.h.eq(6)&~a.frozen].copy()
    u=opportunities(d,main)
    return d,x,a,main,u
def pipeline(partial=False,limit=2332):
    if not partial:
        from combined.download_audit import verify_downloads
        verify_downloads(limit)
    d,x=prepare(partial,limit)
    if partial:
        d=d[~d.late]
        x=x[~x.late]
    x=x.merge(timing(),how='left',on='event',validate='many_to_one')
    x.to_csv(P/'quotes.csv',index=False)
    a=create(d,x)
    main=a[a.h.eq(6)&~a.frozen]
    u=opportunities(d,main)
    print(main.groupby(['domain','late']).event.nunique())
    if partial:u=u[u.event.isin(main.event)]
    pieces=[]
    for domain in DOM:
        g=main[main.domain==domain]
        v=u[u.domain==domain]
        print(scoring(g))
        print(compare(v,g))
        for rule in RULES+(EXT if domain=='Earnings' else []):
            t=settle(g,rule)
            pieces.append(t)
    pd.concat(pieces).to_csv(P/'orders.csv',index=False)
    if not partial:
        if limit==2332:
            from combined.bridge import inventory, matched, paired_stats
            original=inventory()
            bridge,calls=matched(original,x)
            bridge.to_csv(P/'eda_reprice.csv')
            calls.to_csv(P/'eda_by_call.csv')
            paired_stats(original,calls).to_csv(P/'eda_intervals.csv')
        files=sorted([CAT,ROOT.parent/'data/phase0_5_verticals.jsonl',P/'language.csv',EM/'processed/contracts.csv',*c.RAW.rglob('*.gz'),*(EM/'raw/bars').glob('*.gz')])
        digest=hashlib.sha256()
        for f in files:
            digest.update(str(f.relative_to(ROOT.parent).as_posix()).encode())
            digest.update(hashlib.sha256(f.read_bytes()).digest())
        meta=dict(limit=limit,input_files=len(files),sha256=digest.hexdigest(),forecasts=len(a))
        (ROOT/'vintage.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    pipeline('--dev' in sys.argv,1198 if '--prefix' in sys.argv else 2332)
