"""Frozen language coefficients, issuer history refreshed on eligible public vintages."""
import hashlib,json,re,sys
from itertools import groupby
from earnings_nl.acquire25 import CACHE
from earnings_nl.roles import split
from earnings_nl.language import *
from earnings_v2.corpus import matcher,count

PUBLIC={'Earnings25':'2026-06-20T00:00Z','Rogersurf':'2026-05-14T00:00Z'}
SHA25='8f95019ce7f946d7fbf1f257b083d9ecc1b8d2a512758e2884acd6536bad3ddd'
def norm(name):
    return re.sub('[^a-z0-9]','',name.lower().replace('public limited company','plc'))
def calls25():
    p=CACHE/'data.jsonl'
    with p.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==SHA25
    names={}
    m=pd.read_csv(EB/'calls.csv',keep_default_na=False)
    for r in m[m.name!=''].drop_duplicates('symbol',keep='last').itertuples():
        names.setdefault(norm(r.name),set()).add(r.symbol)
    links={'Coinbase Global, Inc.':'COIN','The Trade Desk, Inc.':'TTD','Datadog, Inc.':'DDOG','AppLovin Corporation':'APP',
           'Robinhood Markets, Inc.':'HOOD','Snap Inc.':'SNAP','Carvana Co.':'CVNA','Interactive Brokers Group, Inc.':'IBKR',
           'Block, Inc.':'XYZ','Sandisk Corporation':'SNDK'}
    with p.open(encoding='utf8') as fp:
        for line in fp:
            x=json.loads(line)
            info=x['extra_fields']
            company=info['Company']
            match=names.get(norm(company),set())
            symbol=next(iter(match)) if len(match)==1 else links.get(company,'')
            speakers=json.loads(info['speaker_attributions'])
            turns=[]
            for k,v in groupby(x['speech_segments'],lambda y:next(iter(y['speaker_ids']),'unknown')):
                turns.append(dict(speaker=speakers.get(k,''),text=' '.join(t['segment_transcript'] for t in v)))
            yield symbol,info['ReleaseDate'][:10],turns,x['id']

def extract(rows,source):
    keys=np.load(P/'roles.npz')['keys']
    a=matcher(keys)
    meta=[]
    vectors=[]
    for symbol,day,turns,uid in rows:
        blocks,ok=split(turns)
        body=' '.join(t['text'] for t in turns)
        reason='keep'
        if not symbol:reason='No unique issuer'
        elif not '2025-05-15'<day<PUBLIC[source][:10]:reason='Outside window'
        elif len(body)<5000 or not ok or len(blocks[0])<1500 or len(blocks[1])<500 or len(blocks[2])<50:reason='Incomplete split'
        elif re.search('post.earnings (analyst|call)|investor day',body[:300],re.I):reason='Other session'
        meta.append(dict(symbol=symbol,day=day,source=source,available=PUBLIC[source],id=uid,
                 digest=hashlib.sha256(body.encode()).hexdigest(),turns=len(turns),chars=len(body),reason=reason))
        if reason=='keep':vectors.append([count(a,s,len(keys)) for s in blocks])
    m=pd.DataFrame(meta)
    print(source,len(m),m.reason.value_counts().to_dict(),flush=True)
    m.to_csv(P/(source+'.csv'),index=False)
    if vectors:np.savez_compressed(P/(source+'.npz'),counts=np.asarray(vectors),keys=keys)

def extension(archive,sources):
    # Only update histories. Keep the EB-era prevalence vector and count coefficients fixed.
    import copy
    a=copy.copy(archive)
    a.prevalence=archive.prevalence.copy()
    meta=[];arrays=[]
    for name in sources:
        data=np.load(P/(name+'.npz'))
        assert data['keys'].tolist()==list(archive.index)
        rows=pd.read_csv(P/(name+'.csv'),keep_default_na=False)
        meta.append(rows[rows.reason=='keep'])
        arrays.append(data['counts'])
    m=pd.concat(meta,ignore_index=True)
    # Same quarter can appear in two releases. Prefer the dated speaker-segment record.
    last=archive.meta.groupby('symbol').day.max().to_dict()
    used={}
    selection=[]
    for i,r in m.sort_values(['source','day','chars'],ascending=[True,True,False]).iterrows():
        date=pd.Timestamp(r.day)
        prev=used.setdefault(r.symbol,[pd.Timestamp(last.get(r.symbol,'1900-01-01'))])
        if any(abs((date-t).days)<45 for t in prev):continue
        prev.append(date)
        selection.append(i)
    m=m.loc[selection].sort_values('day').drop_duplicates('digest')
    new=np.concatenate(arrays)[m.index]
    a.a=np.concatenate([archive.a,new])
    a.meta=pd.concat([archive.meta,m],ignore_index=True)
    a.days=a.meta.day.to_numpy('datetime64[D]')
    assert (a.days[1:]>=a.days[:-1]).all()
    a.groups=a.meta.groupby('symbol').indices
    a.ctx=np.concatenate([archive.ctx,np.stack([(new[:,:2,[a.index[k] for k in v.split('|')]]>0).sum(2) for v in TOPICS.values()],axis=2)])
    return a,m

def refresh(sources):
    f=universe()
    a=Archive()
    old=pd.read_csv(P/'language.csv').set_index('ticker').loc[f.ticker].reset_index(drop=True)
    X=old[HIST+TEXT].copy().astype(float)
    logged=[]
    f['added']=0
    f['last_public']=''
    f['new_day']=''
    # Every prediction uses only batches published strictly before the listing month.
    for names in sorted({tuple(s for s in sources if pd.Timestamp(PUBLIC[s])<cut) for cut in f['asof'].unique()}):
        if not names:continue
        idx=f['asof'].map(lambda cut:tuple(s for s in sources if pd.Timestamp(PUBLIC[s])<cut)==names)
        b,m=extension(a,names)
        logged.append(m.assign(vintage='+'.join(names)))
        # The prior stays fixed even when there are new calls from other companies.
        cut=np.datetime64('2025-05-16')
        a.features('',[0],cut)
        end=np.datetime64('2026-05-14')
        b.prevalence[end]=a.prevalence[cut]
        for symbol,g in f[idx].groupby('group'):
            ext=m[m.symbol==symbol]
            if not len(ext):continue
            assert pd.to_datetime(ext.available,utc=True).max()<g['asof'].min()
            assert pd.Timestamp(ext.day.max(),tz='UTC')+pd.Timedelta(days=7)<g['asof'].min()
            j=[b.index[k] for k in g.term]
            X.loc[g.index]=b.features(symbol,j,end)
            f.loc[g.index,'added']=len(ext)
            f.loc[g.index,'last_public']=ext.available.max()
            f.loc[g.index,'new_day']=ext.day.max()
        del b
    pairs=a.samples()
    pred=train(pairs,X)
    for k in ['Lex','Count']:
        np.testing.assert_allclose(pred.loc[f.added==0,k],old.loc[f.added==0,k],atol=1e-6)
        f['New'+k]=pred[k].where(f.added>0,old[k])
    pd.concat(logged).to_csv(P/'new_calls.csv',index=False)
    f[['ticker','NewLex','NewCount','added','new_day','last_public']].to_csv(P/'refresh.csv',index=False)
    print(f[f.added>0].groupby('month').event.nunique())
if __name__=='__main__':
    with threadpool_limits(limits=2):
        if 'extract' in sys.argv:extract(calls25(),'Earnings25')
        if 'fit' in sys.argv:refresh(['Earnings25']+(['Rogersurf'] if 'rogers' in sys.argv else []))
