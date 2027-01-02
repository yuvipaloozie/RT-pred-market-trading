"""Prepare the two latest eligible calls outside the workspace. No outcomes or prices."""
from earnings_nl.get_encoder import BASE
from earnings_nl.fresh import Archive,extension,calls25
from earnings_nl.turns26 import rows
from earnings_nl.collect import P,universe
from earnings_v2.corpus import FILE,HASH
import hashlib,json,gzip,re,numpy as np,pandas as pd
TEXT=BASE/'local_turns.json.gz'

def management(turns):
    opening=set()
    qa=False
    result=[]
    for i,t in enumerate(turns):
        who=(t['speaker'] or '').strip().lower()
        s=(t['text'] or '').strip()
        if who=='operator':
            if i>=2 and opening and re.search(r'question|q\s*&\s*a|open the line',s,re.I):qa=True
            continue
        if not qa and who:opening.add(who)
        if who and who in opening and s:result.append(('qa' if qa else 'prepared',s))
    return result

def prepare():
    import duckdb
    f=universe()
    z=pd.read_csv(P/'scores.csv',usecols=['ticker','clock'])
    f=f[f.ticker.isin(z[z.clock=='Call'].ticker)].copy()
    assert (f['asof']>=pd.Timestamp('2026-07-01',tz='UTC')).all()
    a,_=extension(Archive(),['Earnings25','Rogersurf'])
    needed=set()
    out=[]
    for symbol,g in f.groupby('group'):
        hist=a.groups.get(symbol,np.array([],dtype=int))[-8:]
        n=len(hist)
        dates=a.meta.iloc[hist].day.tolist()
        if n:assert pd.Timestamp(max(dates),tz='UTC')+pd.Timedelta(days=7)<g['asof'].min()
        docs=a.meta.iloc[hist].digest.tolist()[::-1][:2]
        needed.update(docs)
        for r in g.itertuples():
            j=a.index[r.term]
            c=a.a[hist,:2,j].sum(axis=1)
            out.append(dict(ticker=r.ticker,term=r.term,symbol=symbol,doc1=docs[0] if n else '',doc2=docs[1] if n>1 else '',
              latest=dates[-1] if n else '',said_last=int(n>0 and c[-1]>0),log_count_last=np.log1p(c[-1]) if n else 0.,
              share_last4=(c[-4:]>0).mean() if n else 0.,share_last8=(c>0).mean() if n else 0.,any_last8=int(c.any()),
              analyst_said_last=int(n>0 and a.a[hist[-1],2,j]>0),season_30d=0.,count_threshold=0.,history_len=n/8))
    found={}
    def accept(turns,original=False):
        digest=hashlib.sha256(' '.join(t['text'] for t in turns if t['text'] is not None).encode()).hexdigest()
        if digest in needed:found[digest]=management(turns)
    for source in [calls25(),rows()]:
        for sym,day,turns,uid in source:
            if sym in a.groups:accept(turns)
    print('Recent',len(found),'of',len(needed),flush=True)
    if needed-set(found):
        with FILE.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==HASH
        db=duckdb.connect(config={'threads':1,'memory_limit':'3GB','preserve_insertion_order':False})
        symbols=a.meta.loc[a.meta.digest.isin(needed-set(found)),'symbol'].unique().tolist()
        assert all(re.fullmatch(r'[A-Za-z0-9.-]+',s) for s in symbols)
        cur=db.execute("select structured_content from read_parquet(?) where symbol in ("+','.join(['?']*len(symbols))+")",[str(FILE),*symbols])
        while batch:=cur.fetchmany(60):
            for turns, in batch:
                if turns:accept(turns,True)
    assert set(found)==needed,(len(found),len(needed))
    with gzip.open(TEXT,'wt',encoding='utf8') as dest:json.dump(found,dest)
    pd.DataFrame(out).to_csv(P/'neural_inputs.csv',index=False)
    print('Calls',len(found),'Terms',len(out))
if __name__=='__main__':prepare()
