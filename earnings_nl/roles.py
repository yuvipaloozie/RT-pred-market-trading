"""Approximate roles from turn order. Persist counts only."""
from earnings_nl.collect import P,EB
from earnings_v2.corpus import FILE,HASH,matcher,count
import re,hashlib,numpy as np,pandas as pd

def split(turns):
    blocks=[[],[],[]]
    opening=set()
    qa=False
    for i,t in enumerate(turns):
        name=(t['speaker'] or '').strip().lower()
        s=t['text'] or ''
        op=name=='operator'
        if op and i>=2 and opening and re.search(r'question|q\s*&\s*a|open the line',s,re.I):
            qa=True
        if not qa and name and not op:opening.add(name)
        role=0 if not qa else 1 if op or name in opening else 2
        blocks[role].append(s)
    return [' '.join(b) for b in blocks],qa

def run():
    import duckdb
    with FILE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    keys=np.load(EB/'counts.npz')['keys']
    matcher_all=matcher(keys)
    calls=pd.read_csv(EB/'calls.csv')
    index=dict(zip(calls.digest,calls.index))
    a=np.zeros((len(calls),3,len(keys)),dtype=np.uint16)
    seen=set()
    separated=np.zeros(len(calls),bool)
    db=duckdb.connect(config={'threads':2,'memory_limit':'2GB'})
    cur=db.execute('select structured_content from read_parquet(?)',[str(FILE)])
    while batch:=cur.fetchmany(100):
        for turns, in batch:
            if not turns:continue
            body=' '.join(t['text'] for t in turns if t['text'] is not None)
            idx=index.get(hashlib.sha256(body.encode()).hexdigest())
            if idx is None or idx in seen:continue
            seen.add(idx)
            blocks,separated[idx]=split(turns)
            for r,s in enumerate(blocks):a[idx,r]=count(matcher_all,s,len(keys))
        if len(seen)%2000<100:print(len(seen),flush=True)
    assert len(seen)==len(calls),len(seen)
    np.savez_compressed(P/'roles.npz',keys=keys,counts=a,separated=separated,digest=calls.digest.to_numpy(str))
    print(len(calls),separated.sum())
if __name__=='__main__':run()
