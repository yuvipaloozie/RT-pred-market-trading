"""Fetch the next speech code where NQE was first in a scheduled batch."""
from optimism.panel import *
def recover():
    from optimism import quotes
    con=db()
    done=set(cache())|{t for t, in con.execute('select ticker from bars')}
    u=pd.read_csv(P/'inventory.csv.gz')
    m=u[u.domain.ne('Other format')&u.token.ne('NQE')].sort_values('hash').drop_duplicates(['event','opened'])
    keys=set(m[~m.ticker.isin(done)].ticker)
    idx=u.sort_values('hash').drop_duplicates(['event','opened'])
    keys-=set(idx.ticker)
    todo=[r for r in ready() if r[0] in keys]
    print('Replacement candidates',len(todo),flush=True)
    quotes.delay=1.
    for r in todo:
        t,pay=fetch(r)
        if not pay:
            t,s,f,e,start=r
            _,pay=fetch((t,s,'archive' if f=='live' else 'live',e,start))
        if pay:
            with con:con.execute('insert or ignore into bars values(?,?)',(t,pay))
    print('Done',flush=True)
if __name__=='__main__':recover()
