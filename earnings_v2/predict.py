"""Answer unlisted issuer/phrase queries from the frozen study vintage."""
import argparse
from earnings_v2.model import *

def query(symbol,terms,month):
    if not '2026-03'<=month<='2026-12':raise ValueError('Supported decisions are March to December 2026')
    cut=pd.Timestamp(month,tz='UTC')
    a=Archive()
    terms=list(dict.fromkeys(re.sub(r'\s*/\s*',' / ',' '.join(t.lower().split())) for t in terms))
    missing=set(terms)-set(a.index)
    if missing:raise ValueError('Extend the archive count dictionary and rerun extraction for '+str(sorted(missing)))
    symbol=symbol.upper()
    q=pd.DataFrame(dict(term=terms,ticker=['query_'+str(i) for i in range(len(terms))],
        event='hypothetical',group=symbol,domain='Earnings',month=month,known=pd.NaT,y=0))
    q['known']=pd.to_datetime(q.known,utc=True)
    q['multiple']=q.term.str.contains(' / ').astype(int)
    q['words']=q.term.str.split(' / ').str[0].str.split().str.len().clip(1,5)
    d=market()
    hist=history_features(pd.concat([d[d.known<cut],q],ignore_index=True))
    q=q.merge(hist,on='ticker',validate='one_to_one')
    q['pair_support']=np.log1p(q.pair_n)
    q['phrase_support']=np.log1p(q.phrase_n)
    q['topic']=q.term.map(topic).fillna('Unmapped')
    q['topic_known']=q.topic.ne('Unmapped').astype(int)
    q=attention(q,cut,listings(),edits())
    q[FIELDS]=a.features(symbol,terms,np.datetime64('2025-06-01'))
    tasks=a.samples()
    for key,cols in [('plain',[k for k in FIELDS if k not in ('topic_use','topic_delta','broad_change')]),('transfer',FIELDS)]:
        m=tree().fit(tasks[cols],tasks.y)
        q[key]=m.predict_proba(q[cols])[:,1]
    train=pd.read_csv(P/'features.csv')
    train['known']=pd.to_datetime(train.known,utc=True,format='mixed')
    train=train[train.known<cut]
    assert train.event.nunique()>=50 and cut>PUBLISHED
    ans=fold(train,q)
    return ans[['group','term','asof','coverage','transfer','Base','V2']].rename(columns={'transfer':'whole_call','V2':'if_listed'})
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('month')
    cli.add_argument('symbol')
    cli.add_argument('terms',nargs='+')
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        print(query(args.symbol,args.terms,args.month).to_string(index=False))
