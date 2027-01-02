"""Historical next-call language transfer. The fixed lexicon never uses the set of future listings."""
from earnings_v2.corpus import *
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from functools import lru_cache

FIELDS=['last','rate4','rate8','rate12','momentum','density','since_hit','coverage',
        'broad','broad_change','topic_use','topic_delta','word_count']
@lru_cache(None)
def topic(term):
    for name,items in TOPICS.items():
        if set(term.split(' / ')) & set(items.split('|')):return name
    return None

class Archive:
    def __init__(self):
        self.meta=pd.read_csv(P/'calls.csv',keep_default_na=False)
        self.day=pd.to_datetime(self.meta.day).to_numpy()
        z=np.load(P/'counts.npz')
        self.count=z['counts']
        self.index={k:i for i,k in enumerate(z['keys'])}
        self.groups=self.meta.groupby('symbol').indices
        self.topics={k:np.array([self.index[t] for t in ts.split('|')]) for k,ts in TOPICS.items()}
        self.topic_count={k:(self.count[:,j]>0).sum(axis=1) for k,j in self.topics.items()}
        assert len(self.meta)==len(self.count) and np.all(self.day[:-1]<=self.day[1:])
    @lru_cache(None)
    def broad(self,end):
        # Strictly closed interval on the left, open on the right.
        lo,mid,hi=self.day.searchsorted(np.array([end-np.timedelta64(t,'D') for t in (730,365,0)]))
        recent=(self.count[mid:hi]>0).mean(axis=0)
        older=(self.count[lo:mid]>0).mean(axis=0)
        return (recent+older)/2,recent-older
    def features(self,symbol,terms,end):
        idx=self.groups.get(symbol,np.array([],dtype=int))
        hist=idx[self.day[idx]<end][-12:]
        n=len(hist)
        j=np.array([self.index[t] for t in terms])
        mu,delta=self.broad(end)
        b=mu[j]
        v=self.count[np.ix_(hist,j)].astype(float)
        hit=(v>0).astype(float)
        def rate(k):return (hit[-k:].sum(axis=0)+2*b)/(min(k,n)+2)
        last=hit[-1] if n else b
        dist=np.min(np.where(hit,np.arange(n,0,-1)[:,None],13),axis=0,initial=13)
        related=[];trend=[]
        for i,t in enumerate(terms):
            k=topic(t)
            if k and n:
                # Exclude the exact component words of this contract from related breadth.
                exclude=list(set(t.split(' / '))&set(TOPICS[k].split('|')))
                ix=[self.index[w] for w in exclude]
                z=(self.topic_count[k][hist]-(self.count[np.ix_(hist,ix)]>0).sum(axis=1))/(len(self.topics[k])-len(ix))
                related.append(z.mean());trend.append(z[-4:].mean()-z.mean())
            else:related.append(0);trend.append(0)
        return np.column_stack([last,rate(4),rate(8),rate(12),rate(4)-rate(12),
            np.log1p(v.sum(axis=0)/(n+1)),dist/13,np.full(len(j),n/12),b,delta[j],related,trend,
            [min(len(t.split(' / ')[0].split()),5) for t in terms]])
    def samples(self):
        rng=np.random.default_rng(3426)
        rows=[]
        for i,r in enumerate(self.meta.itertuples()):
            if r.day<'2017-01-01':continue
            end=np.datetime64(pd.Timestamp(r.day).to_period('Q').start_time.date())-np.timedelta64(14,'D')
            terms=rng.choice(TASKS,24,replace=False)
            x=self.features(r.symbol,terms,end)
            y=self.count[i,[self.index[t] for t in terms]]>0
            rows.append(np.column_stack([np.full(len(y),i),x,y]))
        return pd.DataFrame(np.vstack(rows),columns=['id']+FIELDS+['y'])
def tree():
    return HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=9,min_samples_leaf=180,
          learning_rate=.075,l2_regularization=8,early_stopping=False,random_state=126)
def transfer():
    a=Archive()
    z=a.samples()
    z['day']=a.meta.day.to_numpy()[z.id.astype(int)]
    early=z.day<'2024-01-01'
    print('archive training pairs',sum(early),'test pairs',sum(~early),flush=True)
    test=z[~early].copy()
    m=tree().fit(z.loc[early,FIELDS],z.loc[early,'y'])
    test['transfer']=m.predict_proba(test[FIELDS])[:,1]
    test[['id','day','y','coverage','rate4','broad','transfer']].to_csv(P/'language_test.csv',index=False)
    plain=[k for k in FIELDS if k not in ('topic_use','topic_delta','broad_change')]
    exact=tree().fit(z[plain],z.y)
    m=tree().fit(z[FIELDS],z.y)
    # Immutable archive, fixed measurement date and same topic map for all post-release forecasts.
    end=np.datetime64('2025-06-01')
    assert a.day.max()<end
    d=market()
    out=[]
    for symbol,g in d[d.month>='2026-01'].groupby('group'):
        x=pd.DataFrame(a.features(symbol,g.term.tolist(),end),columns=FIELDS)
        x['ticker']=g.ticker.to_numpy()
        x['topic']=g.term.map(topic).fillna('Unmapped').to_numpy()
        x['latest']=a.meta.loc[a.meta.symbol==symbol,'day'].max() if symbol in a.groups else ''
        out.append(x)
    f=pd.concat(out,ignore_index=True)
    f['transfer']=m.predict_proba(f[FIELDS])[:,1]
    f['plain']=exact.predict_proba(f[plain])[:,1]
    f['published']=PUBLISHED
    f.to_csv(P/'transfer.csv',index=False)
    print('transfer',len(f),f.coverage.gt(0).sum(),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):transfer()
