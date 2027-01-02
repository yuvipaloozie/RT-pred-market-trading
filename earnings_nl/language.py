"""History logistic and a segment-conditioned negative-binomial alternative."""
import numpy as np
import pandas as pd
from scipy.special import expit,gammaln,digamma
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from earnings_nl.collect import P,EB,universe
from earnings_v2.corpus import TASKS,TOPICS

HIST=['hit','frequency','four','eight','ever','outside','depth','prevalence']
TEXT=['prepared1','answer1','prepared2','answer2','outside2','contextP','contextA','contextKnown']
class Archive:
    def __init__(self):
        z=np.load(P/'roles.npz')
        self.a=z['counts']
        self.meta=pd.read_csv(EB/'calls.csv',keep_default_na=False)
        assert (z['digest']==self.meta.digest).all()
        self.index={k:i for i,k in enumerate(z['keys'])}
        self.days=self.meta.day.to_numpy('datetime64[D]')
        self.groups=self.meta.groupby('symbol').indices
        self.valid=z['separated']
        self.use=self.a[:,0].astype('int32')+self.a[:,1]
        self.related={}
        self.ctx=[]
        for i,v in enumerate(TOPICS.values()):
            ids=[self.index[k] for k in v.split('|')]
            self.ctx.append((self.a[:,:2,ids]>0).sum(axis=2))
            for j in ids:self.related.setdefault(j,i)
        self.ctx=np.stack(self.ctx,axis=2)
        self.topic=np.array([self.related.get(i,-1) for i in range(len(self.index))])
        self.prevalence={}
    def features(self,symbol,j,cut):
        # Archive-only prior, never impute a current 30-day signal from stale data.
        if cut not in self.prevalence:
            lo,hi=self.days.searchsorted([cut-np.timedelta64(730,'D'),cut])
            self.prevalence[cut]=np.log((1+(self.use[lo:hi]>0).sum(0))/(hi-lo+2))
        prior=self.prevalence[cut][j]
        idx=self.groups.get(symbol,np.array([],int))
        hist=idx[self.days[idx]<cut][-8:]
        n=len(hist)
        a=np.zeros((8,3,len(j)))
        if n:a[:n]=self.a[hist[::-1]][:,:,j]
        counts=a[:,0]+a[:,1]
        hits=counts>0
        topic=self.topic[j]
        context=np.zeros((2,len(j)))
        for r,k in enumerate(hist[::-1][:2]):
            context+=np.where(topic>=0,self.ctx[k][:,topic]-(a[r,:2]>0),0)
        rate=lambda k:hits[:k].sum(0)/max(min(k,n),1)
        return np.column_stack([hits[0],np.log1p(counts[0]),rate(4),rate(8),hits.any(0),a[0,2]>0,
            np.full(len(j),n),prior,np.log1p(a[0,0]),np.log1p(a[0,1]),np.log1p(a[1,0]),
            np.log1p(a[1,1]),np.log1p(a[1,2]),*np.log1p(context),topic>=0])
    def samples(self):
        rng=np.random.default_rng(3426)
        ids=[self.index[k] for k in TASKS]
        rows=[]
        for i,r in enumerate(self.meta.itertuples()):
            if r.day<'2017-01-01':continue
            j=rng.choice(ids,24,replace=False)
            cut=np.datetime64(r.day,'M').astype('datetime64[D]')-np.timedelta64(14,'D')
            rows.append(np.column_stack([self.features(r.symbol,j,cut),np.full(len(j),i),self.use[i,j],self.a[i,2,j]]))
        return pd.DataFrame(np.vstack(rows),columns=HIST+TEXT+['id','count','other'])
    def market(self,f):
        x=[]
        for symbol,g in f.groupby('group'):
            j=[self.index[k] for k in g.term]
            x.append(pd.DataFrame(self.features(symbol,j,np.datetime64('2025-05-16')),index=g.index,columns=HIST+TEXT))
        return pd.concat(x).sort_index()

class CountModel:
    def fit(self,x,y):
        self.scale=StandardScaler().fit(x)
        a=np.column_stack([np.ones(len(x)),self.scale.transform(x).clip(-5,5)])
        def objective(w):
            b=w[:-1]
            r=np.exp(w[-1])
            eta=a@b
            mu=np.exp(eta)
            den=np.log(r+mu)
            ll=gammaln(y+r)-gammaln(r)+r*(w[-1]-den)+y*(eta-den)
            dr=digamma(y+r)-digamma(r)+w[-1]+1-den-(r+y)/(r+mu)
            grad=np.r_[a.T@(r*(y-mu)/(r+mu)),r*dr.sum()]
            return (-ll.sum()+5*b[1:]@b[1:])/len(y),(-grad+np.r_[0,10*b[1:],0])/len(y)
        res=minimize(objective,np.zeros(a.shape[1]+1),jac=True,method='L-BFGS-B',bounds=[(-8,8)]*(a.shape[1]+1),options={'maxiter':250})
        assert res.success,res.message
        self.w=res.x
        return self
    def predict(self,x):
        mu=np.exp(self.w[0]+self.scale.transform(x).clip(-5,5)@self.w[1:-1])
        r=np.exp(self.w[-1])
        return -np.expm1(-r*np.log1p(mu/r))

def train(d,test):
    lr=LogisticRegression(max_iter=500).fit(d[HIST],d['count']>0)
    nb=CountModel().fit(d[HIST+TEXT],d['count'].to_numpy())
    test=test.copy()
    test['Lex']=lr.predict_proba(test[HIST])[:,1]
    test['Count']=nb.predict(test[HIST+TEXT])
    return test

def run():
    a=Archive()
    d=a.samples()
    d['day']=a.meta.day.to_numpy()[d.id.astype(int)]
    early=d.day<'2024-01-01'
    print(len(d),early.sum(),flush=True)
    test=train(d[early],d[~early])
    test[['day','id','count','other','Lex','Count']].to_csv(P/'test.csv',index=False)
    f=universe()
    x=train(d,a.market(f))
    x.insert(0,'ticker',f.ticker)
    x.to_csv(P/'language.csv',index=False)
    print(len(x),a.valid.sum(),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
