"""Monthly out-of-sample binary probabilities, one effective observation per event."""
import numpy as np
import pandas as pd
from combined.data import CUT,DOM,P
from combined.attention import benchmark

def logit(p):
    p=np.clip(p,.005,.995)
    return np.log(p/(1-p))
def logistic(x):return 1/(1+np.exp(-np.clip(x,-25,25)))
def weight(x):return 1/x.groupby('event').ticker.transform('size')
def weighted(x,k):return np.average(x[k],weights=weight(x))
def history_features(d,static=False):
    out=[]
    for (domain,m),g in d.groupby(['domain','month']):
        cutoff=pd.Timestamp(min(m,CUT[domain]) if static else m,tz='UTC')
        past=d[(d.domain==domain)&(d.known<cutoff)]
        assert not set(g.event).intersection(past.event)
        t=g[['ticker','group','term','multiple','words']].copy()
        t['asof']=cutoff
        t['last_label']=past.known.max()
        t['prior_events']=past.event.nunique()
        mu=(past.groupby('event').y.mean().sum()+2)/(t.prior_events.iloc[0]+4)
        t['global_rate']=mu
        for key,name,k in [(['group'],'issuer',32),(['term'],'phrase',8),(['group','term'],'pair',3)]:
            z=past.groupby(key).y.agg(['sum','size'])
            z.columns=['hits',name+'_n']
            t=t.join(z,on=key)
            n=name+'_n'
            t[n]=t[n].fillna(0)
            center=mu if name!='pair' else (t.issuer+t.phrase)/2
            t[name]=(t.pop('hits').fillna(0)+center*k)/(t[n]+k)
        out.append(t.drop(columns=['group','term','multiple','words']))
    return pd.concat(out,ignore_index=True)

def matrix(x,kind):
    # Market-free model has no quote, volume or book variables.
    z=logit(x.mid.to_numpy()/100)
    one=np.ones(len(x))
    lang=[logit(x[k].to_numpy()) for k in ('issuer','phrase','pair')]+[
        x.multiple.to_numpy(),(x.words.to_numpy()-1)/2,np.log1p(x.pair_n.to_numpy())]
    cal=[one,z/2]
    extra=[]
    if kind=='TextBase':
        ok=x.public.eq(True) & x.calls.gt(0)
        return np.zeros(len(x)),np.column_stack([one]+lang+[ok.astype(float),(x.text_rate-.5).where(ok,0)*2])
    if kind=='Base':return np.zeros(len(x)),np.column_stack([one]+lang)
    if kind=='Tax':return z,one[:,None]
    if kind=='Calibrated':return z,np.column_stack(cal)
    if kind=='Pooled':
        flag=x.domain.eq('Entertainment').to_numpy().astype(float)
        extra=[flag,flag*z/2]
    if kind=='Activity':
        extra=[(x.spread-15)/20,np.log1p(x.flow)/3,(x.mid-x.early).fillna(0)/20,x.early.isna().astype(float)]
    if kind in ('Archive','Coverage','Recent'):
        extra=[(x.calls>0).astype(float)]
        if kind!='Coverage':extra+=[(x.text_rate-.5)*2]
        if kind=='Recent':extra+=[x.recent_delta]
    if kind in ('Vintage','Available'):
        ok=x.public.eq(True) & x.calls.gt(0)
        extra=[ok.astype(float)]
        if kind=='Vintage':extra+=[(x.text_rate-.5).where(ok,0)*2]
    if kind in ('Views','Mapped'):
        extra=[x.attention.notna().astype(float)]
        if kind=='Views':extra+=[x.attention.fillna(0)]
    return z,np.column_stack(cal+lang+extra)

def fit_predict(train,test,kind):
    offset,X=matrix(train,kind)
    y=train.y.to_numpy()
    w=weight(train).to_numpy()
    beta=np.zeros(X.shape[1])
    penalty=np.eye(len(beta))*2
    penalty[0,0]=.5
    for _ in range(35):
        p=logistic(offset+X@beta)
        H=X.T@((w*p*(1-p))[:,None]*X)+penalty
        step=np.linalg.solve(H,X.T@(w*(y-p))-penalty@beta)
        beta+=step
        if abs(step).max()<1e-9:break
    assert abs(step).max()<1e-6
    off,A=matrix(test,kind)
    return np.clip(logistic(off+A@beta),.005,.995)

CORE=['Market','Tax','Calibrated','Base','Joint','Pooled','Activity']
EXT=['TextBase','Available','Vintage','Coverage','Archive','Recent','Mapped','Views']
def replay(x,h=6,static=False):
    x=x[(x.h==h)&x.mid.notna()].copy()
    out=[]
    for (domain,m),g in x.groupby(['domain','month']):
        cut=g.asof_time.iloc[0]
        pool=x[x.known<cut]
        train=pool[pool.domain==domain]
        if train.event.nunique()<20:continue
        assert g['first'].min()>=cut and pool.known.max()<cut
        assert not set(g.event).intersection(pool.event)
        t=g.copy()
        t['train_events']=train.event.nunique()
        t['fit_through']=pool.known.max()
        t['Market']=t.mid/100
        for kind in CORE[1:]+(EXT if domain=='Earnings' and h==6 and not static else []):
            t[kind]=fit_predict(pool if kind=='Pooled' else train,t,kind)
        out.append(t)
    return pd.concat(out,ignore_index=True).sort_values(['time','ticker'])

def create(d,x):
    views=benchmark(d)
    txt=pd.read_csv(P/'language.csv')
    parts=[]
    for frozen in [False,True]:
        feats=history_features(d,frozen).rename(columns={'asof':'asof_time'})
        q=x.merge(feats,on='ticker',validate='many_to_one')
        q=q.merge(views,on='ticker',how='left').merge(txt,on='ticker',how='left')
        assert len(q)==len(x)
        for h in ([6] if frozen else [1,6,24]):
            o=replay(q,h,frozen)
            o['frozen']=frozen
            parts.append(o)
    a=pd.concat(parts,ignore_index=True)
    a.to_csv(P/'forecast.csv',index=False)
    return a


