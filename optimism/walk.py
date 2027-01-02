"""Chronological model and entry replay, one risk unit per venue event."""
from optimism.stats import *
from scipy.special import expit,logit
DOMAINS=['Business','Earnings','Entertainment','Media','Mixed','Monetary policy','Public affairs','Sports']
def design(x,full):
    p=x.mid.to_numpy()/100
    l=logit(p)
    a={'bias':np.ones(len(x)),'log odds':l,'tail':np.abs(l)}
    if full:
        a.update({k:x.domain.eq(k).to_numpy(float) for k in DOMAINS})
        a.update({'width':np.log1p(x.width.to_numpy())/3,'activity':np.log1p(x.flow.to_numpy())/4,
                  'new':x.prior.eq(0).to_numpy(float),'recent':np.log1p(x.attention.to_numpy())/3,
                  'count':np.log1p(x.siblings.to_numpy())/3,'interaction':l*x.width.to_numpy()/50})
    return np.column_stack(list(a.values())),list(a),l
def fit(x,full):
    X,names,l=design(x,full)
    b=np.zeros(X.shape[1])
    weight=1/x.groupby('event').ticker.transform('size').to_numpy()
    y=x.y.to_numpy()/100
    reg=10*np.eye(len(b))
    for _ in range(40):
        p=expit(l+X@b)
        score=X.T@(weight*(y-p))-reg@b
        h=X.T@((weight*p*(1-p))[:,None]*X)+reg
        step=np.linalg.solve(h,score)
        b+=step
        if max(abs(step))<1e-8:break
    assert np.isfinite(b).all() and max(abs(step))<1e-6
    return b,names
def walk(x):
    # Freeze the model at the start of the event's opening month.
    a=x[x.live&x.valid&(x.h==6)].copy()
    a['fold']=a.start.dt.strftime('%Y-%m')
    a['Raw']=a.mid/100
    fits=[]
    for m,idx in a.groupby('fold').groups.items():
        cutoff=pd.Timestamp(m+'-01',tz='UTC')
        train=a[(a.known<cutoff)&(a.decision<cutoff)&a.y.notna()&(a.start<cutoff)]
        if train.event.nunique()<100:continue
        test=a.loc[idx]
        assert set(train.event).isdisjoint(test.event)
        assert train.known.max()<cutoff<=test.decision.min()
        for label,full in [('Curve',False),('State',True)]:
            b,names=fit(train,full)
            X,_,l=design(test,full)
            a.loc[idx,label]=expit(l+X@b)
            fits.append(dict(fold=m,model=label,events=train.event.nunique(),rows=len(train),last=train.known.max(),cutoff=cutoff,first=test.decision.min(),**dict(zip(names,b))))
    if not fits:raise RuntimeError('Need 100 resolved training events before at least one opening month')
    a=a[a.State.notna()].copy()
    cost=(101-a.bid).clip(upper=100)
    for k in ['Curve','State']:a[k+'_edge']=100*(1-a[k])-cost-fees(cost)
    return a,pd.DataFrame(fits)
def scores(a):
    z=a[a.score].copy()
    out={}
    for k in ['Raw','Curve','State']:
        p=z[k].clip(.00001,.99999)
        y=z.y/100
        z['improvement']=1000*((z.Raw-y)**2-(p-y)**2)
        m=summarize(z,value='improvement')
        out[k]=dict(events=m['events'],rows=len(z),Brier=((p-y)**2).groupby(z.event).mean().mean(),
                    logloss=(-(y*np.log(p)+(1-y)*np.log(1-p))).groupby(z.event).mean().mean(),
                    bias=(100*p-z.y).groupby(z.event).mean().mean(),
                    gain=m['improvement'],low=m['low'],high=m['high'])
    return pd.DataFrame(out).T
def orders(a):
    # Form the choice before attaching outcomes. Use only simultaneous candidates.
    cols='ticker decision event week series domain hash State_edge Curve_edge width mid'.split()
    x=a[cols].copy()
    opportunity=x.sort_values(['decision','hash']).drop_duplicates('event').set_index('event')
    rules={'Always NO':(x.mid>0,None),'10–30¢ YES':(x.mid.ge(10)&x.mid.lt(30),None),'Tight ≤3¢':(x.width<=3,None),
           'Curve ≥5¢':(x.Curve_edge>=5,'Curve_edge'),'State ≥5¢':(x.State_edge>=5,'State_edge')}
    rows=[]
    for label,(mask,col) in rules.items():
        keys=['decision']+([col] if col else [])+['hash']
        chosen=x[mask].sort_values(keys,ascending=[True]+([False] if col else [])+[True]).drop_duplicates('event')
        s=opportunity[['week','series','domain']].join(chosen.set_index('event')[['ticker','decision','State_edge','Curve_edge']])
        s['rule']=label
        rows.append(s.reset_index())
    o=pd.concat(rows,ignore_index=True).merge(exits(a)[['ticker','net','score','gap','fee','half','delay','delayed','cross','resting','y','bid','ask','known','bar']],how='left',on='ticker',validate='m:1')
    o['attempt']=o.ticker.notna()
    o['pending']=o.attempt&o.y.isna()
    for k in ['net','delayed','resting']:
        o.loc[~o.attempt,k]=0
        o.loc[o.pending,k]=np.nan
    o['filled']=o.attempt&~o.pending
    return o
def report(o,block='week'):
    rows={}
    for label,g in o.groupby('rule',sort=False):
        z=g[~g.pending]
        low,high,p=bootstrap(z,block)
        rows[label]=dict(events=len(g),orders=g.attempt.sum(),pending=g.pending.sum(),scored=g.filled.sum(),
                         per_buy=g.loc[g.filled,'net'].mean(),net=z.net.mean(),low=low,high=high,p=p,
                         total_dollars=z.net.sum()/100,delayed=z.delayed.mean(),resting=z.resting.mean())
    t=pd.DataFrame(rows).T
    t['adjusted']=adjust(t)
    return t
def series_check(a):
    e=a[a.score].copy()
    e['gain']=1000*((e.Raw-e.y/100)**2-(e.State-e.y/100)**2)
    t=e.groupby(['series','event']).gain.mean().reset_index()
    return ((t.gain.sum()-t.groupby('series').gain.sum())/(len(t)-t.groupby('series').size())).sort_values()
def by_month(o):
    c=o.copy()
    c['month']=c.week.str[:7]
    return c.groupby(['month','rule']).net.sum().unstack(fill_value=0).sort_index().cumsum()/100
