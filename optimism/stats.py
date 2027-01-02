"""Event means, block inference and paired contrasts. All money in cents."""
from optimism.panel import *
from math import erfc,sqrt
MEAS=['mid','y','gap','half','slip','fee','net','yesnet']
def read():
    u=pd.read_csv(P/'inventory.csv.gz',keep_default_na=False,na_values=[''],dtype={'token':str,'hash':str})
    for k in ['opened','start','known','closed','fetched']:u[k]=pd.to_datetime(u[k],utc=True,format='mixed')
    a=pd.read_csv(P/'bars.csv.gz',parse_dates=['bar'])
    z=outcomes(u,a,features(u,a))
    return u,z
def sample(u,z):
    keep=u.speech & (u.opened<END)
    # Freeze the coverage tier in the snapshot. No access to outcomes or quote values.
    r=u[keep]
    census=r.download.mean()>=.99
    keys=r if census else r[r.slot.eq(1)]
    return z[z.ticker.isin(keys.ticker)].copy(),keys,('All listings' if census else 'One per opening batch')
def bootstrap(x,key='week',value='net',n=4000):
    g=x.groupby(key)[value].agg(['sum','count'])
    if len(g)<10:return np.nan,np.nan,np.nan
    rng=np.random.default_rng(7351)
    a,b=g['sum'].to_numpy(),g['count'].to_numpy()
    draws=[]
    for k in range(0,n,100):
        i=rng.integers(0,len(g),size=(min(100,n-k),len(g)))
        draws.append(a[i].sum(axis=1)/b[i].sum(axis=1))
    v=np.concatenate(draws)
    se=v.std(ddof=1)
    p=erfc(abs(x[value].mean())/se/sqrt(2)) if se>1e-10 else np.nan
    return *np.quantile(v,[.025,.975]),p
def adjust(t,key='p'):
    a=t[key].fillna(1).to_numpy()
    i=np.argsort(a)
    out=np.empty(len(a))
    out[i]=np.minimum(1,np.maximum.accumulate(a[i]*np.arange(len(a),0,-1)))
    return pd.Series(out,index=t.index).where(t[key].notna())
def summarize(x,block='week',value='net',infer=True):
    cols=[k for k in dict.fromkeys(MEAS+[value]) if k in x]
    z=x.groupby('event').agg({**{k:'mean' for k in cols},'week':'first','series':'first'}).reset_index()
    d=dict(n=len(x),events=len(z),weeks=z.week.nunique(),**z[cols].mean().to_dict())
    if 'y' in z:
        d['yes_events']=int((z.y>0).sum())
        d['no_events']=int((z.y<100).sum())
    if infer:
        d['low'],d['high'],d['p']=bootstrap(z,block,value)
        if value=='net' and 'gap' in z:d['gap_lo'],d['gap_hi'],d['gap_p']=bootstrap(z,block,'gap')
        if 'y' in z and value in ['gap','net'] and min(d['yes_events'],d['no_events'])<5:
            for k in ['low','high','p','gap_lo','gap_hi','gap_p']:d[k]=np.nan
    return d
def groups(x,key,**kwargs):
    t=pd.DataFrame({str(k):summarize(g,**kwargs) for k,g in x.groupby(key,observed=True)}).T
    for col in ('p','gap_p'):
        if col in t:t[col+'_holm']=adjust(t,col)
    return t
def media_bridge(x):
    """Post hoc media diagnostic. Keep series weights constant across periods."""
    z=x[x.domain.eq('Media')].copy()
    z['period']=np.where(z.decision<pd.Timestamp('2026-07-01',tz='UTC'),'Earlier','Later')
    e=z.groupby(['series','period','event'])[MEAS].mean().reset_index()
    mean=e.groupby(['series','period'])[MEAS].mean()
    n=e.groupby(['series','period']).size().unstack().fillna(0)
    rows={}
    for minimum in [0,1,5]:
        ix=n[(n.min(axis=1)>=minimum)].index
        if len(ix)==0:continue
        for period in ['Earlier','Later']:
            g=e[e.period.eq(period)&e.series.isin(ix)]
            if g.empty:continue
            if minimum:
                weight=n.loc[ix].sum(axis=1)
                m=mean.xs(period,level=1).loc[ix].mul(weight/weight.sum(),axis=0).sum()
            else:m=g[MEAS].mean()
            label={0:'All',1:'Shared series',5:'5+ each period'}[minimum]
            rows[label+' · '+period]=dict(events=len(g),series=len(ix) if minimum else g.series.nunique(),**m.to_dict())
    return pd.DataFrame(rows).T,n.join(mean.gap.unstack().add_suffix(' gap'))
def slot_sensitivity(u,z):
    w=z[z.speech&z.h.eq(6)&z.score]
    one=w[w.slot.eq(1)]
    a=groups(one,'domain',infer=False)
    b=groups(w,'domain',infer=False)
    return pd.concat([a[['events','gap','net']].add_prefix('hash_'),b[['events','gap','net']].add_prefix('available_')],axis=1)
def coverage(u,z):
    a=u.groupby('domain').agg(series=('series','nunique'),listings=('ticker','size'),events=('event','nunique'),batches=('slot',lambda s:s.eq(1).sum()),files=('download','sum'),binary=('y','count'))
    b=z[z.h==6].groupby('domain').agg(open_now=('live','sum'),scored=('score','sum'))
    return a.join(b).fillna(0)
def ladder(x):
    z=x[x.h.eq(6)].copy()
    z['stage']=np.select([~z.live,~z.observed,~z.valid,z.y.isna()],['Closed or past cutoff','No exact bar','Invalid or one-sided','No binary label'],'Scored')
    return pd.crosstab(z.domain,z.stage,margins=True)
def matched(x):
    # Compare fixed definitions on a common price, spread and sector distribution.
    out={}
    tests={'New code':x.prior.eq(0),'Repeated 5+':x.attention.ge(5),'Watch list':x.salient.eq('Watch list'),
           'Positive volume':x.flow.gt(0),'21+ listings':x.siblings.gt(20),'Spread ≤3¢':x.width.le(3)}
    for label,test in tests.items():
        a=x.assign(flag=test.astype(float),price=np.floor(x.mid/5),spread=x.liquidity)
        strata=['domain','price']+([] if label=='Spread ≤3¢' else ['spread'])
        # Weighted within-cell least squares with one total unit per event.
        a['w']=1/a.groupby('event').ticker.transform('size')
        a['wf']=a.w*a.flag
        g=a.groupby(strata)
        a['resid']=a.flag-g.wf.transform('sum')/g.w.transform('sum')
        a=a[a.resid.abs()>1e-10].copy()
        if a.empty:continue
        a['den']=a.w*a.resid**2
        row=dict(contracts=len(a),events=a.event.nunique(),weeks=a.week.nunique(),exposed=int(a.flag.sum()))
        for y in ['gap','net']:
            a['num']=a.w*a.resid*a[y]
            beta=a.num.sum()/a.den.sum()
            cell=a.groupby(strata)
            a['wy']=a.w*a[y]
            r=a[y]-cell.wy.transform('sum')/cell.w.transform('sum')-beta*a.resid
            influence=(a.w*a.resid*r).groupby(a.week).sum()
            se=np.linalg.norm(influence)/a.den.sum()
            row[y]=beta
            if y=='gap':
                row.update(low=beta-1.96*se,high=beta+1.96*se,p=erfc(abs(beta/se)/sqrt(2)) if se and len(influence)>=10 else np.nan)
        out[label]=row
    t=pd.DataFrame(out).T
    t['adjusted']=adjust(t)
    return t
def path(x):
    a=x[x.score]
    common=a.groupby('ticker').size()
    fixed=a[a.ticker.isin(common[common==len(H)].index)]
    rows={}
    for h in H:
        b=a[a.h==h]
        c=fixed[fixed.h==h]
        m=summarize(b,infer=False)
        n=summarize(c,infer=False)
        rows[h]=dict(contracts=len(b),events=m['events'],gap=m['gap'],half=m['half'],net=m['net'],paired_n=len(c),paired_events=n['events'],fixed_gap=n['gap'],fixed_half=n['half'],fixed_net=n['net'])
    return pd.DataFrame(rows).T
def transition(x,h=24):
    a=x[x.score&(x.h==1)].copy()
    b=x[x.score&(x.h==h)][['ticker','mid','net','half','gap']]
    w=a.merge(b,on='ticker',suffixes=('','_end'),validate='1:1')
    w['change']=w.mid_end-w.mid
    w['cost_change']=w.half_end-w.half
    w['return_change']=w.net_end-w.net
    return w
def bounds(x):
    a=x[x.live&x.valid].copy()
    a['worst']=a.mid-a.y.fillna(100)
    a['best']=a.mid-a.y.fillna(0)
    return a.groupby(['domain','event'])[['worst','best']].mean().groupby('domain').mean()
def decompose(x):
    t=groups(x,'domain',infer=False)
    return t[['gap','half','slip','fee','net']].sort_values('net',ascending=False)
def bands(x):
    return groups(x,'band').sort_index()
def fees_stress(x):
    y=x.copy()
    for sl in [0,1,3,5]:
        cost=(100-y.bid+sl).clip(upper=100)
        y[f'{sl}¢ slip']=100-y.y-cost-fees(cost)
    return y.groupby(['domain','event'])[[f'{s}¢ slip' for s in [0,1,3,5]]].mean().groupby('domain').mean()
def regimes(x):
    w=x.copy()
    w['quarter']=w.decision.dt.year.astype(str)+' Q'+w.decision.dt.quarter.astype(str)
    return groups(w,'quarter')
def exits(x):
    # Every attempt remains in the denominator, including no subsequent book.
    a=x.copy()
    a['limit']=100-a.bid-1
    a['delay']=a.later.gt(0)&a.later.lt(a.later_ask)&a.later_ask.lt(100)&((a.bar+pd.Timedelta(hours=1,minutes=1))<a.closed)&(a.first_post.isna()|((a.bar+pd.Timedelta(hours=1,minutes=1))<a.first_post))
    cost=(101-a.later).clip(upper=100)
    a['delayed']=np.where(a.delay,100-a.y-cost-fees(cost),0)
    # Bar high includes the first minute. A clean delayed cross instead uses the next end snapshot.
    a['cross']=a.delay & (a.later>=a.bid+1)&a.limit.gt(0)
    a['resting']=np.where(a.cross,100-a.y-a.limit-fees(a.limit),0)
    return a
def vertical_controls(x):
    """Standardize to each target domain over comparable observed strata."""
    z=x.copy()
    z['q']=z.decision.dt.year*4+z.decision.dt.quarter
    z['weight']=1/z.groupby('event').ticker.transform('size')
    cols=['band','liquidity','q']
    def cell(a):
        b=a.assign(numer=a.gap*a.weight,earn=a.net*a.weight)
        g=b.groupby(cols)
        return g.agg(n=('event','nunique'),w=('weight','sum'),total=('numer','sum'),pay=('earn','sum'))
    rows={}
    for name,a in z.groupby('domain'):
        target=cell(a)
        rest=cell(z[z.domain!=name])
        t=target.join(rest.add_suffix('_ref'),how='inner')
        t=t[t.n_ref>=3]
        if not len(t):continue
        weights=t.w/t.w.sum()
        counter=(weights*t.total_ref/t.w_ref).sum()
        actual=t.total.sum()/t.w.sum()
        rows[name]=dict(retained_pct=100*t.w.sum()/target.w.sum(),cells=len(t),actual=actual,reference=counter,
                        difference=actual-counter,net_diff=t.pay.sum()/t.w.sum()-(weights*t.pay_ref/t.w_ref).sum())
    return pd.DataFrame(rows).T
def dominance(x):
    t=x.groupby(['domain','series','event'])[['gap','net']].mean().reset_index()
    rows={}
    for name,a in t.groupby('domain'):
        b=a.groupby('series').agg(n=('event','size'),gap=('gap','sum'),net=('net','sum'))
        if len(b)<2:continue
        k=b.n.idxmax()
        diff=(a.gap.sum()-b.gap)/(len(a)-b.n)
        earn=(a.net.sum()-b.net)/(len(a)-b.n)
        rows[name]=dict(events=len(a),series=len(b),largest=k,share=100*b.at[k,'n']/len(a),all_gap=a.gap.mean(),omit_largest=diff[k],
                        gap_min=diff.min(),gap_max=diff.max(),net_min=earn.min(),net_max=earn.max())
    return pd.DataFrame(rows).T
def timing_split(x):
    a=x.copy()
    a['period']=np.where(a.decision<pd.Timestamp('2026-07-01',tz='UTC'),'Earlier','Later')
    return a.groupby(['domain','period','event'])[['gap','net']].mean().groupby(['domain','period']).agg(events=('gap','size'),gap=('gap','mean'),net=('net','mean'))
def longshots(x):
    a=x[x.mid<30].copy()
    a['bucket']=pd.cut(a.mid,[0,5,10,15,20,25,30],right=False)
    a['loss']=a.y/100
    a['budget']=a.bid-a.fee-a.slip
    s=a.groupby(['bucket','event'],observed=True)[['loss','budget','net']].mean()
    t=s.groupby('bucket',observed=True).agg(events=('loss','size'),loss_rate=('loss','mean'),allowable=('budget','mean'),net=('net','mean'))
    t['loss_rate']*=100
    t['one_more_loss']=t.net-100/t.events
    t['three_more_losses']=t.net-300/t.events
    t.index=t.index.astype(str)
    return t
