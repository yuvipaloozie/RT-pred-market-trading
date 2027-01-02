"""Fixed-origin probability benchmark. Validation-only model selection per horizon."""
from mentions_pit.panel import *
from scipy.special import expit,logit
CANDIDATES=['Market','Curve','Book']
def design(x,name):
    off=logit(x.mid.to_numpy(float))
    a=[np.ones(len(x)),off]
    if name=='Book':
        a.extend([x.width.to_numpy(float)/25,np.log1p(x.flow.fillna(0).to_numpy(float))/5])
    return np.column_stack(a),off
def fit(x,name):
    X,off=design(x,name)
    beta=np.zeros(X.shape[1])
    y=x.y.to_numpy(float)
    wt=1/x.groupby('cluster').ticker.transform('size').to_numpy()
    for i in range(80):
        p=expit(off+X@beta)
        grad=X.T@(wt*(y-p))-10*beta
        h=X.T@((wt*p*(1-p))[:,None]*X)+10*np.eye(len(beta))
        step=np.linalg.solve(h,grad)
        beta+=step
        if max(abs(step))<1e-9:break
    assert np.isfinite(beta).all() and max(abs(step))<1e-6
    return beta
def predict(x,name,beta):
    if name=='Market':return x.mid.to_numpy()
    X,off=design(x,name)
    return expit(off+X@beta)
def loss(d,k):
    return ((d[k]-d.y)**2).groupby(d.cluster).mean().mean()
def replay(v):
    fits=[];parts=[]
    for (clock,h),g in v.groupby(['clock','h']):
        selected='Market'
        for stage,gate,end in [('validation',CUT1,CUT2),('test',CUT2,END)]:
            train=g[(g.cohort<gate)&(g.decision<gate)&(g.known<gate)&g.y.notna()]
            d=g[g.partition.eq(stage)].copy()
            if d.empty:continue
            assert (d.decision>=gate).all() and (d.decision<end).all()
            assert not set(train.cluster)&set(d.cluster)
            candidates=['Market']
            if train.cluster.nunique()>=30 and train.y.nunique()==2:
                candidates+=['Curve','Book']
            if selected not in candidates:selected='Market'
            d['stage']=stage
            # Selection uses only outcomes available at the validation boundary.
            mask=(d.known<end)&d.y.notna()
            stats={}
            for name in candidates if stage=='validation' else list(dict.fromkeys(['Market',selected])):
                beta=[] if name=='Market' else fit(train,name)
                d[name]=predict(d,name,beta)
                if stage=='validation':stats[name]=loss(d.loc[mask],name)
                fits.append(dict(clock=clock,h=h,stage=stage,model=name,fit_cut=gate,eval_cut=end,
                  fit_n=len(train),fit_groups=train.cluster.nunique(),last_label=train.known.max(),last_decision=train.decision.max(),
                  first_eval=d.decision.min(),coeff=json.dumps(list(beta)),brier=loss(d.loc[mask],name),groups=d.loc[mask,'cluster'].nunique()))
            if stage=='validation' and d.loc[mask,'cluster'].nunique()>=10:
                selected=min(stats,key=stats.get)
            d['chosen']=selected
            d['prediction']=d[selected]
            d['evaluate']=mask
            parts.append(d[['id','event','cluster','ticker','domain','week','clock','h','stage','decision','known','y','Market','chosen','prediction','evaluate']])
    return pd.concat(parts,ignore_index=True),pd.DataFrame(fits)
def metrics(g):
    t=g[g.evaluate].copy()
    a=dict(rows=len(g),scored=len(t),groups=t.cluster.nunique(),weeks=t.week.nunique(),chosen=g.chosen.iloc[0])
    if not len(t):return a
    t['base']=(t.Market-t.y)**2
    t['score']=(t.prediction-t.y)**2
    t['delta']=t.base-t.score
    t['bias']=100*(t.prediction-t.y)
    t['logloss']=-(t.y*np.log(t.prediction.clip(.000001,.999999))+(1-t.y)*np.log1p(-t.prediction.clip(.000001,.999999)))
    z=t.groupby('cluster').agg(base=('base','mean'),score=('score','mean'),delta=('delta','mean'),bias=('bias','mean'),logloss=('logloss','mean'),week=('week','first'))
    a.update(raw=z.base.mean(),brier=z.score.mean(),gain=z.delta.mean(),bias=z.bias.mean(),logloss=z.logloss.mean())
    w=z.groupby('week').delta.agg(['sum','size'])
    if len(w)>=10 and len(z)>=30 and t.y.nunique()==2:
        ix=np.random.default_rng(7221).integers(0,len(w),size=(4000,len(w)))
        vals=w['sum'].to_numpy()[ix].sum(axis=1)/w['size'].to_numpy()[ix].sum(axis=1)
        a.update(low=np.quantile(vals,.025),high=np.quantile(vals,.975))
    return a
def results(pred):
    a=pd.DataFrame([dict(clock=c,h=h,stage=s,**metrics(g)) for (c,h,s),g in pred.groupby(['clock','h','stage'])])
    for k in ['low','high']:
        if k not in a:a[k]=np.nan
    return a
def run():
    v=read()
    forecasts,history=replay(v)
    a=results(forecasts)
    forecasts.to_csv(P/'predictions.csv.gz',index=False)
    history.to_csv(P/'fits.csv',index=False)
    a.to_csv(P/'metrics.csv',index=False)
    print(a[a.stage=='test'].round(5).to_string(index=False))
if __name__=='__main__':run()
