"""Strict release-date comparison. Never publish pre-release fitted values as OOS."""
from earnings_nl.replay import P,ROOT,H,ledger,signals
from earnings_nl.analysis import PAPER,buys,gain,scoring
import pandas as pd,numpy as np,hashlib,json
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
GATE=pd.Timestamp('2026-12-01T00:00:00Z')
ARTIFACT=pd.Timestamp('2026-11-30T03:29:29Z')
RECIPES={'Price':[],'Fresh':['NewLex','NewCount'],'Blend':['V2'],'NoPassages':['Null'],
         'TextOnly':['Text'],'Neural':['Full'],'Joint':['V2','Full'],'Augmented':['NewLex','NewCount','Full']}

def load_data():
    x=pd.read_csv(P/'scores.csv',keep_default_na=False,na_values=[''])
    x=x[x.clock.eq('Call')].copy()
    for k in ['opened','asof','updated','time','scheduled','bar','fit_through','first_result','known','last_public','new_day']:
        x[k]=pd.to_datetime(x[k],utc=True,format='mixed')
    assert (x.updated<x.time).all() and (x.bar<x.time).all() and (x.opened<x.time).all()
    assert (x.fit_through<x['asof']).all() and (x['asof']<=x.opened).all()
    assert (x.last_public.isna()|(x.last_public<x['asof'])).all()
    assert (x.time<x.first_result).all() and (x.time==x.scheduled-pd.to_timedelta(x.h,unit='h')).all()
    n=pd.read_csv(P/'neural.csv',keep_default_na=False)
    assert set(n.ticker)==set(x.ticker) and n.ticker.is_unique
    x=x.merge(n,on='ticker',validate='m:1')
    assert x.group.eq(x.symbol).all()
    latest=pd.to_datetime(x.latest,utc=True,errors='coerce')
    assert (latest.isna()|(latest+pd.Timedelta(days=7)<x['asof'])).all()
    assert latest.max()<x.time.min()-pd.Timedelta(days=30)
    return x

def forecast(x):
    result=[];coefs=[]
    for h,g in x.groupby('h'):
        tr=g[(g.known<GATE)&(g.time<GATE)]
        te=g[g.time>=GATE].copy()
        assert tr.event.nunique()>=30 and set(tr.event).isdisjoint(te.event)
        assert tr.known.max()<GATE and GATE>ARTIFACT and te.time.min()>=GATE
        te['train_events']=tr.event.nunique()
        te['train_end']=tr.known.max()
        for name,add in RECIPES.items():
            fields=['Market']+add
            def transform(z):
                p=z[fields].to_numpy().clip(.01,.99)
                return np.log(p/(1-p))
            model=LogisticRegression(alpha=1.,max_iter=500,tol=1e-8).fit(transform(tr),tr.y)
            te[name]=model.predict_proba(transform(te))[:,1]
            coefs.append(dict(h=h,model=name,intercept=model.intercept_[0],**dict(zip(fields,model.coef_[0]))))
        result.append(te)
    z=pd.concat(result,ignore_index=True)
    fields=['ticker','event','time','week','group','h','y','Market','bid','ask','spread','next_bid','next_ask','current','bar','scheduled','known','train_events','train_end','V2','Full','Null','Text','prior_calls','passages','latest',*RECIPES]
    return z[fields],pd.DataFrame(coefs)

def compare(z):
    rows=[]
    for h,g in z.groupby('h'):
        delta=gain(g,'Neural','Price','event')
        scores=scoring(g,list(RECIPES)).Brier
        pooled=pooled_delta(g,'Neural','Price')
        direct=pooled_delta(g,'Neural','Fresh')
        rows.append(dict(hours=h,**delta,**scores.to_dict(),paper=PAPER.get(h),v2_gain=gain(g,'Blend','Price','event')['gain'],
            pooled_low=pooled[1],pooled_high=pooled[2],pooled_increment=direct[0],increment_low=direct[1],increment_high=direct[2],
            pooled_v2=gain(g,'Blend','Price','event')['pooled'],pooled_fresh=gain(g,'Fresh','Price','event')['pooled'],
            vs_fresh=gain(g,'Neural','Fresh','event')['gain'],passage_gain=gain(g,'Neural','NoPassages','event')['gain'],
            vs_v2=gain(g,'Neural','Blend','event')['gain'],train=g.train_events.iloc[0],
            covered=g[g.prior_calls>0].event.nunique(),latest_slot=g.current.sum()))
    return pd.DataFrame(rows).set_index('hours').loc[H]

def pooled_delta(g,model,ref):
    # Clustered ratio of sums. A sampled call contributes every one of its terms.
    diff=1000*((g[ref]-g.y)**2-(g[model]-g.y)**2)
    b=diff.groupby(g.event).agg(['size','sum'])
    draw=np.random.default_rng(3426).integers(len(b),size=(5000,len(b)))
    sample=b['sum'].to_numpy()[draw].sum(1)/b['size'].to_numpy()[draw].sum(1)
    return (diff.mean(),*np.quantile(sample,[.025,.975]))

def run():
    d=load_data()
    z,c=forecast(d)
    changed=d.copy()
    changed.loc[changed.known>=GATE,'y']=1-changed.y
    changed[['next_ask','next_bid']]=np.nan
    alt,cc=forecast(changed)
    pd.testing.assert_frame_equal(c,cc)
    pd.testing.assert_frame_equal(z[list(RECIPES)],alt[list(RECIPES)])
    # Only calls whose complete five-checkpoint decision window starts after release.
    def book(a):return a[(a.h>=24)&(a.scheduled>=GATE+pd.Timedelta(hours=168))]
    a=book(z)
    orders=[]
    for k in RECIPES:
        pd.testing.assert_frame_equal(signals(a,k),signals(book(alt),k))
        t=ledger(a,k)
        assert t.ticker.is_unique
        orders.append(t)
    orders=pd.concat(orders,ignore_index=True)
    summary=buys(orders).reindex(RECIPES) if len(orders) else pd.DataFrame(index=list(RECIPES))
    summary['orders']=summary.get('orders',pd.Series(dtype=float)).fillna(0)
    h=compare(z)
    for obj,s,idx in [(z,'test',False),(c,'coefficients',False),(orders,'orders',False),(summary,'trades',True),(h,'horizons',True)]:
        obj.to_csv(P/('neural_'+s+'.csv'),index=idx)
    files=[*P.glob('neural*.csv'),P/'scores.csv',P/'encoder.json',*ROOT.glob('neural*.py'),ROOT/'november.py',ROOT/'get_encoder.py']
    (P/'nn_manifest.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    print(h.round(6).to_string())
    print(summary.round(3).to_string())
    print('Checks passed',len(z),z.event.nunique(),len(a),a.event.nunique())
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
