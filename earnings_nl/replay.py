"""Isolate archived snapshots, monthly out-of-sample calibration and order accounting."""
from earnings_nl.collect import *
from combined.data import quote
from combined.model import logit
from combined.trading import fees
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import numpy as np,json,hashlib

MODELS={'Price':['Market'],'Book':['Market','width'],'History':['Market','Lex'],
        'Segment':['Market','Lex','Count'],'Blend':['Market','V2'],
        'Combined':['Market','Lex','Count','V2'],'SegmentsBook':['Market','width','Lex','Count'],
        'BlendBook':['Market','width','V2'],
        'Fresh':['Market','NewLex','NewCount'],'FreshV2':['Market','NewLex','NewCount','V2']}
OPEN=[1,6,24]
def bars(path):
    if not path.exists():return {}
    z=c.read(path)
    assert 'period_interval=60' in z['url']
    return {b['end_period_ts']:b for b in z['data']['candlesticks']}
def inputs():
    f=universe()
    for file in ['language.csv','refresh.csv']:
        f=f.merge(pd.read_csv(P/file,keep_default_na=False),on='ticker',validate='1:1',how='left')
    assert f.NewLex.notna().all() and f.Lex.notna().all()
    return f

def snapshots(f):
    rows=[]
    for r in f.itertuples():
        a=bars(c.RAW/'bars'/(r.ticker+'.json.gz')) if r.sampled else {}
        full=ROOT/'raw/hour'/(r.ticker+'.json.gz')
        b=bars(full)
        for clock,h in [('Open',j) for j in OPEN]+[('Call',j) for j in H]:
            if clock=='Open':
                if not r.sampled:continue
                end=r.opened.ceil('h')+pd.Timedelta(hours=h)
                t=end+pd.Timedelta(minutes=1)
                book=a
            else:
                t=r.scheduled-pd.Timedelta(hours=h)
                if not (r.opened<t and r.updated<t):continue
                end=(t-pd.Timedelta(seconds=1)).floor('h')
                book={**a,**b}
            # Only order while open. No forward filling, volume or terminal price screen.
            close=min(r.closed,r.first_result)
            slot=end
            # As-of scoring may use an older candle. Never simulate buying an old quote.
            if clock=='Call':
                book=b
                earlier=[ts for ts in book if ts<=slot.timestamp() and ts>r.opened.timestamp()]
                if earlier:end=pd.Timestamp(max(earlier),unit='s',tz='UTC')
            q=quote(book,end,close) if r.opened<end and t<close else {'reason':'Outside window'}
            nxt=quote(book,slot+pd.Timedelta(hours=1),close)
            trade=np.nan
            last=pd.NaT
            for ts in sorted(book,reverse=True):
                if ts>end.timestamp() or ts<=r.opened.timestamp():continue
                item=book[ts]
                p=item.get('price') or {}
                price=p.get('close_dollars') or p.get('close')
                if price and float(item.get('volume_fp',item.get('volume')) or 0)>0:
                    trade=100*float(price)
                    last=pd.Timestamp(ts,unit='s',tz='UTC')
                    break
            rows.append(dict(ticker=r.ticker,clock=clock,h=h,time=t,bar=end,full=full.exists(),nonempty=bool(b),
                     current=end==slot,age_minutes=(t-end).total_seconds()/60,
                     last_trade=trade,trade_bar=last,next_bid=nxt.get('bid'),next_ask=nxt.get('ask'),**q))
    d=pd.DataFrame(rows).merge(f,on='ticker',validate='m:1')
    assert not d.duplicated(['ticker','clock','h']).any()
    return d

def design(d,cols):
    return np.column_stack([d.width if k=='width' else logit(d[k]) for k in cols])
def fit(tr,te):
    assert tr.known.max()<te['asof'].min() and set(tr.event).isdisjoint(te.event)
    out=te.copy()
    for name,cols in MODELS.items():
        if not set(cols).issubset(te):continue
        m=LogisticRegression(alpha=1.,max_iter=500,tol=1e-8)
        m.fit(design(tr,cols),tr.y)
        out[name]=m.predict_proba(design(te,cols))[:,1]
    out['fit_end']=tr.known.max()
    out['train_calls']=tr.event.nunique()
    out['train_h']=tr.h.iloc[0]
    out['train_clock']=tr.clock.iloc[0]
    return out
def replay(d,filtered=True):
    good=d[d.mid.notna()].copy()
    good['Mid']=good.mid/100
    good['Market']=good.Mid.where(good.spread<=25,good.last_trade/100) if filtered else good.Mid
    good=good[good.Market.between(0,1)].copy()
    good['width']=good.spread/100
    out=[]
    for (clock,h,cut),te in good.groupby(['clock','h','asof']):
        past=good[good.known<cut]
        tr=past[(past.clock==clock)&(past.h==h)]
        if clock=='Call' and tr.event.nunique()<30:
            tr=past[(past.clock=='Open')&(past.h==6)]
        if tr.event.nunique()>=30:out.append(fit(tr,te))
    return pd.concat(out,ignore_index=True) if out else good.iloc[:0]

def same_horizon(x):
    """Secondary study. Refit at Monday UTC, without borrowing opening prices."""
    g=x[x.clock=='Call'].copy()
    g['listing_cut']=g['asof']
    g['asof']=g.time.dt.floor('D')-pd.to_timedelta(g.time.dt.weekday,unit='D')
    out=[]
    for (h,cut),te in g.groupby(['h','asof']):
        past=g[(g.h==h)&(g.known<cut)&(g.time<cut)]
        if past.event.nunique()<30:continue
        z=fit(past,te)
        assert (z.fit_end<z['asof']).all() and (z['asof']<=z.time).all()
        assert z.train_h.eq(h).all() and z.train_clock.eq('Call').all()
        out.append(z)
    return pd.concat(out,ignore_index=True) if out else g.iloc[:0]

def signals(d,k):
    if 'current' in d:d=d[d.current]
    x=d[['ticker','event','time','h','bid','ask']].copy()
    x['p']=d[k]
    yes=100*x.p-x.ask-fees(x.ask)
    no=x.bid-100*x.p-fees(100-x.bid)
    x['side']=np.where(yes>=no,'YES','NO')
    x['edge']=np.maximum(yes,no)
    return x[x.edge>=5].sort_values(['time','edge','ticker'],ascending=[True,False,True]).drop_duplicates('ticker')
def ledger(d,k,one=False):
    x=signals(d,k)
    if one:x=x.drop_duplicates('event')
    x=x.merge(d[['ticker','time','y','next_bid','next_ask','week','group']],on=['ticker','time'],validate='1:1')
    yes=x.side=='YES'
    x['cost']=np.where(yes,x.ask,100-x.bid)
    x['fee']=fees(x.cost)
    x['pay']=100*np.where(yes,x.y,1-x.y)
    x['net']=x.pay-x.cost-x.fee
    x['slip']=np.where(x.cost+1<100,x.pay-x.cost-1-fees(x.cost+1),0)
    later=np.where(yes,x.next_ask,100-x.next_bid)
    x['filled']=later<=x.cost
    x['delay']=np.where(x.filled,x.pay-later-fees(later),0)
    return x.assign(model=k,one=one)
def verify(f,x):
    fresh=f[f.added>0]
    assert (pd.to_datetime(fresh.last_public,utc=True)<fresh['asof']).all()
    assert (pd.to_datetime(fresh.new_day,utc=True)+pd.Timedelta(days=7)<fresh['asof']).all()
    assert np.allclose(f.loc[f.added==0,'Lex'],f.loc[f.added==0,'NewLex'])
    for key in ['fit_through','through','published','last_label']:
        assert (f[key]<f['asof']).all()
    assert (f['asof']<=f.opened).all()
    assert (x.fit_end<x['asof']).all() and (x.bar<x.time).all()
    assert (x.opened<x.bar).all() and (x.time<x.first_result).all()
    assert (x.trade_bar.isna()|(x.trade_bar<=x.bar)).all()
    z=x[x.clock=='Call']
    assert z.full.all() and z.nonempty.all()
    assert (z.scheduled-z.time==pd.to_timedelta(z.h,unit='h')).all()
    assert (z.updated<z.time).all() and (z.time<z.scheduled).all()
    assert (x.bid<x.ask).all() and x[list(MODELS)].isin([np.inf,-np.inf,np.nan]).sum().sum()==0
    assert x.groupby('event')['asof'].nunique().max()==1
def run():
    f=inputs()
    d=snapshots(f)
    x=replay(d)
    verify(f,x)
    cols=['ticker','event','group','clock','h','time','bar','full','reason','week','opened','scheduled','updated','mid','bid','ask','next_bid','next_ask','spread','y','known','asof','first_result','fit_through','through','published','last_label','coverage','month','Base','V2','Lex','Count']
    cols+=['last_trade','trade_bar','nonempty','current','age_minutes','NewLex','NewCount','added','last_public','new_day']
    d[cols].to_csv(P/'inventory.csv',index=False)
    out=cols+['Market','Mid','fit_end','train_h','train_clock','train_calls',*MODELS]
    x[out].to_csv(P/'scores.csv',index=False)
    same_horizon(x)[out+['listing_cut']].to_csv(P/'same_horizon.csv',index=False)
    replay(d,False)[out].to_csv(P/'midpoint.csv',index=False)
    books=[]
    for clock,g in x.groupby('clock'):
        if clock=='Call':g=g[g.h>=24]
        for k in MODELS:
            for one in [False,True]:
                books.append(ledger(g,k,one).assign(clock=clock))
    pd.concat(books).to_csv(P/'orders.csv',index=False)
    files=[EB/'predictions.csv',EB/'calls.csv',EB/'counts.npz',P/'roles.npz',P/'language.csv',P/'test.csv',P/'inventory.csv',P/'scores.csv',P/'orders.csv',P/'midpoint.csv',
        P/'new_calls.csv',P/'refresh.csv',P/'same_horizon.csv',*P.glob('Earnings25.*'),*P.glob('Rogersurf.*'),
        *ROOT.glob('*.py'),*sorted((ROOT/'raw/timing').glob('*.gz')),*sorted((c.RAW/'timing').glob('*.gz')),*sorted((c.RAW/'bars').glob('*.gz')),*sorted((ROOT/'raw/hour').glob('*.gz'))]
    (P/'manifest.json').write_text(json.dumps({p.relative_to(ROOT.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    print(x.groupby(['clock','h']).agg(calls=('event','nunique'),priced=('ticker','size')))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
