"""Same-call counterfactuals to explain EDA-02. All final fields are audit-only."""
from combined.compare_collect import original,siblings,c
from combined.data import P,quote
import numpy as np,pandas as pd

def at_close(bars,end):
    target=end-72*3600
    b=max((b for b in bars if target-86400<=b['ts']<=target),key=lambda b:b['ts'],default=None)
    if not b or not b.get('bid') or not b.get('ask'):return {}
    bid,ask=float(b['bid']),float(b['ask'])
    if not 0<bid<=ask<1:return {}
    cost=min(1.,1-bid+.01)
    return dict(bid=100*bid,ask=100*ask,mid=50*(bid+ask),half=50*(ask-bid),
                age=(target-b['ts'])/3600,cost=100*cost,fee=np.ceil(7*cost*(1-cost)))

def normalized(path):
    for b in c.read(path)['data']['candlesticks']:
        row={'ts':b['end_period_ts']}
        for s in ('bid','ask'):
            val=b.get('yes_'+s) or {}
            row[s]=val.get('close_dollars') or val.get('close')
        yield row

def inventory():
    src=original()
    rows=[]
    for m in siblings():
        k=m['ticker']
        z=src.get(k)
        if z:
            assert all(z[key]==m[key] for key in ['event_ticker','result','open_time','close_time'])
            assert float(z['volume'])==float(m['volume_fp'])
        end=c.stamp(m['close_time'])
        rows.append(dict(ticker=k,event=m['event_ticker'],selected=bool(z),close=end,
            opened=c.stamp(m['open_time']),y=int(m['result']=='yes'),volume=float(m['volume_fp']),
            **(at_close(z['candles'],end) if z else {})))
    r=pd.DataFrame(rows)
    r['priced']=r.mid.notna()
    r['net']=100*(1-r.y)-r.cost-r.fee
    r['passes']=r.volume.ge(300)
    r['kept_call']=r.event.isin(r[r.priced].event)
    assert r.selected.sum()==len(src)==110 and r.priced.sum()==101
    assert np.isclose(r[r.priced].groupby('event').net.mean().mean(),25.188095,atol=.0005)
    return r

def selection(r):
    z=r[r.kept_call].copy()
    a=z[z.passes].copy()
    # Expected retention probability when final closing times tie at the fifth row.
    a['ahead']=a.groupby('event').close.rank(method='min',ascending=False)-1
    a['tied']=a.groupby(['event','close']).ticker.transform('size')
    a['chance']=((5-a.ahead)/a.tied).clip(0,1)
    assert (a.groupby('event').selected.sum()==5).all()
    assert a[a.selected].chance.gt(0).all() and a[~a.selected].chance.lt(1).all()
    assert np.allclose(a.groupby('event').chance.sum(),5)
    out=pd.DataFrame(dict(all_terms=z.groupby('event').y.mean(),volume=a.groupby('event').y.mean(),
        latest_five=(a.chance*a.y).groupby(a.event).sum()/5,chosen=a[a.selected].groupby('event').y.mean(),
        priced=a[a.priced].groupby('event').y.mean(),others=a[~a.priced].groupby('event').y.mean(),
        close_span_s=a.groupby('event').close.agg(lambda x:x.max()-x.min())))
    rng=np.random.default_rng(561)
    # Random subsets within the same calls, conditioning on each call's number of YES outcomes.
    draws=np.zeros(50000)
    for _,g in a.groupby('event'):
        draws+=rng.hypergeometric(g.y.sum(),len(g)-g.y.sum(),5,len(draws))/5
    return out,100*draws/len(out)

def economics(z):
    z=z.dropna(subset=['net']).copy()
    z['actual']=100*z.y
    z['gap']=z.mid-z.actual
    z['slippage']=z.cost-(100-z.bid)
    by=z.groupby('event')[['actual','mid','gap','half','slippage','fee','net']].mean()
    assert np.allclose(by.net,by.gap-by.half-by.slippage-by.fee)
    return pd.Series(dict(calls=len(by),phrases=len(z),**by.mean().to_dict()))

def close_counterfactual(r):
    rows=[]
    for row in r.itertuples():
        p=c.RAW/'comparison/daily'/(row.ticker+'.json.gz')
        if not p.exists():raise FileNotFoundError(p)
        rows.append(dict(ticker=row.ticker,**at_close(normalized(p),row.close)))
    z=r[['ticker','event','selected','priced','kept_call','passes','y','close','opened']].merge(pd.DataFrame(rows),on='ticker',validate='one_to_one')
    z['net']=100*(1-z.y)-z.cost-z.fee
    return z[z.kept_call].copy()

def open_counterfactual(r):
    rows=[]
    for row in r[r.kept_call].itertuples():
        p=c.RAW/'bars'/(row.ticker+'.json.gz')
        if not p.exists():p=c.RAW/'comparison/open'/(row.ticker+'.json.gz')
        rec=c.read(p)['data']['candlesticks']
        tm=pd.Timestamp(row.opened,unit='s',tz='UTC').ceil('h')+pd.Timedelta(hours=6)
        b=quote({v['end_period_ts']:v for v in rec},tm,pd.Timestamp(row.close,unit='s',tz='UTC'))
        if b.get('bid',0)<=1:continue
        cost=101-b['bid']
        fee=np.ceil(.0007*cost*(100-cost)-1e-10)
        rows.append(dict(ticker=row.ticker,event=row.event,y=row.y,half=b['spread']/2,cost=cost,
                         fee=fee,net=100*(1-row.y)-cost-fee,**b))
    return pd.DataFrame(rows)

def matched(r,x):
    """Separate selection, eligibility, timing, and menu changes with equal event weights."""
    near=close_counterfactual(r)
    opened=open_counterfactual(r)
    base=r[r.priced]
    early=x[(x.domain=='Earnings')&x.h.eq(6)&x.bid.gt(1)].copy()
    early['half']=early.spread/2
    early['cost']=101-early.bid
    early['fee']=np.ceil(.0007*early.cost*(100-early.cost)-1e-10)
    early['net']=100*(1-early.y)-early.cost-early.fee
    selected=near[near.selected]
    eligible=near[near.passes]
    both=set(near[near.net.notna()].ticker)&set(opened.ticker)
    close_match=near[near.ticker.isin(both)]
    open_match=opened[opened.ticker.isin(both)]
    sets={'EDA original':base,'Same picks, refetched':selected,'Keep volume, drop sort':eligible,
          'All phrases at T−72':near,'Matched at T−72':close_match,'Matched at open +6':open_match,
          'All phrases at open +6':opened,'MN on those calls':early[early.event.isin(near.event)],
          'MN across all calls':early}
    estimates=pd.DataFrame({name:economics(z) for name,z in sets.items()}).T
    for name in ['Same picks, refetched','Keep volume, drop sort','All phrases at T−72']:
        assert estimates.at[name,'calls']==21
    assert np.isclose(estimates.loc['Matched at T−72','actual'],estimates.loc['Matched at open +6','actual'])
    effects=pd.DataFrame({name:z.groupby('event').net.mean() for name,z in sets.items() if name!='MN across all calls'})
    effects['sorting_delta']=effects['Same picks, refetched']-effects['Keep volume, drop sort']
    effects['clock_delta']=effects['Matched at open +6']-effects['Matched at T−72']
    return estimates,effects

def paired_stats(r,effects):
    from combined.trading import interval
    events=r[r.priced].groupby('event').close.min()
    days=pd.to_datetime(events,unit='s',utc=True)
    week=(days-pd.to_timedelta(days.dt.weekday,unit='D')).dt.strftime('%Y-%m-%d')
    t=effects.join(week.rename('week'))
    rows={}
    for k in ['Same picks, refetched','Keep volume, drop sort','All phrases at T−72','sorting_delta','clock_delta']:
        z=t[t[k].notna()]
        lo,hi=interval(z,k)
        rows[k]=dict(calls=len(z),weeks=z.week.nunique(),mean=z[k].mean(),low=lo,high=hi)
    return pd.DataFrame(rows).T

def random_five(r,reps=20000):
    """Randomize five priced volume-qualified labels within each call."""
    eligible=close_counterfactual(r)
    rng=np.random.default_rng(9821)
    totals=np.zeros(reps)
    n=0
    for _,z in eligible[eligible.passes & eligible.net.notna()].groupby('event'):
        assert len(z)>=5
        ranks=np.argpartition(rng.random((reps,len(z))),4,axis=1)[:,:5]
        totals+=np.nanmean(z.net.to_numpy()[ranks],axis=1)
        n+=1
    return totals/n

def common_deadline(r):
    """Equalize the retrospective clock within each call to its first close."""
    chosen=[]
    calls=r[r.kept_call&r.passes].copy()
    calls['anchor']=calls.groupby('event').close.transform('min')
    for row in calls.itertuples():
        bars=normalized(c.RAW/'comparison/daily'/(row.ticker+'.json.gz'))
        b=at_close(bars,row.anchor)
        if b:
            chosen.append(dict(ticker=row.ticker,event=row.event,selected=row.selected,y=row.y,
                          net=100*(1-row.y)-b['cost']-b['fee'],**b))
    frame=pd.DataFrame(chosen)
    return pd.DataFrame({'Original picks':economics(frame[frame.selected]),'All volume-qualified':economics(frame)}).T

def price_match(r):
    newer=close_counterfactual(r)
    joined=r[r.priced].merge(newer[['ticker','bid','ask','net']],on='ticker',validate='one_to_one',suffixes=('_old','_new'))
    return {key:int(np.isclose(joined[key+'_old'],joined[key+'_new']).sum()) for key in ['bid','ask','net']}

if __name__=='__main__':
    r=inventory()
    t,sim=selection(r)
    print(economics(r))
    print(t.mean(),t.median())
    print(np.quantile(sim,[.025,.5,.975]),(sim<=100*t.chosen.mean()).sum())
    print(t.round(3).to_string())
