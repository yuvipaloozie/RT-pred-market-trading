"""Unit-size replay. Generate orders before joining delayed books and payouts."""
import numpy as np
import pandas as pd
from combined.model import CORE,EXT,weight
from combined.data import DOM,CUT,P
RULES=['Always NO','Always YES']+CORE[1:]
def fees(p):
    return np.ceil(.0007*p*(100-p)-1e-10)

def orders(x,rule='Joint',threshold=3,side=None):
    # Only ticker and event identities, time, forecast and current book enter selection.
    a=x[['ticker','event','time','bid','ask']].copy()
    a['p']=x['Market' if rule.startswith('Always') else rule]
    if rule.startswith('Always'):side=rule.split()[1]
    if rule=='Tax':side='NO'
    for s,p,q in [('YES',a.p,a.ask),('NO',1-a.p,100-a.bid)]:
        f=q+1
        a[s]=(100*p-f-fees(f)).where((f<100)&(side in (None,s)),-np.inf)
    a['side']=np.where(a.YES>a.NO,'YES','NO')
    a['ev']=a[['YES','NO']].max(axis=1)
    valid=np.isfinite(a.ev)&((a.ev>=threshold)|rule.startswith('Always'))
    sort=['time','ticker'] if rule.startswith('Always') else ['time','ev','ticker']
    return a[valid].sort_values(sort,ascending=[k!='ev' for k in sort]).drop_duplicates('event')[['ticker','side','p','ev']]

def settle(x,rule='Joint',slip=1,delay=False,threshold=3,side=None):
    o=orders(x,rule,threshold,side)
    t=o.merge(x,on='ticker',validate='one_to_one')
    yes=t.side.eq('YES')
    b,a=('next_bid','next_ask') if delay else ('bid','ask')
    t['entry']=np.where(yes,t[a],100-t[b])
    t['limit']=np.where(yes,t.ask,100-t.bid)+1
    t['cost']=t.entry+slip
    t['filled']=t.cost.lt(100)
    if delay:t['filled']&=t.cost.le(t.limit+1e-8)
    t['fee']=fees(t.cost)
    t['payout']=100*np.where(yes,t.y,1-t.y)
    t['net']=(t.payout-t.cost-t.fee).where(t.filled,0.)
    t['strategy']=rule
    return t

def opportunities(d,x):
    # Include events without a single valid quote after domain-specific warmup.
    a=d[d.sampled].sort_values(['opened','ticker']).drop_duplicates('event')
    a=a[a.month>=a.domain.map(x.groupby('domain').month.min())]
    return a[['domain','event','week','month','group','late','first']].copy()

def book(u,x,rule='Joint',**kwargs):
    trades=settle(x,rule,**kwargs)
    return u.merge(trades[['event','ticker','side','filled','net','fee','ev','cost','time','settled','payout']],
                   on='event',how='left',validate='one_to_one').assign(
                       net=lambda a:a.net.fillna(0),filled=lambda a:a.filled.eq(True))

def interval(x,key='net',cluster='week',n=5000):
    # Resample blocks including their original event counts. Same draws for paired contrasts.
    a=x.groupby(cluster)[key].agg(['sum','count'])
    if len(a)<5:return (np.nan,np.nan)
    draw=np.random.default_rng(31012).integers(len(a),size=(n,len(a)))
    vals=a['sum'].to_numpy()[draw].sum(1)/a['count'].to_numpy()[draw].sum(1)
    return tuple(np.quantile(vals,[.025,.975]))

def summary(b):
    t=b[b.filled]
    lo,hi=interval(b)
    return dict(events=len(b),weeks=b.week.nunique(),orders=b.ticker.count(),fills=len(t),
                YES=t.side.eq('YES').sum(),NO=t.side.eq('NO').sum(),forecast=t.ev.mean(),
                per_fill=t.net.mean(),per_event=b.net.mean(),low=lo,high=hi,total=b.net.sum()/100)

def compare(u,x,rules=RULES,**kwargs):
    return pd.DataFrame({r:summary(book(u,x,r,**kwargs)) for r in rules}).T

def scoring(x,rules=CORE):
    rows={}
    for k in rules:
        p=x[k].clip(.00001,.99999)
        t=x[['event','week','y','Market']].copy()
        t['brier']=(p-t.y)**2
        t['logloss']=-np.where(t.y,np.log(p),np.log1p(-p))
        t['gap']=100*(p-t.y)
        t['gain']=1000*((t.Market-t.y)**2-t.brier)
        z=t.groupby(['event','week']).mean().reset_index()
        lo,hi=interval(z,'gain')
        rows[k]=dict(events=len(z),contracts=len(t),Brier=z.brier.mean(),log_loss=z.logloss.mean(),
                     gap=z.gap.mean(),gain=z.gain.mean(),low=lo,high=hi)
    return pd.DataFrame(rows).T

def balance(t,start=100):
    # Cents for ledger, dollars for display. Mark unsettled contracts at paid cost plus fees.
    rows=[]
    for r in t[t.filled].itertuples():
        rows+=[(r.time,1,r.ticker,-(r.cost+r.fee),r.cost+r.fee),
               (r.settled,0,r.ticker,r.payout,-(r.cost+r.fee))]
    a=pd.DataFrame(sorted(rows),columns=['at','open','ticker','cashflow','change'])
    a['cash']=start+a.cashflow.cumsum()/100
    a['risk']=a.change.cumsum()/100
    a['equity']=a.cash+a.risk
    a['drawdown']=a.equity-a.equity.cummax().clip(lower=start)
    assert (a.cash>=0).all()
    if len(a):assert np.isclose(a.equity.iloc[-1],start+t.net.sum()/100)
    return a

def paired(x,k,r,mask):
    z=x[mask].copy()
    z['gain']=1000*((z[r]-z.y)**2-(z[k]-z.y)**2)
    q=z.groupby(['event','week']).gain.mean().reset_index()
    lo,hi=interval(q,'gain')
    return dict(contracts=len(z),events=len(q),weeks=q.week.nunique(),gain=q.gain.mean(),low=lo,high=hi)

def multiple(u,x,rules=RULES):
    # Two-sided cluster sign randomization under joint symmetry of weekly P&L.
    z=pd.DataFrame({r:book(u,x,r).groupby('week').net.sum() for r in rules})
    signs=np.random.default_rng(1928).choice([-1.,1.],size=(20000,len(z)))
    null=abs(signs@z.to_numpy())
    p=pd.Series((1+(null>=abs(z.sum().to_numpy())-1e-8).sum(axis=0))/20001,index=z.columns).sort_values()
    adj=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return pd.DataFrame({'dollars':z.sum()/100,'p':p,'Holm':adj}).sort_values('p')
