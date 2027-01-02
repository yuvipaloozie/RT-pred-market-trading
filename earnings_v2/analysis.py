"""Equal-call diagnostic tables used by all V2 reports."""
from combined.figures import *
from combined.trading import scoring,interval,compare,weight
from earnings_v2.corpus import P,ROOT,market
import json
MODELS=['Prior','Base','Language','Topic','Mapping','Listing','Attention','Boost','NoAttention','V2']
def data():
    f=pd.read_csv(P/'predictions.csv',keep_default_na=False,na_values=[''])
    for k in ['time','first','opened','known','asof','fit_through','through','settled','first_result']:
        if k in f:f[k]=pd.to_datetime(f[k],utc=True,format='mixed')
    x=load('quotes')
    q=x[x.domain.eq('Earnings')&x.h.eq(6)][['ticker','time','mid','bid','ask','next_bid','next_ask','spread']]
    a=f.merge(q,on='ticker',validate='one_to_one')
    u=a.drop_duplicates('event')[['event','late','week']]
    t=a[a.mid.notna()].copy()
    t['Market']=t.mid/100
    return f,u,t
def scores(x,keys=MODELS,ref='Base'):
    s=scoring(x.assign(Market=x[ref]) if ref!='Market' else x,keys)
    s['skill_pct']=100*s.gain/(1000*s.loc[ref,'Brier'])
    return s
def effect(x,a,b,cluster='week'):
    v=x.assign(gain=1000*((x[b]-x.y)**2-(x[a]-x.y)**2))
    q=v.groupby(['event',cluster]).gain.mean().reset_index()
    lo,hi=interval(q,'gain',cluster)
    return dict(calls=len(q),contracts=len(x),clusters=q[cluster].nunique(),gain=q.gain.mean(),low=lo,high=hi)
def ablate(x):
    return pd.DataFrame({label:effect(x,a,b) for label,a,b in [
        ('Language','Language','Base'),('Related topics','Topic','Language'),('Mapping flag','Mapping','Topic'),
        ('Listing activity','Listing','Mapping'),('Wikipedia edits','Attention','Listing'),
        ('Both attention sources + flag','V2','NoAttention'),('Full V2 vs Base','V2','Base')]}).T
def calibration(x,k='V2'):
    # Each film or issuer event has one unit across all bins.
    p=x[k]
    z=pd.DataFrame(dict(w=weight(x),p=p*weight(x),y=x.y*weight(x),event=x.event))
    a=z.groupby(pd.cut(p,np.linspace(0,1,11),include_lowest=True),observed=True)
    t=a[['p','y','w']].sum()
    t[['p','y']]=t[['p','y']].div(t.w,axis=0)
    t['contracts']=a.size()
    t['calls']=a.event.nunique()
    t['error']=t.p-t.y
    return t
def reliability_plot(x,models,title):
    fig,(ax,)=panels(height=4.1)
    ax.plot([0,100],[0,100],color=GRAY,ls='--')
    for k,c in zip(models,[BLUE,RED,GRAY]):
        z=calibration(x,k)
        ax.plot(100*z.p,100*z.y,marker='o',label=k,color=c)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Forecast YES (%)',ylabel='Observed YES (%)')
    ax.set_title(title,loc='left')
    ax.legend()
    finish(fig)
def scenarios2(u,t):
    return pd.DataFrame({k:compare(u,t,['V2'],**v).loc['V2'] for k,v in [
        ('At ask',dict(slip=0)),('Ask + 1¢',{}),('Ask + 3¢',dict(slip=3)),('One hour later',dict(delay=True)),
        ('YES only',dict(side='YES')),('NO only',dict(side='NO'))]}).T
def lang_score(a):
    rows={}
    for k in ['broad','rate4','transfer']:
        p=a[k].clip(.00001,.99999)
        rows[k]=dict(Brier=((p-a.y)**2).mean(),log_loss=-np.mean(a.y*np.log(p)+(1-a.y)*np.log1p(-p)),
                     bias=100*(p-a.y).mean())
    return pd.DataFrame(rows).T
def plot_bar(s,title,unit,fmt='%.3f'):
    fig,(ax,)=panels(height=max(3,.43*len(s)+1))
    bars(ax,s,title,unit,fmt=fmt)
    finish(fig)
