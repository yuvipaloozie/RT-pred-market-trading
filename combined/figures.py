"""Shared presentation and paired diagnostics for the MN series."""
from mentions.visuals import panels,finish,two_bars,bars,heat,metrics,table,BLUE,RED,GREEN,GRAY
from combined.pipeline import inputs,load
from combined.trading import *
from combined.model import CORE,EXT
from IPython.display import display,HTML

def show(html):display(HTML(html))
def note(s):show('<p>'+s+'</p>')
def detail(x,label):show(table(x,label))
def badges(*pairs):show(metrics(pairs))

def compare_plot(t,title,unit,fmt='%.1f',height=None):
    fig,(ax,)=panels(height=height or max(3,.43*len(t)+1))
    colors=[BLUE,GRAY,GREEN,RED]
    t.plot.barh(ax=ax,color=colors[:len(t.columns)],width=.74)
    ax.set_title(title,loc='left',pad=10)
    ax.grid(axis='x')
    ax.set(xlabel=unit,ylabel='')
    ax.axvline(0,lw=.8,color='black')
    ax.invert_yaxis()
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=4)
    ax.margins(x=.16)
    if fmt:
        for c in ax.containers:ax.bar_label(c,fmt=fmt,padding=3,fontsize=8)
    finish(fig)
def forest(t,title,unit,value='gain'):
    fig,(ax,)=panels(height=max(3,.40*len(t)+1))
    a=t.sort_values(value,ascending=False)
    pos=np.arange(len(a))
    ax.hlines(pos,a.low,a.high,color=BLUE,lw=3)
    ax.scatter(a[value],pos,s=36,color='black',zorder=3)
    ax.set_yticks(pos,a.index)
    ax.invert_yaxis()
    ax.axvline(0,lw=1,ls='--',color=GRAY)
    ax.set_title(title,loc='left',pad=12)
    ax.set_xlabel(unit)
    ax.grid(axis='x')
    finish(fig)

def line_plot(t,title,unit,zero=True):
    fig,(ax,)=panels(height=3.8)
    for (name,a),color,marker in zip(t.items(),[BLUE,GRAY,GREEN,RED],['o','s','^','D']):
        ax.plot(range(len(a)),a,label=name,color=color,marker=marker,ms=4,lw=1.8)
    step=max(1,int(np.ceil(len(t)/11)))
    ax.set_xticks(range(0,len(t),step),t.index.astype(str)[::step],rotation=25,ha='right')
    ax.set_title(title,loc='left',pad=12)
    ax.set_ylabel(unit)
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.23))
    ax.grid(axis='y')
    if zero:ax.axhline(0,lw=.8,color='black')
    finish(fig)

def event_mean(g,col):
    return g.groupby('event')[col].mean().mean()

def bands(x,k='Market'):
    z=x.assign(band=pd.cut(x[k]*100,range(0,101,20),labels=['0–20','20–40','40–60','60–80','80–100'],include_lowest=True))
    z=z.groupby(['band','event'],observed=True)[[k,'y','spread']].mean().reset_index()
    return z.groupby('band',observed=True).agg(pred=(k,'mean'),actual=('y','mean'),events=('event','size'),spread=('spread','mean'))

def reliability(x,keys=('Market','Joint')):
    fig,axes=panels(2,4)
    for domain,ax in zip(DOM,axes):
        g=x[x.domain==domain]
        for k,col,shape in zip(keys,[BLUE,RED,GREEN],['o','s','^']):
            b=bands(g,k)
            ax.plot(100*b.pred,100*b.actual,color=col,label=k,lw=1.6)
            ax.scatter(100*b.pred,100*b.actual,s=10+1.2*b.events,color=col,marker=shape)
        ax.plot([0,100],[0,100],ls='--',lw=1,color=GRAY)
        ax.set(xlim=(0,100),ylim=(0,100),xlabel='Predicted YES (%)',ylabel='Observed YES (%)')
        ax.grid()
        ax.set_title(domain,loc='left')
        ax.legend(loc='upper left')
    finish(fig)
def economics(g):
    valid=g[(g.bid>1)&(g.ask<99)].copy()
    valid['gap']=valid.mid-100*valid.y
    valid['half']=valid.spread/2
    valid['fee']=fees(101-valid.bid)
    valid['slip']=1
    valid['net']=valid.gap-valid.half-valid.fee-1
    valid['yes_net']=100*valid.y-valid.ask-1-fees(valid.ask+1)
    return valid.groupby(['domain','event'])[['gap','half','fee','slip','net','yes_net']].mean().reset_index()
def pnl_chart(b,title):
    z=b[b.filled].copy()
    fig,(ax,)=panels(height=3.7)
    for k,col in zip(['Both','YES','NO'],[BLUE,GREEN,RED]):
        t=z if k=='Both' else z[z.side==k]
        if not len(t) or (k=='Both' and z.side.nunique()==1):continue
        q=t.groupby('settled').net.sum().cumsum()/100
        ax.step(q.index,q,where='post',color=col,label=k,lw=1.8)
    ax.set_title(title,loc='left')
    ax.set_ylabel('Realized profit ($)')
    ax.axhline(0,color='black',lw=.8)
    ax.grid(axis='y')
    ax.legend(ncol=3)
    ax.tick_params(axis='x',rotation=25)
    finish(fig)
def state(x,k):
    y=x.ask+1
    n=101-x.bid
    return np.select([(y<100)&(100*x[k]-y-fees(y)>=3),(n<100)&(100*(1-x[k])-n-fees(n)>=3)],['YES','NO'],'Pass')

def contrasts(f):
    public=f.public.eq(True)&f.calls.gt(0)
    allrows=f.ticker.notna()
    return pd.DataFrame({label:paired(f,k,r,mask) for label,k,r,mask in [
        ('Add text to Base','TextBase','Base',public),('Add text to Joint','Vintage','Available',public),
        ('Use call dates alone','Archive','Coverage',f.calls.gt(0)),
        ('Latest vs older calls','Recent','Archive',f.calls.gt(0)),
        ('Wikipedia attention','Views','Mapped',f.attention.notna()),('Quote activity','Activity','Joint',allrows),
        ('Share domains','Pooled','Joint',allrows)]}).T

def scenarios(v,f):
    return pd.DataFrame({label:summary(book(v,f,**kwargs)) for label,kwargs in [
        ('At ask',dict(slip=0)),('Ask + 1¢',{}),('Ask + 3¢',dict(slip=3)),('Ask + 5¢',dict(slip=5)),
        ('One hour later',dict(delay=True,slip=0)),('YES only',dict(side='YES')),('NO only',dict(side='NO'))]}).T

def subtract(v,f,r,base):
    b=book(v,f,r)
    b['delta']=b.net-book(v,f,base).net
    lo,hi=interval(b,'delta')
    return dict(gain=b.delta.mean(),low=lo,high=hi,events=len(b))
def timing_table(f):
    t=settle(f)
    lead=(t.scheduled-t.time).dt.total_seconds()/3600
    t['clock']=np.select([lead.isna(),lead<=0,lead<24],['Missing','At or after','Under 24 h'],'24 h or more')
    return t.groupby('clock').agg(orders=('ticker','size'),net=('net','mean'),dollars=('net',lambda s:s.sum()/100))
def depth_match(e,f,reps=200):
    # Diagnostic only. Match simultaneous choice count by resampling at first observed time.
    # One or more earnings quotes at first checkpoint given a valid book.
    def first_rows(x):
        return x[x.time.eq(x.groupby('event').time.transform('min'))].copy()
    call=first_rows(f)
    tv=first_rows(e)
    counts=call.groupby('event').size().to_numpy()
    rng=np.random.default_rng(63)
    rows=[]
    keys=tv.event.unique()
    for _ in range(reps):
        z=tv.assign(rank=rng.random(len(tv)))
        k=pd.Series(rng.choice(counts,size=len(keys)),index=keys)
        selected=z[z.groupby('event')['rank'].rank(method='first')<=z.event.map(k)]
        t=settle(selected)
        rows.append(dict(orders=len(t),net=t.net.sum()/100,per_event=t.net.sum()/len(keys)))
    return pd.DataFrame(rows)
def leverage(b,key):
    z=b.groupby(key).net.agg(['size','sum'])
    z['without']=(b.net.sum()-z['sum'])/(len(b)-z['size'])
    return z
def frozen_check(a,v):
    z=a[a.domain.eq('Earnings')&a.h.eq(6)&a.late]
    return pd.DataFrame({label:summary(book(v[v.late],q)) | {'Brier':scoring(q,['Joint']).at['Joint','Brier']}
                         for label,q in [('Expanding',z[~z.frozen]),('Frozen',z[z.frozen])]}).T
def clock_check(a,d):
    rows=[]
    for h in [1,6,24]:
        z=a[a.h.eq(h)&~a.frozen]
        u=opportunities(d,z)
        z=z[z.domain=='Earnings']
        for stage,f in [('Full',z),('Late',z[z.late])]:
            v=u[u.domain.eq('Earnings')]
            if stage=='Late':v=v[v.late]
            rows.append(dict(stage=stage,h=h,quoted=f.event.nunique(),**summary(book(v,f))))
    return pd.DataFrame(rows).set_index(['stage','h'])
def blend_grid(f,v):
    """Post-design diagnostic, no selection of best weights."""
    rows=[]
    for prior in ['Base','TextBase']:
        for pct in (0,25,50,75,100):
            z=f.assign(Blend=(1-pct/100)*f.Tax+pct/100*f[prior])
            b=book(v,z,'Blend')
            s=summary(b)
            parts=b.groupby('side').net.sum()/100
            rows.append(dict(prior=prior,pct=pct,Brier=scoring(z,['Blend']).at['Blend','Brier'],
                yes_dollars=parts.get('YES',0),no_dollars=parts.get('NO',0),**s))
    return pd.DataFrame(rows).set_index(['prior','pct'])

def calendar_gap(f):
    z=f.assign(Midpoint=100*(f.Market-f.y),Tax=100*(f.Tax-f.y),Joint=100*(f.Joint-f.y))
    a=z.groupby(['month','event'])[['Midpoint','Tax','Joint']].mean()
    return a.groupby(level=0).mean().join(a.groupby(level=0).size().rename('events'))
