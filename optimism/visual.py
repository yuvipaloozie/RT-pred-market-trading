"""Plotting helpers for the shared RT notebook layout."""
from combined.figures import compare_plot,forest,line_plot,detail,badges,note,panels,finish,BLUE,GREEN,RED,GRAY,bars
from optimism.walk import *
def intro(u,k,tier,x):
    badges(('Study design',tier),('Quotes downloaded',f'{k.download.sum():,} / {len(k):,}'),('Scored at +6h',f'{len(x):,}'),('Venue events',f'{x.event.nunique():,}'))
    note(f'{int(k.download.sum())/len(k):.1%} retrieval coverage under this design. The inventory covers {u.ticker.nunique():,} listings. All estimates are conditional on the surviving catalog, retrieved histories, usable two-sided prices and eventual binary outcomes. '+('While retrieval is incomplete, use these as interim diagnostics. A ticker hash selects one listing at each simultaneous event opening. Earlier research cached more earnings and entertainment histories.' if tier.startswith('One') else 'Missing quote files remain in the audit.'))
def paired_plot(t,title,unit,fmt='%.1f'):
    fig,axes=panels(2,max(3.3,.41*len(t)+1.15))
    for ax,k,col in zip(axes,t.columns,[BLUE,GRAY]):bars(ax,t[k],k,unit,col,fmt)
    fig.suptitle(title,fontweight='bold')
    finish(fig)
def heatmap(x,key,value,title,minimum=12):
    z=x.groupby(['domain',key,'event'])[value].mean()
    counts=z.groupby(level=[0,1]).size().unstack()
    t=z.groupby(level=[0,1]).mean().unstack().where(counts>=minimum).sort_index(axis=1)
    fig,(ax,)=panels(height=4.5)
    v=t.to_numpy(float)
    limit=max(10,np.nanmax(np.abs(v)) if np.isfinite(v).any() else 10)
    m=ax.imshow(np.ma.masked_invalid(v),aspect='auto',cmap='RdBu',vmin=-limit,vmax=limit)
    ax.set_yticks(range(len(t)),t.index)
    ax.set_xticks(range(len(t.columns)),t.columns,rotation=25,ha='right')
    for i,j in np.ndindex(v.shape):
        n=v[i,j]
        ax.text(j,i,f'{n:+.1f}' if np.isfinite(n) else '·',ha='center',va='center',fontsize=9,color='white' if abs(n)>.55*limit else '#111827')
    ax.set_title(title,loc='left',pad=12)
    fig.colorbar(m,ax=ax,label='Cents per contract',shrink=.8)
    finish(fig)
    detail(counts,'Venue events per cell · dots indicate insufficient support')
def reliability_plot(b):
    fig,(ax,side)=panels(2,4.5)
    ax.plot([0,100],[0,100],color=GRAY,ls='--',label='Calibrated')
    ax.plot(b.mid,b.y,marker='o',color=BLUE,label='Realized YES')
    ax.fill_between(b.mid.to_numpy(),(b.mid-b.gap_hi).to_numpy(),(b.mid-b.gap_lo).to_numpy(),color=BLUE,alpha=.12)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Mean midpoint (¢)',ylabel='YES frequency (%)')
    ax.grid()
    ax.legend()
    ax.set_title('How often did YES win?',loc='left')
    bars(side,b.events,'Support by price band','Venue events',GRAY)
    finish(fig)
def costs(t):
    fig,(ax,)=panels(height=4.3)
    i=np.arange(len(t))
    ax.barh(i,t.half,color=BLUE,label='Half-spread')
    ax.barh(i,t.slip,left=t.half,color=GRAY,label='Slippage')
    ax.barh(i,t.fee,left=t.half+t.slip,color=RED,label='Fee')
    ax.scatter(t.gap,i,marker='D',color='black',s=25,zorder=4,label='Gross gap')
    ax.set_yticks(i,t.index)
    ax.axvline(0,color=GRAY,lw=1)
    ax.invert_yaxis()
    ax.set_xlabel('Cents per contract')
    ax.set_title('A NO buyer needs the diamond beyond the full cost bar',loc='left')
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.17))
    ax.grid(axis='x')
    finish(fig)
def plot_gain(t,title,unit,k='net'):
    forest(t,title,unit,k)
    detail(t,'Point estimates, sample sizes and uncertainty')
def diagnostic(x):
    a=x.groupby('event')[MEAS].mean()
    badges(('Events',f'{len(a):,}'),('Gross gap',f'{a.gap.mean():+.2f}¢'),('Cost hurdle',f'{(a.gap-a.net).mean():.2f}¢'),('Net NO',f'{a.net.mean():+.2f}¢'))
    note(f'YES averaged {a.mid.mean():.2f}¢ and settled YES {a.y.mean():.2f}% of the time. Equal weights across contracts instead give {x.gap.mean():+.2f}¢ gross and {x.net.mean():+.2f}¢ net.')
def cap(x):
    a=x.groupby('event')[['gap','net']].mean()
    return f'{len(a):,} events, {a.gap.mean():+.2f}¢ gross and {a.net.mean():+.2f}¢ net'
def top(t,k='net',lim=20):
    q=t[t.events>=lim]
    if not len(q):return 'No group clears the display threshold.'
    r=q[k].idxmax()
    return f'The largest {k} estimate among groups with at least {lim} events is {r} at {q.at[r,k]:+.2f}¢. Ranking on realized returns makes this exploratory.'
def cumulative(o):
    fig,(ax,)=panels(height=4.4)
    for (k,v),c,ls in zip(by_month(o).items(),[BLUE,GRAY,GREEN,RED,'#111827'],['-','--','-.','-',':']):
        ax.plot(v.index,v.values,color=c,ls=ls,lw=2,label=k)
    ax.tick_params(axis='x',rotation=45)
    ax.set_ylabel('Cumulative simulated dollars')
    ax.axhline(0,lw=.8,color=GRAY)
    ax.set_title('One unit at most per venue event and rule',loc='left')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3)
    ax.grid(axis='y')
    finish(fig)
def cohort_table(p):
    a=p[p.h.eq(6)&p.live&p.valid].copy()
    return pd.crosstab(a.domain,a.decision.dt.year.astype(str)+' Q'+a.decision.dt.quarter.astype(str))
def base(u,z):
    p,k,tier=sample(u,z)
    x=p[p.score & p.h.eq(6)].copy()
    return p,k,tier,x
def placebo(x):
    # Decompose calibration using the best bid and ask instead of an assumed efficient midpoint.
    z=x.copy()
    for label,col in [('YES bid','bid'),('Midpoint','mid'),('YES ask','ask')]:z[label]=z[col]-z.y
    return z.groupby(['domain','event'])[['YES bid','Midpoint','YES ask']].mean().groupby('domain').mean()
def attrition(p):
    z=p[p.score&p.h.eq(1)].copy()
    z['future']=np.where(z.ticker.isin(p.loc[p.h.eq(24)&p.score,'ticker']),'Still quoted','Lost by 24h')
    return groups(z,'future')
def support(a):
    s=a.groupby('event').agg(mid=('mid','mean'),y=('y','mean'),gap=('gap','mean'),net=('net','mean'),series=('series','first'),week=('week','first'))
    out={}
    for k in ['event','week','series']:
        b=s.reset_index()
        lo,hi,p=bootstrap(b,k,'net')
        g=b.groupby(k).net.agg(['sum','size'])
        excluded=(b.net.sum()-g['sum'])/(len(b)-g['size'])
        out[k]=dict(clusters=len(g),net=s.net.mean(),low=lo,high=hi,omit_min=excluded.min(),omit_max=excluded.max())
    return pd.DataFrame(out).T
