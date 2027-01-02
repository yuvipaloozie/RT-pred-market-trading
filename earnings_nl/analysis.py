"""Tables and paired uncertainty for the NL notebooks."""
from combined.figures import *
from earnings_nl.collect import P,EB,universe,H,eligible
from earnings_nl.replay import MODELS,OPEN

def read():
    inventory,scores,orders=[pd.read_csv(P/(s+'.csv'),keep_default_na=False,na_values=['']) for s in ('inventory','scores','orders')]
    return inventory,scores,orders
def gain(z,k='Segment',ref='Price',block='week'):
    v=1000*((z[ref]-z.y)**2-(z[k]-z.y)**2)
    a=z.assign(delta=v).groupby('event').agg(delta=('delta','mean'),cluster=(block,'first'))
    lo,hi=interval(a,'delta','cluster')
    return dict(calls=len(a),contracts=len(z),blocks=a.cluster.nunique(),gain=a.delta.mean(),low=lo,high=hi,pooled=v.mean())
def funnel(f,d,x):
    rows={}
    for h in H:
        a=f[eligible(f,h)]
        b=d[(d.clock=='Call')&(d.h==h)]
        rows[h]=dict(calls=a.event.nunique(),listed=len(a),downloaded=b.full.sum(),nonempty=b.nonempty.sum(),quoted=b.mid.count(),
            forecasts=((x.clock=='Call')&(x.h==h)).sum())
    return pd.DataFrame(rows).T

PAPER={168:3.9,96:2.2,72:1.8,48:1.4,24:1.2,12:.5,1:-.3}
def horizons(z):
    rows={}
    for h,g in z.groupby('h'):
        a=gain(g,'Fresh')
        b=gain(g,'Blend')
        s=scoring(g,['Market','Price','Fresh','Blend','FreshV2','Segment'])
        rows[h]={**a,**s.Brier.to_dict(),'paper':PAPER.get(h),'EB gain':b['gain'],
            'EB pooled':b['pooled'],'vs old':gain(g,'Fresh','Segment')['gain'],
            'fresh pairs':int((g.added>0).sum()),'same horizon':int((g.train_clock=='Call').sum()),
            'slot':int(g.current.sum()),'age min':g.age_minutes.median()}
    return pd.DataFrame(rows).T.reindex(H)

def callplot(z):
    tab=horizons(z)
    fig,(ax,)=panels(height=4.5)
    i=np.arange(len(tab))
    ax.axhline(0,color=GRAY,ls='--',lw=1)
    ax.vlines(i,tab.low,tab.high,lw=2,color=BLUE)
    ax.scatter(i,tab.gain,color=BLUE,label='Fresh history + price',zorder=3)
    ax.scatter(i+.15,tab['EB gain'],marker='D',color=GREEN,label='V2 + price',zorder=3)
    ax.set_xticks(i,[str(h) for h in tab.index])
    ax.set_xlabel('Hours before the scheduled call')
    ax.set_ylabel('Brier improvement × 1,000')
    ax.set_title('Increment over recalibrated price · equal weight per call',loc='left')
    ax.grid(axis='y')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2)
    finish(fig)

def purchase_interval(q):
    # Ratio of sums, resampling whole calls with all selected terms attached.
    block=q.groupby('event').net.agg(['sum','size'])
    if len(block)<5:return (np.nan,np.nan)
    draw=np.random.default_rng(3426).integers(len(block),size=(5000,len(block)))
    return np.quantile(block['sum'].to_numpy()[draw].sum(1)/block['size'].to_numpy()[draw].sum(1),[.025,.975])

def buys(o):
    out=summary_grid(o,'model')
    for k,g in o.groupby('model'):
        out.loc[k,['per_buy_low','per_buy_high']]=purchase_interval(g)
    return out
def trade_stats(q):
    a=q.groupby(['event','week']).net.sum().reset_index()
    lo,hi=interval(a,'net')
    return dict(calls=len(a),orders=len(q),YES=(q.side=='YES').sum(),NO=(q.side=='NO').sum(),
       expected=q.edge.mean(),realized=q.net.mean(),net_dollars=q.net.sum()/100,
       cents_per_active_call=a.net.mean(),low=lo,high=hi,slip=q.slip.mean(),delayed=q.delay.mean(),fills=q.filled.sum())
def summary_grid(o,key):
    return pd.DataFrame({k:trade_stats(g) for k,g in o.groupby(key)}).T
def calibration_plot(t):
    fig,axes=panels(2,4)
    for ax,key in zip(axes,['Price','Blend']):
        b=bands(t,key)
        ax.plot([0,1],[0,1],ls='--',color=GRAY)
        ax.plot(b.pred,b.actual,'o-',color=BLUE)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Forecast probability',ylabel='YES frequency')
        ax.set_title(key,loc='left')
        ax.grid(alpha=.3)
    finish(fig)
