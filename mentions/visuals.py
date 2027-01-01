"""RT-style plots shared by the two entertainment reports."""
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd
from IPython.display import Image, display
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

BLUE, GREEN, RED, GRAY = '#2563EB', '#00C805', '#FF5000', '#6B7280'
FOCAL = ['Love Island cast','Survivor host']


def table(frame,title):
    html = frame.to_html(border=0,na_rep='—',escape=True,float_format=lambda n:f'{n:.4g}')
    return f'<details><summary>{escape(title)}</summary><div style="overflow:auto;max-height:570px">{html}</div></details>'


def metrics(pairs):
    return '<div class="metrics" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr));gap:14px">'+''.join(f'<div><div class="m-lbl" style="font-size:12px;color:#565e6c">{k}</div><div class="m-val" style="font-size:22px;font-weight:600">{v}</div></div>' for k,v in pairs)+'</div>'


def panels(n=1,height=4):
    fig,axes = plt.subplots(1,n,figsize=(10.6,height),layout='constrained',squeeze=False)
    return fig,axes[0]


def finish(fig):
    buf = BytesIO()
    fig.savefig(buf,format='png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buf.getvalue(),format='png'))


def bars(ax,series,title,unit,color=BLUE,fmt='%.0f'):
    ax.set_title(title,loc='left',pad=13)
    rects=ax.barh(series.index.astype(str),series.values,height=.62,color=color)
    ax.bar_label(rects,fmt=fmt,padding=4,fontsize=9)
    ax.set_xlabel(unit)
    ax.invert_yaxis()
    ax.grid(axis='x')
    ax.margins(x=.19)
    if series.min()<0:
        ax.axvline(0,color='black',lw=.8)


def two_bars(a,b,left,right,unit1,unit2,fmt='%.0f'):
    fig,(l,r)=panels(2,max(3, .34*len(a)+1))
    bars(l,a,left,unit1)
    bars(r,b.reindex(a.index),right,unit2,GRAY,fmt)
    finish(fig)


def forest(t,title,unit,low='low',high='high',value='mean'):
    fig,(ax,)=panels(height=max(3,.34*len(t)+1))
    a=t.sort_values(value,ascending=False)
    y=np.arange(len(a))
    ax.hlines(y,a[low],a[high],color=BLUE,lw=3)
    ax.scatter(a[value],y,s=40,color='black',zorder=3)
    ax.set_yticks(y,[f'{k}  ({int(n)})' for k,n in zip(a.index,a.events)])
    ax.invert_yaxis()
    ax.axvline(0,lw=1,ls='--',color=GRAY)
    ax.set_title(title,loc='left',pad=12)
    ax.set_xlabel(unit+'   ·   Broadcast counts in parentheses')
    finish(fig)


def heat(frame,title,fmt='.0f',signed=False,height=5):
    fig,(ax,)=panels(height=height)
    colors=['#ffffff','#bfd6ff','#2563eb']
    a=frame.astype(float).to_numpy()
    norm=None
    if signed:
        colors=[RED,'#fff','#00AE05']
        limit=max(1,np.nanmax(np.abs(a)))
        norm=TwoSlopeNorm(0,vmin=-limit,vmax=limit)
    cmap=LinearSegmentedColormap.from_list('research',colors)
    cmap.set_bad('#f1f3f5')
    im=ax.imshow(a,aspect='auto',cmap=cmap,norm=norm)
    for (i,j),v in np.ndenumerate(a):
        text='–' if np.isnan(v) else format(v,fmt)
        rgb=cmap(im.norm(v))[:3]
        ax.text(j,i,text,ha='center',va='center',fontsize=9.5,
                color='white' if np.dot(np.power(rgb,2.2),[.2126,.7152,.0722])<.18 else '#0a0b0d')
    ax.set_yticks(range(len(frame)),frame.index)
    ax.set_xticks(range(len(frame.columns)),frame.columns)
    ax.set_title(title,loc='left',pad=12)
    ax.tick_params(length=0,pad=7)
    finish(fig)


def reliability(t):
    fig,axes=plt.subplots(3,4,figsize=(11,8.3),layout='constrained',sharex=True,sharey=True)
    for ax,(name,g) in zip(axes.flat,t.groupby(level=0),strict=True):
        ax.plot([0,100],[0,100],ls='--',lw=1,color=GRAY)
        ax.scatter(g['YES price'],g['YES rate'],s=20+g.events*4,color=BLUE,zorder=3)
        ax.set(xlim=(-4,104),ylim=(-4,104),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
        ax.set_title(name,loc='left',fontsize=11)
        ax.grid()
    fig.supxlabel('Mean YES midpoint (¢)',fontsize=11)
    fig.supylabel('Observed YES frequency (%)',fontsize=11)
    finish(fig)


def waterfall(rows):
    fig,axes=panels(2,3.9)
    for ax,(name,r) in zip(axes,rows.iterrows(),strict=True):
        delta=np.array([r.gap,-r.spread/2,-r.fee,-1,r.NO1])
        base=np.r_[0,np.cumsum(delta)[:3],0]
        assert np.isclose(delta[:4].sum(),r.NO1)
        ax.bar(range(5),delta,bottom=base,color=[BLUE,RED,RED,RED,GREEN if r.NO1>0 else RED],width=.65)
        for i,(v,b) in enumerate(zip(delta,base)):
            ax.text(i,b+v+(.5 if v>=0 else -.5),f'{v:+.2f}',ha='center',
                    va='bottom' if v>=0 else 'top',fontsize=9,fontweight='semibold')
            if i<4: ax.plot([i+.33,i+.67],[b+v]*2,color=GRAY,lw=.8)
        ax.axhline(0,color='black',lw=.8)
        ax.set(xticks=range(5),xticklabels=['Gross gap','½ spread','Fee','Slip','Net NO'],ylabel='Cents per contract')
        ax.set_title(name+' · 6 hours',loc='left')
        ax.set_ylim(min(0,r.NO1)-2.4,r.gap+2.8)
        ax.grid(axis='y')
    finish(fig)


def weekly_intervals(s):
    fig,axes=panels(2,3.5)
    for ax,name in zip(axes,FOCAL):
        row=s.loc[name]
        for y,pre,col in [(1,'event_',BLUE),(0,'',GRAY)]:
            ax.hlines(y,row[pre+'low'],row[pre+'high'],lw=4,color=col)
            ax.scatter(row['mean'],y,c='black',zorder=3)
            ax.text(row['mean'],y+.17,f"{row[pre+'low']:+.2f} to {row[pre+'high']:+.2f}",ha='center',fontsize=10)
        ax.set(yticks=[0,1],yticklabels=[f'{int(row.weeks)} weeks',f'{int(row.events)} shows'],
               ylim=(-.55,1.6),xlabel='Net NO (¢) · 95% bootstrap intervals')
        ax.axvline(0,ls='--',color=GRAY,lw=.9)
        ax.set_title(name+' · 6 hours',loc='left')
    finish(fig)
