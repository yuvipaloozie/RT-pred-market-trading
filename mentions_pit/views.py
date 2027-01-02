"""Notebook tables and shared report charts."""
from combined.figures import compare_plot,forest,line_plot,detail,badges,note,panels,finish,BLUE,GREEN,RED,GRAY,bars
from mentions_pit.bench import *
def load():
    u=contracts()
    a=pd.read_csv(P/'lifecycle_coverage.csv.gz')
    e=dates(pd.read_csv(P/'events.csv'),['cohort','opened','scheduled','updated','play','game_scheduled','announced_start'])
    t=dates(pd.read_csv(P/'triggers.csv'),['decision','updated','scheduled','cohort'])
    return u.merge(a,on='ticker',validate='1:1'),e,t
def display_count(x):
    return f'{x:,.0f}'
def book_sample():
    db=duckdb.connect(str(P/'lifecycle.duckdb'),read_only=True)
    db.execute("set TimeZone='UTC';set threads=3;set memory_limit='1500MB'")
    out=db.execute("""select ticker,count(*) as observed, count(*) filter(where bid_close>0 and ask_close<100 and bid_close<ask_close) as two_sided,
           count(*) filter(where coalesce(volume,0)>0) as traded from bars group by ticker""").df()
    db.close()
    return out
def timeline(u):
    # Pick by identifier, duration and file coverage for illustration only.
    r=u[(u.on_grid>=60)&(u.hours<=200)&u.y.notna()].sort_values('hash').iloc[0]
    db=duckdb.connect(str(P/'lifecycle.duckdb'),read_only=True)
    z=db.execute('select bar,bid_close,ask_close,volume from bars where ticker=? order by bar',[r.ticker]).df()
    db.close()
    z=z.set_index('bar').reindex(pd.date_range(z.bar.min(),z.bar.max(),freq='h'))
    t=(z.index-r.opened).total_seconds()/3600
    fig,(a,b)=panels(2,3.8)
    a.plot(t,z.bid_close,label='Bid',color=BLUE)
    a.plot(t,z.ask_close,label='Ask',color=RED)
    a.set_ylim(0,100)
    a.set_title('YES quotes in cents',loc='left')
    a.legend()
    b.bar(t,z.volume,color=BLUE)
    b.set_title('Contracts traded per hour',loc='left')
    for ax in [a,b]:
        ax.set_xlabel('Hours since opening')
        ax.axvline(25,color=GRAY,ls='--')
        ax.grid(axis='y')
    finish(fig)
    note(f'{r.ticker} illustrates the 25-hour seam. Gaps are unobserved hours. This example was chosen for coverage, never for forecasting.')
def byclock(v,name):
    g=v[v.clock==name]
    return g.groupby('h').agg(contracts=('ticker','size'),events=('event','nunique'),groups=('cluster','nunique'),labeled=('released','sum')).sort_index()
def fold_plot(v,name):
    a=v[v.clock==name]
    g=a[a.released].groupby(['h','partition']).cluster.nunique().unstack().reindex(columns=['train','validation','test']).fillna(0)
    g.index=g.index.map(lambda h:('+' if name=='Age' else 'T−')+str(h)+'h')
    compare_plot(g,'Scorable groups at each '+('listing age' if name=='Age' else 'advance horizon'),'Distinct groups within partition',fmt='%.0f',height=5.6)
    detail(g,'Each group can appear at several horizons')
def benchmark(name,m):
    z=m[(m.clock==name)&(m.stage=='test')].sort_values('h').copy()
    z.index=z.h.map(lambda h:('+' if name=='Age' else 'T−')+str(h)+'h')
    for col in ['gain','low','high']:z[col]*=1000
    forest(z,'Held-out gain over the raw midpoint','Brier improvement × 1,000 · weekly 95% intervals','gain')
    detail(z,'Test performance · gain and bounds in thousandths')
    note(f'{int(z.chosen.eq("Market").sum())} of {len(z)} reported horizons retained the midpoint. A zero gain on those rows means the predictions are identical. Missing intervals flag limited support.')
def clean_summary():
    u,e,t=load()
    print(len(u),len(e),e.scheduled.count(),t.event.nunique(),e.play.count())
