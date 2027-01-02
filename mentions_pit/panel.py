"""Reproducible as-of joins. Never use the reference ledger's actual start as a signal."""
from mentions_pit.collect import *
import duckdb
CUT1=pd.Timestamp('2026-09-01',tz='UTC')
CUT2=pd.Timestamp('2026-11-01',tz='UTC')
AGES=[1,6,24,48,72,168,336]
def dates(f,cols):
    for k in cols:f[k]=pd.to_datetime(f[k],format='mixed',utc=True)
    return f
def splits(g):
    return np.select([g<CUT1,g<CUT2],['train','validation'],'test')
def targets():
    u=contracts()
    assert u.ticker.is_unique
    events=dates(pd.read_csv(P/'events.csv'),['cohort'])
    u=u.merge(events[['event','cluster','cohort']],on='event',validate='m:1')
    u['partition']=splits(u.cohort)
    u['week']=(u.cohort.dt.normalize()-pd.to_timedelta(u.cohort.dt.weekday,unit='D')).dt.strftime('%Y-%m-%d')
    u['first_post']=u.groupby('event').known.transform('min')
    # Use an individual listing's own opening for its age. Never rank on any end timestamp.
    index=['ticker','event','cluster','cohort','domain','series','week','partition','opened']
    a=u[index].merge(pd.DataFrame({'h':AGES}),how='cross')
    a['clock']='Age'
    a['decision']=a.opened.dt.ceil('h')+pd.to_timedelta(a.h,unit='h')+pd.Timedelta(minutes=1)
    b=dates(pd.read_csv(P/'triggers.csv'),['updated','scheduled','decision'])
    b=u[index].merge(b[['event','h','scheduled','updated','decision','source']],on='event',validate='m:m')
    b['clock']='Before'
    x=pd.concat([a,b],ignore_index=True)
    x['bar']=(x.decision-pd.Timedelta(minutes=1)).dt.floor('h')
    assert (x.bar<x.decision).all()
    return u,x
def snapshot(dbname='lifecycle'):
    u,x=targets()
    x=x.merge(u[['ticker','closed','first_post','known','y','open_revised']],on='ticker',validate='m:1')
    x['reason']=np.select([x.open_revised,x.bar<=x.opened,x.decision>=END,x.decision>=x.closed,x.decision>=x.first_post],
      ['Changed opening','No completed slot','Beyond cutoff','Already closed','Result already posted'],'Eligible')
    x['same_window']=x.partition==splits(x.decision)
    # The only join to proprietary market observations is on ticker AND exact slot.
    db=duckdb.connect(str(P/(dbname+'.duckdb')),read_only=True)
    db.execute("set threads=3; set memory_limit='1500MB'; set TimeZone='UTC'")
    keys=x.loc[x.reason.eq('Eligible'),['ticker','bar']].drop_duplicates()
    quotes=db.execute("""select b.ticker,b.bar,b.bid_close bid,b.ask_close ask,b.volume flow
        from bars b inner join keys k on k.ticker=b.ticker and k.bar=b.bar""").df()
    db.close()
    quotes['bar']=pd.to_datetime(quotes.bar,utc=True)
    x=x.merge(quotes,on=['ticker','bar'],how='left',validate='m:1',indicator='found')
    x.loc[x.reason.eq('Eligible') & x.found.eq('left_only'),'reason']='Missing candle'
    x.loc[x.reason.eq('Eligible') & ~(x.bid.gt(0)&x.ask.lt(100)&x.ask.gt(x.bid)),'reason']='Invalid book'
    x.loc[x.reason.eq('Eligible')&~x.same_window,'reason']='Crossed boundary'
    x['mid']=(x.bid+x.ask)/200
    x['width']=x.ask-x.bid
    x['release_end']=x.partition.map({'train':CUT1,'validation':CUT2,'test':END})
    x['released']=x.known.lt(x.release_end)&x.y.notna()
    return u,x
def publish(dbname='lifecycle'):
    u,x=snapshot(dbname)
    assert not x.duplicated(['clock','ticker','h']).any()
    v=x[x.reason=='Eligible'].copy()
    assert (v.decision<v.closed).all() and (v.decision<v.first_post.fillna(END)).all()
    assert v.groupby('cluster').partition.nunique().max()==1
    assert v[v.clock=='Before'].eval('updated<decision').all()
    cov=x.groupby(['clock','h','partition','reason']).agg(contracts=('ticker','size'),events=('event','nunique'),clusters=('cluster','nunique')).reset_index()
    support=v.groupby(['clock','h','partition']).agg(quoted=('ticker','size'),events=('event','nunique'),clusters=('cluster','nunique'),known=('released','sum'))
    y=v[v.released].groupby(['clock','h','partition']).cluster.nunique().rename('scored_groups')
    print(support.join(y).to_string(),flush=True)
    if dbname=='preview':return v
    cov.to_csv(P/'attrition.csv',index=False)
    support.join(y).to_csv(P/'support.csv')
    u[['event','domain','cluster','cohort','partition','week']].drop_duplicates().to_csv(P/'split_map.csv',index=False)
    v=v.sort_values(['clock','h','decision','ticker']).reset_index(drop=True)
    v['id']=np.arange(len(v))
    features=['id','ticker','event','cluster','domain','series','week','cohort','partition','clock','h','opened','decision','bar','bid','ask','mid','width','flow','updated','scheduled','source']
    # Physically separate label and execution audit fields from the forecast rows.
    lab=v[['id','y','known','first_post','closed','release_end','released']].copy()
    obs=v[features].copy()
    out=duckdb.connect(str(P/'decisions.duckdb'))
    out.execute("set threads=3; set TimeZone='UTC'")
    out.execute('create or replace table observations as select * from obs')
    out.execute('create or replace table outcomes as select * from lab')
    out.execute('create or replace view model_inputs as select id, clock,h,mid,width,flow from observations')
    out.execute("""create or replace view scored as select a.*,b.y,b.known from observations a join outcomes b using(id) where b.released""")
    out.close()
    return v
def read():
    d=duckdb.connect(str(P/'decisions.duckdb'),read_only=True)
    d.execute("set TimeZone='UTC'")
    v=d.execute('select * from observations join outcomes using(id) order by id').df()
    d.close()
    return v
if __name__=='__main__':publish('preview' if 'preview' in sys.argv else 'lifecycle')
