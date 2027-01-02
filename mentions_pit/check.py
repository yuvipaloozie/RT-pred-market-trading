"""Independent checks on sources, data splits and prediction invariance."""
from mentions_pit.bench import *
from mentions_pit.archive import hashlib
from pandas.testing import assert_frame_equal
from scripts.research_layout import notebook_path
def checks():
    u=contracts()
    ledger=pd.read_csv(P/'lifecycle_coverage.csv.gz')
    assert ledger.ticker.is_unique and set(ledger.ticker)==set(u.ticker)
    assert ledger.received.eq(ledger.windows).all() and (ledger.on_grid<=ledger.possible).all()
    src=pd.read_csv(P/'lifecycle_sources.csv.gz')
    assert (src.from_ts<=src.to_ts).all()
    current=src.groupby('ticker',sort=False)
    gaps=src.from_ts-current.to_ts.shift()
    assert gaps.dropna().eq(1).all()
    endpoints=u.set_index('ticker').loc[current.size().index]
    assert np.allclose(current.from_ts.min(),endpoints.opened.map(lambda t:int(t.timestamp())),rtol=0,atol=0)
    assert (current.to_ts.max()>=endpoints.closed.clip(upper=END).map(lambda t:int(t.timestamp()))).all()
    db=duckdb.connect(str(P/'lifecycle.duckdb'),read_only=True)
    db.execute("set TimeZone='UTC';set threads=3;set memory_limit='1500MB'")
    assert db.execute('select count(*) from bars').fetchone()[0]==ledger.hours.sum()
    assert db.execute('select count(*) from bars b join u on u.ticker=b.ticker where bar<=opened or bar>closed').fetchone()[0]==0
    # Confirm that OT and the lifecycle archive agree on matching completed candles.
    old=pd.read_csv(OT/'bars.csv.gz',parse_dates=['bar'])
    audit=db.execute("""select count(*),sum(case when abs(bid_close-bid)>.00001 or abs(ask_close-ask)>.00001 then 1 else 0 end)
      from bars b join old o using(ticker,bar) where o.observed and o.bid>0 and o.ask<100 and o.bid<o.ask""").fetchone()
    assert audit[0]>0 and audit[1]==0,audit
    v=read()
    assert v.id.is_unique and not v.duplicated(['ticker','clock','h']).any()
    assert v.groupby('cluster').partition.nunique().max()==1 and v.groupby('event').partition.nunique().max()==1
    assert (v.partition==splits(v.decision)).all() and (v.partition==splits(v.cohort)).all()
    assert (v.decision<v.closed).all() and (v.decision<v.first_post.fillna(END)).all()
    assert (v.bar>v.opened).all() and ((v.decision-pd.Timedelta(minutes=1)).dt.floor('h')==v.bar).all()
    assert ((v.known<v.release_end)&v.y.notna()).equals(v.released)
    assert (v.mid>0).all() and (v.mid<1).all() and (v.width>0).all()
    n,bad=db.execute("""select count(*),count(*) filter (where b.bar is null or abs(b.bid_close-v.bid)>.00001
        or abs(b.ask_close-v.ask)>.00001 or b.volume is distinct from v.flow) from v left join bars b using(ticker,bar)""").fetchone()
    assert n==len(v) and not bad,(n,bad)
    db.close()
    a=v[v.clock=='Before']
    assert (a.updated<a.decision).all() and (a.scheduled-a.decision==pd.to_timedelta(a.h,unit='h')).all()
    age=v[v.clock=='Age']
    assert (age.opened.dt.ceil('h')+pd.to_timedelta(age.h,unit='h')==age.bar).all()
    assert (v.loc[v.released,'known']>v.loc[v.released,'decision']).all()
    pred,fitlog=replay(v)
    assert (fitlog.last_label.dropna()<fitlog.loc[fitlog.last_label.notna(),'fit_cut']).all()
    assert (fitlog.first_eval>=fitlog.fit_cut).all()
    assert not pred.duplicated('id').any()
    # Change every outcome and all prices after the test origin separately.
    changed=v.copy()
    ix=changed.known>=CUT2
    changed.loc[ix,'y']=1-changed.loc[ix,'y']
    alternate,_=replay(changed)
    keys=['id','chosen','prediction']
    assert_frame_equal(pred[keys],alternate[keys])
    truncated,_=replay(v[v.decision<CUT2])
    assert_frame_equal(pred.loc[pred.stage.eq('validation'),keys].reset_index(drop=True),truncated[keys].reset_index(drop=True))
    trial=v.copy()
    trial.loc[trial.decision>=CUT2,'mid']=.5
    _,fl=replay(trial)
    assert_frame_equal(fitlog[['clock','h','model','coeff']],fl[['clock','h','model','coeff']])
    published=pd.read_csv(P/'predictions.csv.gz')
    assert np.array_equal(pred.id,published.id) and np.allclose(pred.prediction,published.prediction)
    print('Checked',len(u),'histories',len(src),'source segments',ledger.hours.sum(),'hours',audit[0],'OT comparisons',len(v),'joined decisions',len(pred),'predictions')
    keep=[*ROOT.glob('*.py'),ROOT/'DESIGN.md',*P.glob('*.csv*'),*P.glob('*.duckdb'),RAW/'nfl.pdf',RAW/'nba_national.pdf']
    keep=[k for k in keep if not k.name.startswith('preview')]
    def sha(f):
        with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    (P/'manifest.json').write_text(json.dumps({str(k.relative_to(ROOT)):sha(k) for k in keep},indent=2))
def html():
    for i in range(1,4):
        f=ROOT.parent/notebook_path('MP'+str(i))
        s=f.with_suffix('.html').read_text()
        pics=[]
        for cell in json.loads(f.read_bytes())['cells']:
            if cell['cell_type']=='code':
                assert cell['outputs']
                for o in cell['outputs']:
                    if 'image/png' in o['data']:pics.append(o['data']['image/png'])
        assert len(pics)>=4 and all(png in s for png in pics)
        print(f.name,len(pics))
if __name__=='__main__':
    if 'html' in sys.argv:html()
    else:checks()
