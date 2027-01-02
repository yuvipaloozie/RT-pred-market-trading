"""Audit saved scores independently. Future labels and later books cannot move orders."""
from earnings_nl.replay import *
from earnings_nl.roles import split
from pandas.testing import assert_frame_equal

def run():
    from earnings_nl.forward import validate
    now=pd.Timestamp('2027-01-01 00:00:00Z')
    row=dict(ticker='synthetic',event='call',group='XYZ',term='test',rule='example',
        scheduled=now+pd.Timedelta(days=7,minutes=3),opened=now-pd.Timedelta(hours=1),
        bid=40,ask=50,book_at=now,last_trade=44,trade_at=now,V2=.5,v2_asof=now,
        v2_fit_end=now-pd.Timedelta(days=1),v2_provenance='fixture',h=168)
    assert validate(row,now)[1]==.45
    assert validate(dict(row,ask=90),now)[1]==.44
    for change in [dict(book_at=now+pd.Timedelta(seconds=1)),dict(v2_fit_end=now),
                   dict(ask=90,trade_at=now+pd.Timedelta(minutes=1)),dict(y=1),
                   dict(scheduled=now+pd.Timedelta(days=7))]:
        try:validate(dict(row,**change),now)
        except ValueError:continue
        raise AssertionError(change)
    for file,digest in json.loads((P/'manifest.json').read_text()).items():
        assert hashlib.sha256((ROOT.parent/file).read_bytes()).hexdigest()==digest,file
    f=inputs()
    eligible_ids=set(f.loc[eligible(f,1),'ticker'])
    cached={file.name.removesuffix('.json.gz') for file in (ROOT/'raw/hour').glob('*.json.gz')}
    assert eligible_ids<=cached,('Missing histories',len(eligible_ids-cached))
    for row in f[eligible(f,1)].itertuples():
        payload=c.read(ROOT/'raw/hour'/(row.ticker+'.json.gz'))
        assert row.ticker in payload['url'] and 'end_ts='+str(int(row.scheduled.timestamp()))+'&' in payload['url']
        assert payload['data'].get('ticker',row.ticker)==row.ticker
    before=f['asof']<pd.Timestamp('2026-05-14',tz='UTC')
    assert f.loc[before,'added'].eq(0).all()
    assert f.loc[before,'NewCount'].equals(f.loc[before,'Count']) or np.allclose(f.loc[before,'NewCount'],f.loc[before,'Count'])
    d=snapshots(f)
    x=replay(d)
    verify(f,x)
    saved=pd.read_csv(P/'scores.csv')
    np.testing.assert_allclose(x[list(MODELS)],saved[list(MODELS)],atol=1e-10)
    assert x.ticker.tolist()==saved.ticker.tolist()
    strict=same_horizon(x)
    np.testing.assert_allclose(strict[list(MODELS)],pd.read_csv(P/'same_horizon.csv')[list(MODELS)],atol=1e-10)
    pivot=strict['asof'].min()
    changed=x.copy()
    changed.loc[changed.known>=pivot,'y']=1-changed.y
    again=same_horizon(changed)
    assert_frame_equal(strict.loc[strict['asof']==pivot,list(MODELS)],again.loc[again['asof']==pivot,list(MODELS)])
    assert x.loc[x.clock.eq('Call'),'age_minutes'].gt(0).all()
    assert not d.loc[d.clock.eq('Call')&~d.nonempty,'mid'].notna().any()
    cut=x['asof'].max()
    changed=d.copy()
    changed.loc[changed.known>=cut,'y']=1-changed.y
    changed.loc[changed.time>=cut,['next_bid','next_ask']]=np.nan
    alt=replay(changed)
    assert_frame_equal(x[list(MODELS)],alt[list(MODELS)])
    # At an earlier cut, flip even the outcomes later used in subsequent fits.
    cut=x['asof'].sort_values().iloc[len(x)//2]
    changed=d.copy()
    changed.loc[changed.known>=cut,'y']=1-changed.y
    early=replay(changed[changed['asof']<=cut])
    assert_frame_equal(x.loc[x['asof']<=cut,list(MODELS)].reset_index(drop=True),early[list(MODELS)])
    for clock,z in x.groupby('clock'):
        for model in MODELS:
            s=signals(z,model)
            assert s.ticker.is_unique
            assert z.loc[s.index,'current'].all()
            assert_frame_equal(s,signals(z.assign(y=1-z.y,next_bid=99,next_ask=99),model))
            assert ledger(z,model,True).event.is_unique
    assert eligible(pd.DataFrame({'scheduled':[pd.Timestamp('2026-10-10')],'updated':[pd.Timestamp('2026-10-03')],'opened':[pd.Timestamp('2026-09-01')]}),168).sum()==0
    assert split([dict(speaker=a,text=b) for a,b in [('Operator','Hi'),('CEO','Results'),('Operator','First question'),('Analyst','GPU'),('CEO','AI')]])[0]==['Hi Results','First question AI','GPU']
    print('Verified',len(x),'forecasts and all input hashes')
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
