"""Timing and reproducibility checks independent of notebook rendering."""
from optimism.walk import *
from pandas.testing import assert_frame_equal
from scripts.research_layout import notebook_path
import base64,io
def verify():
    u,z=read()
    p,k,tier=sample(u,z)
    x=p[p.score&(p.h==6)].copy()
    assert u.ticker.is_unique and not z.duplicated(['ticker','h']).any()
    assert len(pd.read_csv(P/'series.csv'))==len(catalog())
    assert len(z)==len(H)*u.download.sum()
    assert z.groupby('ticker').h.nunique().eq(len(H)).all()
    assert (z.bar==z.opened.dt.ceil('h')+pd.to_timedelta(z.h,unit='h')).all()
    assert (z.decision==z.bar+pd.Timedelta(minutes=1)).all()
    assert (x.decision<x.first_post).all() and (x.decision<x.closed).all() and (x.decision<x.known).all() and (x.known<END).all()
    assert (x.bid>0).all() and (x.ask<100).all() and (x.width>0).all()
    assert np.allclose(x.net,x.gap-x.half-x.fee-x.slip)
    assert np.allclose(x.net,100-x.y-np.minimum(100,101-x.bid)-np.ceil(7*(np.minimum(100,101-x.bid)/100)*(1-np.minimum(100,101-x.bid)/100)-1e-10))
    for r in k.sample(min(80,len(k)),random_state=51).itertuples():
        assert r.siblings==sum((u.event==r.event)&(u.opened<=r.opened))
        t=u[(u.token==r.token)&(u.opened<r.opened)&u.speech]
        assert len(t)==r.prior and sum(t.opened>=r.opened-pd.Timedelta(days=30))==r.attention
        if tier.startswith('One'):assert r.hash==u.loc[(u.event==r.event)&(u.opened==r.opened)&u.speech,'hash'].min()
    a,f=walk(p)
    o=orders(a)
    assert (f['last']<f.cutoff).all() and (f.cutoff<=f['first']).all()
    assert not o.duplicated(['rule','event']).any()
    assert (o.loc[o.attempt,'bar']<o.loc[o.attempt,'decision']).all()
    assert o.loc[o.pending,'net'].isna().all() and o.loc[~o.attempt,'net'].eq(0).all()
    for label,g in a.groupby('fold'):
        block=g.start.min().strftime('%Y-%m')
        assert label==block
        cutoff=pd.Timestamp(label+'-01',tz='UTC')
        train=p[p.score&(p.h==6)&(p.known<cutoff)]
        assert not set(train.event)&set(g.event)
        assert train.event.nunique()==f[f.fold==label].events.iloc[0]
    # Perturb all later books and all outcomes unavailable at the last fold.
    alt=p.copy()
    alt.loc[alt.known>=f.cutoff.max(),'y']=100-alt.loc[alt.known>=f.cutoff.max(),'y']
    alt[['later','later_ask','high']]=[20.,80.,99.]
    alt['net']=-999.
    b,fb=walk(alt)
    assert_frame_equal(f,fb)
    assert_frame_equal(a[['ticker','Curve','State']],b[['ticker','Curve','State']])
    cols=['rule','event','ticker','decision','attempt']
    assert_frame_equal(o[cols],orders(b)[cols])
    # Re-run without any listings or settlements discovered after a past time.
    cut=f.cutoff.unique()[len(f.cutoff.unique())//2]
    truncated=p[p.decision<cut].copy()
    truncated.loc[truncated.known>=cut,'y']=np.nan
    early,_=walk(truncated)
    assert_frame_equal(a.loc[a.decision<cut,['ticker','Curve','State']],early[['ticker','Curve','State']],check_exact=False,atol=1e-12)
    primary=pd.DataFrame([summarize(x)],index=['All'])
    outputs={'media_bridge':media_bridge(x)[0],'slot_sensitivity':slot_sensitivity(u,z),'vertical_controls':vertical_controls(x),'concentration':dominance(x),'calendar':timing_split(x),'longshots':longshots(x),'primary':primary,'domain':groups(x,'domain'),'price':groups(x,'band'),'conditions':matched(x),'path':path(p),'stress':fees_stress(x),'predictions':a,'folds':f,'orders':o,'policies':report(o),'scores':scores(a),'support':coverage(k,p),'unconditional':groups(z[z.score&z.h.eq(6)&z.speech],'domain')}
    for name,t in outputs.items():t.to_csv(P/(name+'.csv'))
    print(tier,len(k),k.download.sum(),len(x),x.event.nunique(),len(a),len(f),o.attempt.sum(),flush=True)
    print(primary.round(4).to_string())
    print(outputs['domain'][['n','events','gap','gap_lo','gap_hi','half','net','low','high']].round(2).to_string())
    print(report(o).round(3).to_string())
    hashes={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [*ROOT.glob('*.py'),*P.glob('*.csv*')]}
    (P/'manifest.json').write_text(json.dumps(dict(sha256=hashes,tier=tier,decision_before=END.isoformat(),catalog=c.read(CAT)['at'],files=int(k.download.sum()),target=len(k)),indent=2))
def notebooks():
    for n in range(1,7):
        path=ROOT.parent/notebook_path('OT'+str(n))
        nb=json.loads(path.read_bytes())
        html=path.with_suffix('.html').read_text()
        figures=0
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                assert cell['outputs'] and cell['execution_count']
                for o in cell['outputs']:
                    assert 'data' in o
                    if 'image/png' in o['data']:
                        assert o['data']['image/png'] in html
                        figures+=1
        assert figures>=4,(path,figures)
        print(path.name,figures)
if __name__=='__main__':
    if 'html' in sys.argv:notebooks()
    else:verify()
