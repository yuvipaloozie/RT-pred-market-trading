"""Monthly forecast at listing. Prices can join only after probability estimation."""
from earnings_v2.language import *
from earnings_v2.revisions import CACHE,MAP,START,END
from combined.acquire import c
from combined.model import history_features,fit_predict,weight,logit
from combined.trading import compare,settle
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE=['issuer','phrase','pair','multiple','words','pair_support','phrase_support']
L=['plain','last','rate4','rate12','density','momentum','coverage','broad','since_hit']
T=['transfer','topic_use','topic_delta','topic_known','broad_change']
A=['listing_surge','topic_surge','edit_surge','edit_known']
ALL=BASE+L+T+A
RULES=['Prior','Base','Language','Topic','Mapping','Listing','Attention','Boost','V2']
def edits():
    out={}
    for p in CACHE.glob('*.json'):
        r=json.loads(p.read_text())
        assert r['start']==START and r['end']==END
        out[r['title']]=pd.DatetimeIndex([t for i,t in r['rows']],tz='UTC')
    return out
def listings():
    # Include unresolved and thin listings. Never filter this history by outcome or final volume.
    m=pd.DataFrame(c.markets().values())
    z=m[['ticker','event_ticker','open_time','yes_sub_title']].copy()
    z['term']=z.yes_sub_title.fillna('').str.lower().str.strip().str.replace(r'\s+',' ',regex=True).str.replace(r'\s*/\s*',' / ',regex=True)
    z['topic']=z.term.map(topic)
    z['opened']=pd.to_datetime(z.open_time,utc=True,format='mixed')
    return z
def attention(g,cut,listing,revision):
    end=cut-pd.Timedelta(days=3)
    assert pd.Timestamp(START)<=end-pd.Timedelta(days=112) and end<=pd.Timestamp(END)
    g=g.copy()
    g['through']=end
    for key in ['term','topic']:
        v=listing[(listing.opened<end)&(listing.opened>=end-pd.Timedelta(days=112))]
        assert not v.event_ticker.isin(g.event).any()
        def share(frame):
            return (frame.groupby(key).event_ticker.nunique()+1)/(frame.event_ticker.nunique()+10)
        recent=v.opened>=end-pd.Timedelta(days=28)
        def rates(x):return g[key].map(share(x)).fillna(1/(x.event_ticker.nunique()+10))
        value=np.log(rates(v[recent])/rates(v[~recent])).clip(-3,3)
        if key=='topic':value=value.where(g.topic_known==1,0)
        g['listing_surge' if key=='term' else 'topic_surge']=value
    data={}
    for title,ts in revision.items():
        recent=(ts<end)&(ts>=end-pd.Timedelta(days=14))
        base=(ts<end-pd.Timedelta(days=14))&(ts>=end-pd.Timedelta(days=70))
        data[title]=np.clip(np.log((1+recent.sum())/(1+base.sum()/4)),-3,3)
    g['edit_surge']=g.term.map(MAP).map(data)
    g['edit_known']=g.edit_surge.notna().astype(int)
    g['edit_surge']=g.edit_surge.fillna(0.)
    return g
def features(d,source,listing,revision,freeze=False):
    h=history_features(d,static=freeze)
    z=d.merge(h,on='ticker',validate='one_to_one')
    z=z[z.month>='2026-01'].merge(source,on='ticker',validate='one_to_one',how='left')
    assert z.transfer.notna().all() and (pd.to_datetime(z.published,utc=True)<z['asof']).all()
    assert (pd.to_datetime(z.latest,utc=True).dropna()<PUBLISHED).all()
    assert (z['asof']<=z['first']).all() and (z.last_label<z['asof']).all()
    assert (z.opened<z.first_result).all()
    z['pair_support']=np.log1p(z.pair_n)
    z['phrase_support']=np.log1p(z.phrase_n)
    z['topic_known']=z.topic.ne('Unmapped').astype(int)
    return pd.concat([attention(g,cut,listing,revision) for cut,g in z.groupby('asof')],ignore_index=True)
def design(x,cols):
    a=x[cols].astype(float).copy()
    for k in ['issuer','phrase','pair','transfer','plain']:
        if k in cols:a[k]=logit(a[k])
    return a.to_numpy()
def predict(tr,te,cols,boost=False):
    w=weight(tr).to_numpy()
    x,y=design(tr,cols),design(te,cols)
    if boost:
        m=HistGradientBoostingClassifier(learning_rate=.06,max_iter=75,max_leaf_nodes=6,
            min_samples_leaf=65,l2_regularization=3,early_stopping=False,random_state=3426)
    else:
        scaler=StandardScaler().fit(x,sample_weight=w)
        x,y=[scaler.transform(a).clip(-4,4) for a in (x,y)]
        m=LogisticRegression(alpha=1/.18,max_iter=400,tol=1e-8)
    return m.fit(x,tr.y,sample_weight=w).predict_proba(y)[:,1].clip(.005,.995)
def fold(tr,te):
    assert tr.known.max()<te['asof'].min() and set(tr.event).isdisjoint(te.event)
    t=te.copy()
    t['n_train']=tr.event.nunique()
    t['fit_through']=tr.known.max()
    t['Prior']=t.global_rate
    # Exact MN Base recipe. Its internal market offset is unused, supply a constant.
    t['Base']=fit_predict(tr.assign(mid=50),te.assign(mid=50),'Base')
    t['Language']=predict(tr,te,BASE+L)
    t['Topic']=predict(tr,te,BASE+L+T)
    t['Mapping']=predict(tr,te,BASE+L+T+['edit_known'])
    t['Listing']=predict(tr,te,BASE+L+T+A[:2]+['edit_known'])
    t['Attention']=predict(tr,te,ALL)
    t['Boost']=predict(tr,te,ALL,True)
    t['V2']=(t.Attention+t.Boost)/2
    t['NoAttention']=(t.Topic+predict(tr,te,BASE+L+T,True))/2
    return t
def replay(z):
    out=[]
    for cut,te in z.groupby('asof'):
        tr=z[z.known<cut]
        if tr.event.nunique()>=50:out.append(fold(tr,te))
    return pd.concat(out,ignore_index=True)
def quote_sample(f):
    x=load('quotes')
    q=x[x.domain.eq('Earnings')&x.h.eq(6)][['ticker','time','mid','bid','ask','next_bid','next_ask','spread']]
    t=f.merge(q,on='ticker',validate='one_to_one')
    u=t.sort_values(['opened','ticker']).drop_duplicates('event')[['event','week','late']]
    t=t[t.mid.notna()].copy()
    assert (t.time<t.first_result).all() and (t.time>=t.opened).all()
    t['Market']=t.mid/100
    return u,t
def run():
    d=market()
    inputs=(d,pd.read_csv(P/'transfer.csv'),listings(),edits())
    if set(inputs[-1])!=set(MAP.values()):
        raise ValueError('Incomplete Wikipedia revision cache. Run earnings_v2.revisions before fitting.')
    z=features(*inputs)
    f=replay(z)
    locked=features(*inputs,freeze=True)
    cut=pd.Timestamp('2026-10-01',tz='UTC')
    assert locked[locked.late]['asof'].eq(cut).all()
    fixed=fold(locked[locked.known<cut],locked[locked.late])
    f['Frozen']=f.ticker.map(fixed.set_index('ticker').V2)
    assert f.Frozen.notna().equals(f.late)
    z.to_csv(P/'features.csv',index=False)
    f.to_csv(P/'predictions.csv',index=False)
    u,t=quote_sample(f)
    pd.concat([settle(t,k) for k in ['Base','V2']]).to_csv(P/'orders.csv',index=False)
    print(f.groupby('month').agg(calls=('event','nunique'),train=('n_train','first'),n=('ticker','size')))
    print(compare(u,t,['Base','V2']).round(3).to_string())
    print('edit rows',f.edit_known.sum(),len(edits()))
    inputs=[P/'counts.npz',P/'calls.csv',P/'transfer.csv',(ROOT.parent/'combined/processed')/'history.csv',(ROOT.parent/'combined/processed')/'quotes.csv',
            *CACHE.glob('*.json'),*c.RAW.glob('archive/*.gz'),*c.RAW.glob('live/*.gz')]
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    (P/'manifest.json').write_text(json.dumps({str(p.relative_to(ROOT.parent)):digest(p) for p in sorted(inputs)},indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
